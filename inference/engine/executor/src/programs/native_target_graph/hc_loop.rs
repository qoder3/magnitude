//! Sealed transition graphs for looped hyper-connection cores
//! (`HyperConnectionLoop`, Looped Qwen3.8-Flash-Next):
//! - `hc_loop_copy`: snapshots `[M, S * H]` F32 residual into `GroupBuffers::{loop_anchor, loop_m_prev}`
//!   via `conditioning_overlay`.
//! - `hc_loop_entry`: runs `HCWorkspaceEntry` (`hc_loop_entry`) at the start of extra pass `p >= 1`.
//! - `hc_loop_mixer`: runs `HCCrossPassMixer` (`hc_loop_mixer`) before each core layer of extra pass `p >= 1`.
//!
//! Each graph is sealed once per row class `M` (shared across all extra passes
//! and steps via `BoundNativeGraphPlan` static weight bindings) and certified in
//! `TargetFamilyCertificate` alongside `entries` and `per_layer`.

use crate::native::HcLoopKernels;
use crate::programs::graph::{
    GraphError, SubmissionMode,
    draft::{Certified, ElementBoundDraft, GraphDraft},
    seal_plan_with_mode,
};
use crate::ResidentTarget;
use magnitude_family_contracts::{
    Decoder, HyperConnectionLoop, ResidualForm, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::{conditioning_overlay, hc_loop_entry, hc_loop_mixer};
use seismic::{
    Argument, BackendName, BoundNativeGraphPlan, Charges, Device, Dim, Element, NativeGraph,
    NativeGraphLayout, NativeGraphPlan, NativePort, WorkflowTensor,
};
use std::collections::BTreeMap;

/// Static geometry and schedule of a decoder's looped hyper-connection core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HcLoopSpec {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub streams: u64,
    pub hidden: u64,
    pub entry_rank: u64,
    pub mixer_rank: u64,
    pub norm_epsilon_bits: u32,
}

impl HcLoopSpec {
    pub(crate) fn of(decoder: &Decoder) -> Option<Self> {
        let ResidualForm::HyperConnections(hc) = &decoder.residual else {
            return None;
        };
        let loop_core: &HyperConnectionLoop = hc.loop_core.as_ref()?;
        Some(Self {
            core_start: loop_core.core_start as usize,
            core_end: loop_core.core_end as usize,
            num_passes: loop_core.num_passes as usize,
            streams: hc.streams,
            hidden: decoder.hidden,
            entry_rank: loop_core.entry_rank,
            mixer_rank: loop_core.mixer_rank,
            norm_epsilon_bits: (loop_core.norm_epsilon as f32).to_bits(),
        })
    }

    pub(crate) fn wide(&self) -> u64 {
        self.streams * self.hidden
    }

    pub(crate) fn core_len(&self) -> usize {
        self.core_end - self.core_start
    }

    pub(crate) fn extra_passes(&self) -> usize {
        self.num_passes - 1
    }

    pub(crate) fn epsilon(&self) -> f32 {
        f32::from_bits(self.norm_epsilon_bits)
    }

    /// Number of times each transition graph runs in a single forward pass:
    /// `(copy_runs, entry_runs, mixer_runs)`.
    pub(crate) fn runs_per_launch(&self) -> (u64, u64, u64) {
        let extra = self.extra_passes() as u64;
        let core = self.core_len() as u64;
        // Copy runs once at `core_start` (anchor) + once at start of each extra pass (`m_prev`).
        (1 + extra, extra, extra * core)
    }

    /// Number of distinct static bindings per row class: `(copy, entry, mixer)`.
    pub(crate) fn bindings_per_row_class(&self) -> (u64, u64, u64) {
        let extra = self.extra_passes() as u64;
        let core = self.core_len() as u64;
        (1, extra, extra * core)
    }

    /// Classify the loop transition (if any) that executes right before logical
    /// block `index`.
    pub(crate) fn transition_at(&self, index: usize) -> Option<HcLoopTransition> {
        if index == self.core_start {
            return Some(HcLoopTransition::SnapshotAnchor);
        }
        let extra_start = self.core_end;
        let core_len = self.core_len();
        let extra_end = extra_start + self.extra_passes() * core_len;
        if index >= extra_start && index < extra_end {
            let offset = index - extra_start;
            let pass = offset / core_len;
            let step = offset % core_len;
            if step == 0 {
                return Some(HcLoopTransition::EnterPassAndMix { pass });
            }
            return Some(HcLoopTransition::Mix { pass, step });
        }
        None
    }
}

/// Transition action performed right before a logical decoder block executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HcLoopTransition {
    /// Block `core_start`: copy `run.hidden.rows` -> `loop_anchor`.
    SnapshotAnchor,
    /// First block of extra pass `pass` (`0..num_passes - 1`):
    /// copy `run.hidden.rows` -> `loop_m_prev`, run `hc_loop_entry[pass]`,
    /// then run `hc_loop_mixer[pass][0]`.
    EnterPassAndMix { pass: usize },
    /// Subsequent block `step` (`1..core_len`) of extra pass `pass`:
    /// run `hc_loop_mixer[pass][step]`.
    Mix { pass: usize, step: usize },
}

/// Certified layouts for the three loop transition graphs across all row classes.
#[derive(Clone)]
pub(super) struct HcLoopLayouts<L> {
    pub copy: L,
    pub entry: L,
    pub mixer: L,
}

impl<L> HcLoopLayouts<L> {
    pub(super) fn iter(&self) -> [&L; 3] {
        [&self.copy, &self.entry, &self.mixer]
    }
}

/// Which of the three loop transition graphs a `Graphed` layout represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum HcLoopGraphed {
    Copy,
    Entry,
    Mixer,
}

impl<L> HcLoopLayouts<L> {
    pub(super) fn get(&self, kind: HcLoopGraphed) -> &L {
        match kind {
            HcLoopGraphed::Copy => &self.copy,
            HcLoopGraphed::Entry => &self.entry,
            HcLoopGraphed::Mixer => &self.mixer,
        }
    }
}

struct HcLoopCopyPorts {
    input: NativePort,
    out: NativePort,
}

struct HcLoopEntryPorts {
    anchor: NativePort,
    s_prev: NativePort,
    norm_s: NativePort,
    norm_a: NativePort,
    entry_a: NativePort,
    entry_b: NativePort,
    gs_eff: NativePort,
    gm_eff: NativePort,
    output: WorkflowTensor,
}

struct HcLoopMixerPorts {
    x: NativePort,
    m_prev: NativePort,
    norm: NativePort,
    mix_a: NativePort,
    mix_b: NativePort,
    g_eff: NativePort,
    dk_eff: NativePort,
    output: WorkflowTensor,
}

fn build_copy<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    kernel: G::Binding<'a, conditioning_overlay::Entry>,
    spec: HcLoopSpec,
    rows: u64,
) -> Result<HcLoopCopyPorts, GraphError> {
    let m = Dim::from(rows);
    let d = Dim::from(spec.wide());
    let input = graph.port(Element::f32(), &[m.clone(), d.clone()])?;
    let mut out = graph.port(Element::f32(), &[m.clone(), d.clone()])?;
    graph.enqueue(
        kernel,
        &[("M", m), ("D", d)],
        conditioning_overlay::WorkflowArgs {
            input: input.tensor().into(),
            out: out.tensor_mut().into(),
        },
    )?;
    Ok(HcLoopCopyPorts { input, out })
}

fn build_entry<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    kernel: G::Binding<'a, hc_loop_entry::Entry>,
    spec: HcLoopSpec,
    rows: u64,
) -> Result<HcLoopEntryPorts, GraphError> {
    let m = Dim::from(rows);
    let h = Dim::from(spec.hidden);
    let s = Dim::from(spec.streams);
    let r = Dim::from(spec.entry_rank);
    let d = Dim::from(spec.wide());
    let two_d = Dim::from(2 * spec.wide());

    let anchor = graph.port(Element::f32(), &[m.clone(), d.clone()])?;
    let s_prev = graph.port(Element::f32(), &[m.clone(), d.clone()])?;
    let norm_s = graph.weight_port(Element::f32(), &[d.clone()])?;
    let norm_a = graph.weight_port(Element::f32(), &[d.clone()])?;
    let entry_a = graph.weight_port(Element::f32(), &[r.clone(), two_d])?;
    let entry_b = graph.weight_port(Element::f32(), &[d.clone(), r.clone()])?;
    let gs_eff = graph.weight_port(Element::f32(), &[d.clone()])?;
    let gm_eff = graph.weight_port(Element::f32(), &[d])?;

    let anchor_3d = anchor.tensor().reshape(&[m.clone(), s.clone(), h.clone()]);
    let s_prev_3d = s_prev.tensor().reshape(&[m.clone(), s.clone(), h.clone()]);
    let norm_s_2d = norm_s.tensor().reshape(&[s.clone(), h.clone()]);
    let norm_a_2d = norm_a.tensor().reshape(&[s.clone(), h.clone()]);

    let output = graph
        .enqueue(
            kernel,
            &[("M", m), ("H", h), ("S", s), ("R", r)],
            hc_loop_entry::WorkflowArgs {
                anchor: (&anchor_3d).into(),
                s_prev: (&s_prev_3d).into(),
                norm_s: (&norm_s_2d).into(),
                norm_a: (&norm_a_2d).into(),
                entry_a: entry_a.tensor().into(),
                entry_b: entry_b.tensor().into(),
                gs_eff: gs_eff.tensor().into(),
                gm_eff: gm_eff.tensor().into(),
                epsilon: Argument::from(spec.epsilon()),
            },
        )?
        .value;
    graph.export(&output)?;
    Ok(HcLoopEntryPorts {
        anchor,
        s_prev,
        norm_s,
        norm_a,
        entry_a,
        entry_b,
        gs_eff,
        gm_eff,
        output,
    })
}

fn build_mixer<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    kernel: G::Binding<'a, hc_loop_mixer::Entry>,
    spec: HcLoopSpec,
    rows: u64,
) -> Result<HcLoopMixerPorts, GraphError> {
    let m = Dim::from(rows);
    let h = Dim::from(spec.hidden);
    let s = Dim::from(spec.streams);
    let r = Dim::from(spec.mixer_rank);
    let d = Dim::from(spec.wide());

    let x = graph.port(Element::f32(), &[m.clone(), d.clone()])?;
    let m_prev = graph.port(Element::f32(), &[m.clone(), d.clone()])?;
    let norm = graph.weight_port(Element::f32(), &[d.clone()])?;
    let mix_a = graph.weight_port(Element::f32(), &[r.clone(), d.clone()])?;
    let mix_b = graph.weight_port(Element::f32(), &[d.clone(), r.clone()])?;
    let g_eff = graph.weight_port(Element::f32(), &[d.clone()])?;
    let dk_eff = graph.weight_port(Element::f32(), &[d])?;

    let x_3d = x.tensor().reshape(&[m.clone(), s.clone(), h.clone()]);
    let m_prev_3d = m_prev.tensor().reshape(&[m.clone(), s.clone(), h.clone()]);
    let norm_2d = norm.tensor().reshape(&[s.clone(), h.clone()]);

    let output = graph
        .enqueue(
            kernel,
            &[("M", m), ("H", h), ("S", s), ("R", r)],
            hc_loop_mixer::WorkflowArgs {
                x: (&x_3d).into(),
                m_prev: (&m_prev_3d).into(),
                norm: (&norm_2d).into(),
                mix_a: mix_a.tensor().into(),
                mix_b: mix_b.tensor().into(),
                g_eff: g_eff.tensor().into(),
                dk_eff: dk_eff.tensor().into(),
                epsilon: Argument::from(spec.epsilon()),
            },
        )?
        .value;
    graph.export(&output)?;
    Ok(HcLoopMixerPorts {
        x,
        m_prev,
        norm,
        mix_a,
        mix_b,
        g_eff,
        dk_eff,
        output,
    })
}

pub(super) fn certify_hc_loop<L: Certified>(
    backend: BackendName,
    spec: HcLoopSpec,
    row_classes: &[u64],
) -> Result<HcLoopLayouts<L>, GraphError> {
    let empty: [(&'static str, Element); 0] = [];
    let (copy, _) = L::certify_group(backend, row_classes, |mut graph, rows| {
        build_copy(&mut graph, L::Draft::bind(&empty[..]), spec, rows)?;
        Ok((graph, ()))
    })
    .map_err(|error| error.context("hc loop copy graph"))?;
    let (entry, _) = L::certify_group(backend, row_classes, |mut graph, rows| {
        build_entry(&mut graph, L::Draft::bind(&empty[..]), spec, rows)?;
        Ok((graph, ()))
    })
    .map_err(|error| error.context("hc loop entry graph"))?;
    let (mixer, _) = L::certify_group(backend, row_classes, |mut graph, rows| {
        build_mixer(&mut graph, L::Draft::bind(&empty[..]), spec, rows)?;
        Ok((graph, ()))
    })
    .map_err(|error| error.context("hc loop mixer graph"))?;
    Ok(HcLoopLayouts { copy, entry, mixer })
}

#[derive(Clone)]
pub(crate) struct PreparedHcLoopCopy {
    pub plan: NativeGraphPlan,
    pub input: NativePort,
    pub out: NativePort,
}

#[derive(Clone)]
pub(crate) struct PreparedHcLoopEntry {
    pub plan: NativeGraphPlan,
    pub anchor: NativePort,
    pub s_prev: NativePort,
    norm_s: NativePort,
    norm_a: NativePort,
    entry_a: NativePort,
    entry_b: NativePort,
    gs_eff: NativePort,
    gm_eff: NativePort,
    pub output: WorkflowTensor,
}

#[derive(Clone)]
pub(crate) struct PreparedHcLoopMixer {
    pub plan: NativeGraphPlan,
    pub x: NativePort,
    pub m_prev: NativePort,
    norm: NativePort,
    mix_a: NativePort,
    mix_b: NativePort,
    g_eff: NativePort,
    dk_eff: NativePort,
    pub output: WorkflowTensor,
}

/// Sealed loop transition graphs across all target row classes.
#[derive(Clone)]
pub(crate) struct PreparedHcLoop {
    pub spec: HcLoopSpec,
    pub copy: BTreeMap<u64, PreparedHcLoopCopy>,
    pub entry: BTreeMap<u64, PreparedHcLoopEntry>,
    pub mixer: BTreeMap<u64, PreparedHcLoopMixer>,
}

impl PreparedHcLoop {
    pub(super) fn prepare_row(
        device: &Device,
        kernels: &HcLoopKernels,
        spec: HcLoopSpec,
        layouts: &HcLoopLayouts<NativeGraphLayout>,
        rows: u64,
        submission: SubmissionMode,
    ) -> Result<(PreparedHcLoopCopy, PreparedHcLoopEntry, PreparedHcLoopMixer), String> {
        let copy = {
            let mut graph: NativeGraph = device.native_graph_with_layout(&layouts.copy);
            let ports = build_copy(&mut graph, &kernels.copy, spec, rows)
                .map_err(|error| format!("hc loop copy rows {rows}: {error}"))?;
            let plan = seal_plan_with_mode(graph, submission).map_err(|e| e.to_string())?;
            PreparedHcLoopCopy {
                plan,
                input: ports.input,
                out: ports.out,
            }
        };
        let entry = {
            let mut graph: NativeGraph = device.native_graph_with_layout(&layouts.entry);
            let ports = build_entry(&mut graph, &kernels.entry, spec, rows)
                .map_err(|error| format!("hc loop entry rows {rows}: {error}"))?;
            let plan = seal_plan_with_mode(graph, submission).map_err(|e| e.to_string())?;
            PreparedHcLoopEntry {
                plan,
                anchor: ports.anchor,
                s_prev: ports.s_prev,
                norm_s: ports.norm_s,
                norm_a: ports.norm_a,
                entry_a: ports.entry_a,
                entry_b: ports.entry_b,
                gs_eff: ports.gs_eff,
                gm_eff: ports.gm_eff,
                output: ports.output,
            }
        };
        let mixer = {
            let mut graph: NativeGraph = device.native_graph_with_layout(&layouts.mixer);
            let ports = build_mixer(&mut graph, &kernels.mixer, spec, rows)
                .map_err(|error| format!("hc loop mixer rows {rows}: {error}"))?;
            let plan = seal_plan_with_mode(graph, submission).map_err(|e| e.to_string())?;
            PreparedHcLoopMixer {
                plan,
                x: ports.x,
                m_prev: ports.m_prev,
                norm: ports.norm,
                mix_a: ports.mix_a,
                mix_b: ports.mix_b,
                g_eff: ports.g_eff,
                dk_eff: ports.dk_eff,
                output: ports.output,
            }
        };
        Ok((copy, entry, mixer))
    }

    pub(super) fn bind(
        &self,
        charges: &Charges,
        resident: &ResidentTarget,
    ) -> Result<BoundHcLoop, String> {
        let copy = self
            .copy
            .iter()
            .map(|(&rows, graph)| {
                graph
                    .plan
                    .bind_static(charges, &[])
                    .map(|bound| (rows, bound))
                    .map_err(|error| format!("bind hc loop copy rows {rows}: {error}"))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;

        let mut entry = Vec::with_capacity(self.spec.extra_passes());
        let mut mixer = Vec::with_capacity(self.spec.extra_passes());
        for pass in 0..self.spec.extra_passes() {
            let scope = WeightScope::TargetLoopEntry(pass as u32);
            let get = |kind| {
                resident
                    .sublayers
                    .get(WeightRole { scope, kind })
                    .map(|w| w.tensor())
            };
            let (norm_s, norm_a, entry_a, entry_b, gs_eff, gm_eff) = (
                get(WeightKind::HcLoopEntryNormS)?,
                get(WeightKind::HcLoopEntryNormA)?,
                get(WeightKind::HcLoopEntryA)?,
                get(WeightKind::HcLoopEntryB)?,
                get(WeightKind::HcLoopEntryGs)?,
                get(WeightKind::HcLoopEntryGm)?,
            );
            let bound_pass = self
                .entry
                .iter()
                .map(|(&rows, graph)| {
                    graph
                        .plan
                        .bind_static(
                            charges,
                            &[
                                (&graph.norm_s, norm_s),
                                (&graph.norm_a, norm_a),
                                (&graph.entry_a, entry_a),
                                (&graph.entry_b, entry_b),
                                (&graph.gs_eff, gs_eff),
                                (&graph.gm_eff, gm_eff),
                            ],
                        )
                        .map(|bound| (rows, bound))
                        .map_err(|error| format!("bind hc loop entry p{pass} rows {rows}: {error}"))
                })
                .collect::<Result<BTreeMap<_, _>, String>>()?;
            entry.push(bound_pass);

            let mut pass_mixers = Vec::with_capacity(self.spec.core_len());
            for step in 0..self.spec.core_len() {
                let mscope = WeightScope::TargetLoopMixer {
                    pass: pass as u32,
                    step: step as u32,
                };
                let mget = |kind| {
                    resident
                        .sublayers
                        .get(WeightRole { scope: mscope, kind })
                        .map(|w| w.tensor())
                };
                let (norm, mix_a, mix_b, g_eff, dk_eff) = (
                    mget(WeightKind::HcLoopMixerNorm)?,
                    mget(WeightKind::HcLoopMixerA)?,
                    mget(WeightKind::HcLoopMixerB)?,
                    mget(WeightKind::HcLoopMixerG)?,
                    mget(WeightKind::HcLoopMixerDk)?,
                );
                let bound_step = self
                    .mixer
                    .iter()
                    .map(|(&rows, graph)| {
                        graph
                            .plan
                            .bind_static(
                                charges,
                                &[
                                    (&graph.norm, norm),
                                    (&graph.mix_a, mix_a),
                                    (&graph.mix_b, mix_b),
                                    (&graph.g_eff, g_eff),
                                    (&graph.dk_eff, dk_eff),
                                ],
                            )
                            .map(|bound| (rows, bound))
                            .map_err(|error| {
                                format!("bind hc loop mixer p{pass} step {step} rows {rows}: {error}")
                            })
                    })
                    .collect::<Result<BTreeMap<_, _>, String>>()?;
                pass_mixers.push(bound_step);
            }
            mixer.push(pass_mixers);
        }

        Ok(BoundHcLoop {
            copy,
            entry,
            mixer,
        })
    }
}

/// Static weight bindings for every extra pass and core step of `PreparedHcLoop`.
pub(crate) struct BoundHcLoop {
    pub copy: BTreeMap<u64, BoundNativeGraphPlan>,
    pub entry: Vec<BTreeMap<u64, BoundNativeGraphPlan>>,
    pub mixer: Vec<Vec<BTreeMap<u64, BoundNativeGraphPlan>>>,
}

impl BoundHcLoop {
    /// Every static binding held across copy, entry, and mixer graphs.
    pub(crate) fn bindings(&self) -> impl Iterator<Item = &BoundNativeGraphPlan> {
        self.copy
            .values()
            .chain(self.entry.iter().flat_map(|rows| rows.values()))
            .chain(self.mixer.iter().flatten().flat_map(|rows| rows.values()))
    }
}
