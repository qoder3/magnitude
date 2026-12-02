//! Qwen4 experimental (`qwen4exp`, Qwen3.8 Flash Next) artifact recognition
//! and numerical interpretation.
//!
//! The decoder is the Qwen 3.5 routed decoder built from the shared Qwen
//! builders, with four differences read from the header: hyper-connection
//! streams around every sublayer, a sigmoid gated delta output gate, selected
//! attention history scored by an indexer, and hashed n-gram rows gated into
//! the streams at the layers `ple.layers` names.

mod family;

pub use family::Qwen4ExpFamily;

use magnitude_artifacts::{
    Package, PackageIdentity,
    gguf::{Directory, Value},
};
use magnitude_family_common::{Metadata, Tensors};
use magnitude_family_contracts::{
    ActivationDType, Block, Decoder, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExitSite,
    FamilyId, GateFunction, GateProjection, GatedDelta, HcCrossPassMixerWeights,
    HcWorkspaceEntryWeights, HeadComponent, HeadNorm, HeadWeights, HistoryReads,
    HyperConnectionExit, HyperConnectionInput, HyperConnectionLoop, HyperConnectionMixing,
    HyperConnectionWeights, HyperConnections, Indexer, IndexerInput, IndexerKeys, IndexerQuery,
    InputNorm, InputSemantics, LowRankGatedSite, ModelDefinition, NGramConvolution, NGramGate,
    NGramHash, NGramInput, NGramMedia, Operator, OutputForm, Pool, PoolNorm, PooledRows,
    RecurrentDecay, RecurrentGate, RecurrentHeadMapping, ResidualForm, RowRounding, Selection,
    Sublayer, WeightDescriptor,
};
use magnitude_family_qwen::{
    Geometry, MixerKind, Weight, describe_projector, mixer_kinds, prediction_blocks, product,
    stores_prediction_blocks,
};

pub use magnitude_family_qwen::Error;

mod head;
pub use head::inspect_head;

pub const FAMILY_ID: &str = "qwen4exp";

/// The family ids of every Qwen4 experimental architecture.
pub const FAMILY_IDS: &[&str] = &[FAMILY_ID];

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid(message)
}

pub fn recognize(directory: &Directory) -> Result<(), Error> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
        .ok_or_else(|| invalid("missing GGUF architecture"))?
    {
        FAMILY_ID => Ok(()),
        architecture => Err(invalid(format!(
            "unsupported Qwen4 GGUF architecture {architecture:?}"
        ))),
    }
}

pub fn inspect_package(package: &Package) -> Result<ModelDefinition, Error> {
    inspect_components(
        package.target().directory(),
        package.projector().map(|projector| projector.directory()),
        package.identity(),
    )
}

/// The header facts beyond the Qwen 3.5 geometry.
struct Extensions {
    streams: u64,
    rank: u64,
    indexer_heads: u64,
    indexer_width: u64,
    /// Selected tokens per row.
    selected: u64,
    /// Per layer, its selection block (0 where it has none).
    blocks: Vec<u64>,
    ngram: NGramSite,
}

struct NGramSite {
    layer: u64,
    hash: NGramHash,
    width: u64,
    kernel: u64,
    dilation: u64,
}

impl Extensions {
    /// `predictions` blocks follow the decoder's layers; their ratios are
    /// the prediction head's to check.
    fn read(m: &Metadata, layers: &[MixerKind], predictions: u64) -> Result<Self, Error> {
        let blocks = m.counts("attention.compress_ratios")?;
        if blocks.len() as u64 != layers.len() as u64 + predictions
            || layers
                .iter()
                .zip(&blocks)
                .any(|(kind, block)| (*kind == MixerKind::Attention) != (*block > 0))
        {
            return Err(invalid(
                "qwen4exp compress ratios must name exactly the attention layers",
            ));
        }
        let ngram_layers = m.counts("ple.layers")?;
        let [layer] = ngram_layers[..] else {
            return Err(invalid("qwen4exp must name exactly one n-gram layer"));
        };
        if layer >= layers.len() as u64 {
            return Err(invalid("qwen4exp n-gram layer exceeds the block count"));
        }
        let ngram_size = m.integer("ple.ngram_size")?;
        if ngram_size < 2 {
            return Err(invalid("qwen4exp n-grams span at least two tokens"));
        }
        let eos = m.count("ple.eos_token_id")?;
        let hash = NGramHash {
            context: ngram_size - 1,
            heads_per_order: m.integer("ple.heads_per_ngram")?,
            multipliers: m.counts("ple.layer_multipliers")?,
            sizes: m.counts("ple.head_vocab_sizes")?,
            offsets: m.counts("ple.head_offsets")?,
            // Raw ids hash as themselves; the end of a sequence cuts the
            // lookback and is what a cut predecessor reads.
            token_map: None,
            fill: eos,
            boundary: Some(eos),
            media: NGramMedia::Hashed,
        };
        // Media rows hash the token that stands in their place, which this
        // key names.
        m.optional_count("ple.image_token_id")?;
        Ok(Self {
            streams: m.integer("hyper_connection.count")?,
            rank: m.integer("hyper_connection.low_rank")?,
            indexer_heads: m.integer("attention.indexer.head_count")?,
            indexer_width: m.integer("attention.indexer.key_length")?,
            selected: m.integer("attention.indexer.top_k")?,
            blocks,
            ngram: NGramSite {
                layer,
                hash,
                width: m.integer("embedding_length_per_layer_input")?,
                kernel: m.integer("ple.conv_kernel")?,
                // The convolution steps over whole n-grams.
                dilation: ngram_size,
            },
        })
    }

    fn wide(&self, hidden: u64) -> Result<u64, Error> {
        product(&[self.streams, hidden])
    }

    /// One hyper-connection site named `prefix` (`hc_attn`, `hc_ffn`,
    /// `output_hc`).
    fn site(
        &self,
        geometry: &Geometry,
        weight: &mut Weight,
        prefix: &str,
        inject: bool,
    ) -> Result<LowRankGatedSite, Error> {
        hyper_site(geometry, weight, prefix, self.streams, self.rank, inject)
    }

    fn reads(
        &self,
        geometry: &Geometry,
        weight: &mut Weight,
        block: u64,
    ) -> Result<HistoryReads, Error> {
        if !self.selected.is_multiple_of(block) {
            return Err(invalid(
                "qwen4exp selection is not a whole number of blocks",
            ));
        }
        let (heads, width, hidden) = (self.indexer_heads, self.indexer_width, geometry.hidden);
        let query = IndexerQuery {
            input: IndexerInput::Hidden,
            projection: weight(
                "indexer.q_proj.weight",
                &[product(&[heads, width])?, hidden],
            )?,
            norm: HeadNorm::Rms(geometry.rms(weight("indexer.q_norm.weight", &[width])?)),
            rounding: RowRounding::None,
        };
        // Each block key is the mean of its rows' raw keys; a one-row block's
        // mean is the row itself.
        let keys = IndexerKeys::Pooled(PooledRows {
            rate: block,
            projection: weight("indexer.k_proj.weight", &[width, hidden])?,
            pool: if block == 1 { Pool::Identity } else { Pool::Mean },
            norm: PoolNorm::Pooled(geometry.rms(weight("indexer.k_norm.weight", &[width])?)),
            rounding: RowRounding::None,
        });
        Ok(HistoryReads::Selected(Selection::Own(Box::new(Indexer {
            heads,
            width,
            query,
            keys,
            head_weights: HeadWeights::Uniform,
            scale: 1.0 / (width as f64).sqrt(),
            top: self.selected / block,
            candidates: magnitude_family_contracts::Candidates::All,
        }))))
    }

    fn ngram(
        &self,
        geometry: &Geometry,
        tensors: &mut Tensors,
        prefix: &str,
        table: &WeightDescriptor,
    ) -> Result<Sublayer, Error> {
        let site = &self.ngram;
        let hidden = geometry.hidden;
        let wide = self.wide(hidden)?;
        let embedding = product(&[site.hash.context, site.hash.heads_per_order, site.width])?;
        let taps = tensors.bind_conv1d(&format!("{prefix}ple_conv1d.weight"), wide, site.kernel)?;
        let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        Ok(Sublayer {
            input: InputNorm::None,
            op: Operator::NGramInput(Box::new(NGramInput {
                hash: site.hash.clone(),
                width: site.width,
                table: table.clone(),
                key: weight("ple_key.weight", &[wide, embedding])?,
                value: weight("ple_value.weight", &[hidden, embedding])?,
                gate: NGramGate::Norms {
                    key: weight("ple_norm_key.weight", &[wide])?,
                    query: weight("ple_norm_query.weight", &[wide])?,
                },
                epsilon: geometry.epsilon,
                mixing: Some(NGramConvolution {
                    norm: weight("ple_norm_conv.weight", &[wide])?,
                    taps,
                    kernel: site.kernel,
                    dilation: site.dilation,
                }),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        })
    }
}

fn bind_prefixed(
    tensors: &mut Tensors,
    primary: &str,
    fallback: Option<&str>,
    name: &str,
    shape: &[u64],
) -> Result<WeightDescriptor, Error> {
    let candidate = format!("{primary}{name}");
    if fallback.is_none() || tensors.contains(&candidate) {
        Ok(tensors.bind(&candidate, shape)?)
    } else {
        Ok(tensors.bind(&format!("{}{name}", fallback.unwrap()), shape)?)
    }
}

fn gated_delta_with_fallback(
    geometry: &Geometry,
    tensors: &mut Tensors,
    primary: &str,
    fallback: Option<&str>,
    output_gate: GateFunction,
) -> Result<GatedDelta, Error> {
    let Some(fallback) = fallback else {
        return geometry.gated_delta(tensors, primary, output_gate);
    };
    let (channels, inner, value_heads, hidden) = (
        geometry.recurrent_channels,
        geometry.recurrent_inner,
        geometry.recurrent_value_heads,
        geometry.hidden,
    );
    let conv_primary = format!("{primary}ssm_conv1d.weight");
    let convolution = if tensors.contains(&conv_primary) {
        tensors.bind_conv1d(&conv_primary, channels, geometry.convolution_width)?
    } else {
        tensors.bind_conv1d(
            &format!("{fallback}ssm_conv1d.weight"),
            channels,
            geometry.convolution_width,
        )?
    };
    let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
        bind_prefixed(tensors, primary, Some(fallback), name, shape)
    };
    Ok(GatedDelta {
        convolution_width: geometry.convolution_width,
        key_heads: geometry.recurrent_key_heads,
        value_heads,
        width: geometry.recurrent_width,
        head_mapping: RecurrentHeadMapping::Tiled,
        query_key_value: weight("attn_qkv.weight", &[channels, hidden])?,
        convolution,
        beta: weight("ssm_beta.weight", &[value_heads, hidden])?,
        decay: RecurrentDecay::PerHead {
            alpha: weight("ssm_alpha.weight", &[value_heads, hidden])?,
            time_bias: weight("ssm_dt.bias", &[value_heads])?,
            decay: weight("ssm_a", &[value_heads])?,
        },
        key_norm_epsilon: geometry.epsilon * geometry.recurrent_width as f64,
        norm: geometry.rms(weight("ssm_norm.weight", &[geometry.recurrent_width])?),
        output_gate: RecurrentGate {
            projection: GateProjection::Full(weight("attn_gate.weight", &[inner, hidden])?),
            function: output_gate,
        },
        output: weight("ssm_out.weight", &[hidden, inner])?,
    })
}

/// One decoder layer: the mixer and the routed feed-forward, each between
/// its own mix site and scatter.
fn block(
    geometry: &Geometry,
    extensions: &Extensions,
    tensors: &mut Tensors,
    prefix: &str,
    fallback: Option<&str>,
    layer: u64,
    kind: MixerKind,
) -> Result<Block, Error> {
    let mut sublayers = Vec::with_capacity(3);
    let mixer = match kind {
        MixerKind::Attention => {
            let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
                bind_prefixed(tensors, prefix, fallback, name, shape)
            };
            let mut attention = geometry.attention(&mut weight)?;
            attention.history[0].reads =
                extensions.reads(geometry, &mut weight, extensions.blocks[layer as usize])?;
            Operator::Attention(Box::new(attention))
        }
        MixerKind::Recurrent => Operator::GatedDelta(Box::new(gated_delta_with_fallback(
            geometry,
            tensors,
            prefix,
            fallback,
            GateFunction::Sigmoid,
        )?)),
    };
    let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
        bind_prefixed(tensors, prefix, fallback, name, shape)
    };
    sublayers.push(Sublayer {
        input: mix_input(extensions.site(geometry, &mut weight, "hc_attn", true)?),
        op: mixer,
        post_conv: None,
        output: OutputForm::Scatter,
    });
    sublayers.push(Sublayer {
        input: mix_input(extensions.site(geometry, &mut weight, "hc_ffn", true)?),
        op: geometry.feed_forward(&mut weight, geometry.intermediate)?,
        post_conv: None,
        output: OutputForm::Scatter,
    });
    Ok(Block {
        sublayers,
        transition: None,
    })
}

/// Inspect already-opened package components. This exists for composition roots
/// and header-only fixtures; component ownership remains with `Package`.
pub fn inspect_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, Error> {
    recognize(directory)?;
    let m = Metadata::new(directory, FAMILY_ID);
    let block_count = m.bounded_block_count("block_count")?;
    let predictions = prediction_blocks(&m, block_count)?;
    let layer_count = block_count - predictions;
    let layers = mixer_kinds(&m, layer_count, predictions)?;
    let extensions = Extensions::read(&m, &layers, predictions)?;
    let geometry = Geometry::read(&m, true)?;
    let hidden = geometry.hidden;
    let context_limit = m.integer("context_length")?;
    let mut tensors = Tensors::new(&m)?;
    let vocabulary = m.vocab_size(tensors.rows("token_embd.weight")?)?;
    let table_rows = tensors.rows("per_layer_token_embd.weight")?;
    // A weight stored with an NVFP4 second-level scale is scaled by it.
    let embedding = tensors.bind("token_embd.weight", &[vocabulary, hidden])?;
    let ngram_table = tensors.bind(
        "per_layer_token_embd.weight",
        &[table_rows, extensions.ngram.width],
    )?;
    let output = tensors.bind("output.weight", &[vocabulary, hidden])?;
    let exit = extensions.site(
        &geometry,
        &mut |name, shape| Ok(tensors.bind(name, shape)?),
        "output_hc",
        false,
    )?;
    m.ignore("loop.overlay");
    let loop_passes = m.optional_integer("loop.num_passes")?;
    let (mut blocks, loop_core) = if let Some(num_passes) = loop_passes.filter(|&p| p >= 2) {
        let core_start = m.integer("loop.core_start")?;
        let core_end = m.integer("loop.core_end")?;
        let entry_rank = m.integer("loop.entry_rank")?;
        let mixer_rank = m.integer("loop.mixer_rank")?;
        let norm_epsilon = m.positive_number("loop.norm_eps")?;
        if core_start >= core_end || core_end > layer_count {
            return Err(invalid("qwen4exp loop core range exceeds physical layers"));
        }
        if extensions.ngram.layer >= core_start {
            return Err(invalid("qwen4exp n-gram layer must lie in the prelude before core_start"));
        }
        let core_len = (core_end - core_start) as usize;
        let total_blocks = layer_count as usize + (num_passes as usize - 1) * core_len;
        let mut blocks = Vec::with_capacity(total_blocks);
        // Prelude + core pass 0: physical layers 0..core_end
        for (layer, &kind) in layers[..core_end as usize].iter().enumerate() {
            let p = format!("blk.{layer}.");
            blocks.push(block(&geometry, &extensions, &mut tensors, &p, None, layer as u64, kind)?);
        }
        // Extra core passes p in 1..num_passes
        let wide = extensions.wide(hidden)?;
        let two_wide = product(&[2, wide])?;
        let mut entries = Vec::with_capacity(num_passes as usize - 1);
        let mut mixers = Vec::with_capacity(num_passes as usize - 1);
        for pass in 1..num_passes {
            let ep = format!("loop.p{pass}.entry.");
            entries.push(HcWorkspaceEntryWeights {
                norm_s: tensors.bind(&format!("{ep}norm_s.weight"), &[wide])?,
                norm_a: tensors.bind(&format!("{ep}norm_a.weight"), &[wide])?,
                entry_a: tensors.bind(&format!("{ep}entry_a.weight"), &[entry_rank, two_wide])?,
                entry_b: tensors.bind(&format!("{ep}entry_b.weight"), &[wide, entry_rank])?,
                gs_eff: tensors.bind(&format!("{ep}gs_eff"), &[wide])?,
                gm_eff: tensors.bind(&format!("{ep}gm_eff"), &[wide])?,
            });
            let mut pass_mixers = Vec::with_capacity(core_len);
            for step in 0..core_len {
                let mp = format!("loop.p{pass}.step.{step}.mixer.");
                pass_mixers.push(HcCrossPassMixerWeights {
                    norm: tensors.bind(&format!("{mp}norm.weight"), &[wide])?,
                    mix_a: tensors.bind(&format!("{mp}mix_a.weight"), &[mixer_rank, wide])?,
                    mix_b: tensors.bind(&format!("{mp}mix_b.weight"), &[wide, mixer_rank])?,
                    g_eff: tensors.bind(&format!("{mp}g_eff"), &[wide])?,
                    dk_eff: tensors.bind(&format!("{mp}dk_eff"), &[wide])?,
                });
                let phys = core_start as usize + step;
                let primary = format!("loop.p{pass}.blk.{phys}.");
                let fallback = format!("blk.{phys}.");
                blocks.push(block(
                    &geometry,
                    &extensions,
                    &mut tensors,
                    &primary,
                    Some(&fallback),
                    phys as u64,
                    layers[phys],
                )?);
            }
            mixers.push(pass_mixers);
        }
        // Coda + tail: physical layers core_end..layer_count
        for (offset, &kind) in layers[core_end as usize..].iter().enumerate() {
            let phys = core_end as usize + offset;
            let p = format!("blk.{phys}.");
            blocks.push(block(&geometry, &extensions, &mut tensors, &p, None, phys as u64, kind)?);
        }
        (
            blocks,
            Some(HyperConnectionLoop {
                core_start: u32::try_from(core_start).map_err(|_| invalid("core_start exceeds u32"))?,
                core_end: u32::try_from(core_end).map_err(|_| invalid("core_end exceeds u32"))?,
                num_passes: u32::try_from(num_passes).map_err(|_| invalid("num_passes exceeds u32"))?,
                entry_rank,
                mixer_rank,
                norm_epsilon,
                entries,
                mixers,
            }),
        )
    } else {
        let blocks = layers
            .iter()
            .enumerate()
            .map(|(layer, kind)| {
                let p = format!("blk.{layer}.");
                block(
                    &geometry,
                    &extensions,
                    &mut tensors,
                    &p,
                    None,
                    layer as u64,
                    *kind,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        (blocks, None)
    };
    // The n-gram input enters the streams between layers: the trailing
    // sublayer of the block before the layer the header names (its weights
    // keep that layer's names).
    let layer = extensions.ngram.layer;
    let before = layer
        .checked_sub(1)
        .and_then(|before| blocks.get_mut(before as usize))
        .ok_or_else(|| invalid("qwen4exp n-gram input layer must follow a decoder layer"))?;
    let p = format!("blk.{layer}.");
    before.sublayers.push(extensions.ngram(
        &geometry,
        &mut tensors,
        &p,
        &ngram_table,
    )?);
    let vision = projector
        .map(|projector| describe_projector(projector, hidden))
        .transpose()?;
    let mut definition = ModelDefinition {
        family: FamilyId(FAMILY_ID.into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 3 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden,
            vocabulary,
            context_limit,
            residual: ResidualForm::HyperConnections(HyperConnections {
                streams: extensions.streams,
                mixing: HyperConnectionMixing::LowRankGated {
                    rank: extensions.rank,
                },
                loop_core,
            }),
            entry: EntryForm {
                embedding,
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: exit_norm(exit),
                output,
                softcap: None,
                unpadded_vocabulary: None,
            },
        },
        head: None,
        vision,
        draft: None,
    };
    if stores_prediction_blocks(directory, layer_count, predictions) {
        let p = format!("blk.{layer_count}.");
        definition.head = Some(head::prediction_head(
            &m,
            &definition,
            HeadComponent::Target,
            &mut |name, shape| Ok(tensors.bind(&format!("{p}{name}"), shape)?),
        )?);
    }
    m.finish()?;
    tensors.finish()?;
    definition
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(definition)
}

/// A low-rank gated mixing site, shared by target and prediction blocks.
fn hyper_site(
    geometry: &Geometry,
    weight: &mut Weight,
    prefix: &str,
    streams: u64,
    rank: u64,
    inject: bool,
) -> Result<LowRankGatedSite, Error> {
    let wide = product(&[streams, geometry.hidden])?;
    Ok(LowRankGatedSite {
        norm: geometry.rms(weight(&format!("{prefix}_norm.weight"), &[wide])?),
        down: weight(&format!("{prefix}_down.weight"), &[rank, wide])?,
        up: weight(&format!("{prefix}_up.weight"), &[wide, rank])?,
        inject: inject.then(|| weight(&format!("{prefix}_inject.weight"), &[streams, wide])).transpose()?,
    })
}

/// A sublayer's input through its low-rank site: the mixed row is the
/// operator's input as it is.
fn mix_input(site: LowRankGatedSite) -> InputNorm {
    InputNorm::HyperConnectionMix(HyperConnectionInput {
        site: HyperConnectionWeights::LowRankGated(site),
        norm: None,
    })
}

/// The exit through its own low-rank site, unnormalized after the mix.
fn exit_norm(site: LowRankGatedSite) -> ExitNorm {
    ExitNorm::HyperConnectionHead(HyperConnectionExit {
        site: ExitSite::Own(site),
        norm: None,
    })
}
