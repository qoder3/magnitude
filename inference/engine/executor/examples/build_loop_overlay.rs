//! Build a pre-folded GGUF overlay shard for `Looped-Qwen3.8-Flash-Next` (`qwen4exp`).
//!
//! Reads:
//!   1. The base `Qwen3.8-Flash-Next` GGUF shard(s) (`--base`),
//!   2. The HuggingFace Looped adapter (`--adapter ckpt_final.safetensors` + sibling `ckpt_final.json`),
//! and writes a single compact GGUF v3 overlay file (`--output`) containing:
//!   - Pre-folded FP32 `HCWorkspaceEntry` weights per extra pass (`loop.p{p}.entry.*`),
//!   - Pre-folded FP32 `HCCrossPassMixer` weights per extra pass & core step (`loop.p{p}.step.{i}.mixer.*`),
//!   - Merged dense/router/shared-expert weights for pass `p >= 1` (`loop.p{p}.blk.{16..31}.*`)
//!     and coda layers (`blk.{32..39}.*`, overriding base dense weights in-place),
//!     applying exact GDN V-head grouped->tiled reordering (`HK=16, HV=48`) before adding `B_eff @ A`
//!     and preserving exact `BF16` for native BF16 weights (`ssm_alpha`, `ssm_beta`, `ffn_gate_inp`)
//!     while quantizing quantized dense projections to `Q8_0`.
//!
//! Routed MoE experts (~32 GiB) and PLE n-gram tables (~27 GiB) are untouched and shared 100%.

use magnitude_artifacts::gguf::{Encoding, GgufArtifact, Value};
use seismic::{Element, GgufScales, Layout, OperandRecipe};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const ALIGNMENT: u64 = 32;

// GGML tensor type IDs
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;

// GGUF metadata value type IDs
const GGUF_META_UINT32: u32 = 4;
const GGUF_META_FLOAT32: u32 = 6;
const GGUF_META_BOOL: u32 = 7;

struct SafetensorData {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x3FF);
    let fbits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(fbits)
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x80_0000) >> (14 - new_exp);
        let round = (mant + 1) >> 1;
        return sign | (round as u16);
    }
    let rounded = frac.wrapping_add(0x0FFF + ((frac >> 13) & 1));
    if (rounded & 0x80_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn load_safetensors(path: &Path) -> Result<HashMap<String, SafetensorData>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len: {e}"))?;
    let hlen = u64::from_le_bytes(len_buf) as usize;
    let mut hbuf = vec![0u8; hlen];
    f.read_exact(&mut hbuf)
        .map_err(|e| format!("read header json: {e}"))?;
    let header: serde_json::Value =
        serde_json::from_slice(&hbuf).map_err(|e| format!("parse safetensors header: {e}"))?;
    let obj = header
        .as_object()
        .ok_or("safetensors header is not a JSON object")?;
    let data_base = 8u64 + hlen as u64;
    let mut out = HashMap::with_capacity(obj.len());
    let mut raw = Vec::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = val["dtype"]
            .as_str()
            .ok_or_else(|| format!("missing dtype for {name}"))?;
        let shape: Vec<usize> = val["shape"]
            .as_array()
            .ok_or_else(|| format!("missing shape for {name}"))?
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let offs = val["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("missing data_offsets for {name}"))?;
        let off0 = offs[0].as_u64().unwrap();
        let off1 = offs[1].as_u64().unwrap();
        let nbytes = (off1 - off0) as usize;
        let nelem: usize = shape.iter().product();
        raw.resize(nbytes, 0);
        f.seek(SeekFrom::Start(data_base + off0))
            .map_err(|e| format!("seek {name}: {e}"))?;
        f.read_exact(&mut raw)
            .map_err(|e| format!("read {name}: {e}"))?;
        let mut data = Vec::with_capacity(nelem);
        match dtype {
            "F32" => {
                assert_eq!(nbytes, nelem * 4);
                for chunk in raw.chunks_exact(4) {
                    data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            "BF16" => {
                assert_eq!(nbytes, nelem * 2);
                for chunk in raw.chunks_exact(2) {
                    data.push(bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
                }
            }
            "F16" => {
                assert_eq!(nbytes, nelem * 2);
                for chunk in raw.chunks_exact(2) {
                    data.push(f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
                }
            }
            other => return Err(format!("unsupported safetensors dtype {other} for {name}")),
        }
        out.insert(name.clone(), SafetensorData { shape, data });
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct LoopConfig {
    core_start: usize,
    core_end: usize,
    coda_lora_layers: usize,
    entry_rank: usize,
    mixer_rank: usize,
    lora_alpha: f32,
    per_pass_conditioning: bool,
    max_slot: Option<usize>,
}

fn load_loop_config(adapter_path: &Path) -> Result<LoopConfig, String> {
    let mut cfg = LoopConfig {
        core_start: 16,
        core_end: 32,
        coda_lora_layers: 8,
        entry_rank: 128,
        mixer_rank: 128,
        lora_alpha: 32.0,
        per_pass_conditioning: true,
        max_slot: None,
    };
    let json_path = adapter_path.with_extension("json");
    if json_path.is_file() {
        let text = std::fs::read_to_string(&json_path)
            .map_err(|e| format!("read {}: {e}", json_path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("parse json: {e}"))?;
        let lc = root.get("loop_config").unwrap_or(&root);
        if let Some(v) = lc.get("core_start").and_then(|v| v.as_u64()) {
            cfg.core_start = v as usize;
        }
        if let Some(v) = lc.get("core_end").and_then(|v| v.as_u64()) {
            cfg.core_end = v as usize;
        }
        if let Some(v) = lc.get("coda_lora_layers").and_then(|v| v.as_u64()) {
            cfg.coda_lora_layers = v as usize;
        }
        if let Some(v) = lc.get("entry_rank").and_then(|v| v.as_u64()) {
            cfg.entry_rank = v as usize;
        }
        if let Some(v) = lc.get("mixer_rank").and_then(|v| v.as_u64()) {
            cfg.mixer_rank = v as usize;
        }
        if let Some(v) = lc.get("lora_alpha").and_then(|v| v.as_f64()) {
            cfg.lora_alpha = v as f32;
        }
        if let Some(v) = lc.get("per_pass_conditioning").and_then(|v| v.as_bool()) {
            cfg.per_pass_conditioning = v;
        }
        if let Some(v) = lc.get("t_max").and_then(|v| v.as_u64()) {
            cfg.max_slot = Some((v as usize).saturating_sub(2));
        }
    }
    Ok(cfg)
}

fn clamp_slot(idx: usize, n_slots: usize, max_slot: Option<usize>) -> usize {
    let mut cap = n_slots.saturating_sub(1);
    if let Some(ms) = max_slot {
        cap = cap.min(ms);
    }
    idx.min(cap)
}

fn decode_base_tensor_f32(base: &GgufArtifact, name: &str) -> Result<(Vec<u64>, Encoding, Vec<f32>), String> {
    let slice = base.tensor(name).map_err(|e| format!("tensor {name}: {e}"))?;
    let mut raw = vec![0u8; slice.nbytes as usize];
    let mut reader = slice.source.reader();
    reader
        .seek(SeekFrom::Start(slice.offset))
        .map_err(|e| format!("seek {name}: {e}"))?;
    reader
        .read_exact(&mut raw)
        .map_err(|e| format!("read {name}: {e}"))?;
    let shape = slice.shape.clone();
    let enc = slice.encoding;
    let vals: Vec<f32> = match enc {
        Encoding::F32 => raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Encoding::BF16 => raw
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect(),
        Encoding::F16 => Element::f16()
            .decode_host(&shape, &raw)
            .ok_or_else(|| format!("decode_host F16 failed for {name}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        other => {
            let width = *shape.last().ok_or("empty shape")?;
            let rows: usize = shape[..shape.len() - 1]
                .iter()
                .product::<u64>() as usize;
            let cols = width as usize;
            let src = Element::gguf_source(other, GgufScales::Own, width)
                .ok_or_else(|| format!("unsupported GGUF source {other:?} for {name}"))?;
            let dst = src
                .converted(Layout::Rows8, OperandRecipe::Rounded)
                .ok_or_else(|| format!("no Rows8 conversion for {other:?} ({name})"))?;
            let repacked = dst
                .repack_host(src, &shape, &raw)
                .ok_or_else(|| format!("repack_host failed for {name} ({other:?})"))?;
            let tier = seismic::cpu::Tier::detected().ok_or("no detected CPU tier")?;
            let operand = dst
                .cpu_operand(tier)
                .ok_or_else(|| format!("no CPU operand for {dst:?} ({name})"))?;
            let strides: Vec<u64> = if shape.len() == 2 {
                vec![width, 1]
            } else {
                vec![1]
            };
            // SAFETY: `repacked` is the canonical Rows8 storage for `shape` and lives for this call.
            let weights = unsafe {
                seismic::cpu::Weights::from_tensor(repacked.as_ptr(), &shape, &strides, operand)
            };
            let mut out = vec![0.0f32; rows * cols];
            let nthreads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(rows.max(1));
            let chunk_rows = rows.div_ceil(nthreads);
            std::thread::scope(|scope| {
                for (t_idx, chunk) in out.chunks_mut(chunk_rows * cols).enumerate() {
                    let r_start = t_idx * chunk_rows;
                    let r_count = chunk.len() / cols;
                    let w_ref = &weights;
                    scope.spawn(move || {
                        for i in 0..r_count {
                            w_ref.decode_row(r_start + i, &mut chunk[i * cols..(i + 1) * cols]);
                        }
                    });
                }
            });
            out
        }
    };
    Ok((shape, enc, vals))
}

fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn encode_q8_0_bytes(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32), "Q8_0 requires multiple of 32 elements");
    let nblocks = vals.len() / 32;
    let mut out = Vec::with_capacity(nblocks * 34);
    for block in vals.chunks_exact(32) {
        let mut amax = 0.0f32;
        for &v in block {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let d16 = f32_to_f16(d);
        let d_real = f16_to_f32(d16);
        let inv_d = if d_real != 0.0 { 1.0 / d_real } else { 0.0 };
        out.extend_from_slice(&d16.to_le_bytes());
        for &v in block {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

#[derive(Clone, Copy)]
enum ReorderMode {
    None,
    /// Reorder rows `row_offset..` from grouped `[hk, v_per_k, hdim]` to tiled `[v_per_k, hk, hdim]`.
    VRows { row_offset: usize, hdim: usize },
    /// Reorder columns `0..in_dim` from grouped `[hk, v_per_k, hdim]` to tiled `[v_per_k, hk, hdim]`.
    VCols { hdim: usize },
}

fn compute_folded_lora_delta(
    tensors: &HashMap<String, SafetensorData>,
    key_prefix: &str,
    lora_alpha: f32,
    pass_slots: Option<(usize, usize)>,
    per_pass: bool,
    max_slot: Option<usize>,
    reorder: ReorderMode,
    hk: usize,
    v_per_k: usize,
) -> Result<Option<(usize, usize, Vec<f32>)>, String> {
    let ka = format!("{key_prefix}.lora_a");
    let kb = format!("{key_prefix}.lora_b");
    let (Some(ta), Some(tb)) = (tensors.get(&ka), tensors.get(&kb)) else {
        return Ok(None);
    };
    assert_eq!(ta.shape.len(), 2);
    assert_eq!(tb.shape.len(), 2);
    let rank = ta.shape[0];
    let in_dim = ta.shape[1];
    let out_dim = tb.shape[0];
    assert_eq!(tb.shape[1], rank);
    let scale = if lora_alpha > 0.0 {
        lora_alpha / rank as f32
    } else {
        1.0
    };
    let mut gate = vec![1.0f32; rank];
    if per_pass {
        if let Some((p_idx, rem_idx)) = pass_slots {
            let kp = format!("{key_prefix}.pass_delta");
            let kr = format!("{key_prefix}.rem_delta");
            if let (Some(tp), Some(tr)) = (tensors.get(&kp), tensors.get(&kr)) {
                let ns = tp.shape[0];
                let pi = clamp_slot(p_idx, ns, max_slot);
                let ri = clamp_slot(rem_idx, ns, max_slot);
                for r in 0..rank {
                    gate[r] += tp.data[pi * rank + r] + tr.data[ri * rank + r];
                }
            }
        }
    }
    // b_eff [out_dim, rank]
    let mut b_eff = vec![0.0f32; out_dim * rank];
    for o in 0..out_dim {
        for r in 0..rank {
            b_eff[o * rank + r] = tb.data[o * rank + r] * (gate[r] * scale);
        }
    }
    // Compute ΔW = b_eff [out_dim, rank] @ lora_a [rank, in_dim] in parallel over output rows.
    let mut delta = vec![0.0f32; out_dim * in_dim];
    let a = &ta.data;
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(out_dim.max(1));
    let chunk_rows = out_dim.div_ceil(nthreads);
    std::thread::scope(|scope| {
        for (t_idx, chunk) in delta.chunks_mut(chunk_rows * in_dim).enumerate() {
            let o_start = t_idx * chunk_rows;
            let o_count = chunk.len() / in_dim;
            let b_ref = &b_eff;
            scope.spawn(move || {
                for oi in 0..o_count {
                    let o = o_start + oi;
                    let out_row = &mut chunk[oi * in_dim..(oi + 1) * in_dim];
                    for r in 0..rank {
                        let coeff = b_ref[o * rank + r];
                        let a_row = &a[r * in_dim..(r + 1) * in_dim];
                        for c in 0..in_dim {
                            out_row[c] += coeff * a_row[c];
                        }
                    }
                }
            });
        }
    });
    // Apply exact HF grouped -> GGUF tiled V-head permutation when needed.
    match reorder {
        ReorderMode::None => Ok(Some((out_dim, in_dim, delta))),
        ReorderMode::VRows { row_offset, hdim } => {
            let v_rows = hk * v_per_k * hdim;
            assert_eq!(row_offset + v_rows, out_dim);
            let mut permuted = delta.clone();
            for v in 0..v_per_k {
                for k in 0..hk {
                    for h in 0..hdim {
                        let dst_r = row_offset + (v * hk + k) * hdim + h;
                        let src_r = row_offset + (k * v_per_k + v) * hdim + h;
                        permuted[dst_r * in_dim..(dst_r + 1) * in_dim]
                            .copy_from_slice(&delta[src_r * in_dim..(src_r + 1) * in_dim]);
                    }
                }
            }
            Ok(Some((out_dim, in_dim, permuted)))
        }
        ReorderMode::VCols { hdim } => {
            assert_eq!(hk * v_per_k * hdim, in_dim);
            let mut permuted = vec![0.0f32; out_dim * in_dim];
            for r in 0..out_dim {
                let src = &delta[r * in_dim..(r + 1) * in_dim];
                let dst = &mut permuted[r * in_dim..(r + 1) * in_dim];
                for v in 0..v_per_k {
                    for k in 0..hk {
                        let dst_off = (v * hk + k) * hdim;
                        let src_off = (k * v_per_k + v) * hdim;
                        dst[dst_off..dst_off + hdim].copy_from_slice(&src[src_off..src_off + hdim]);
                    }
                }
            }
            Ok(Some((out_dim, in_dim, permuted)))
        }
    }
}

struct PlannedTensor {
    name: String,
    /// Logical row-major dims (`[out, in]` or `[len]`). Written reversed in GGUF header!
    logical_dims: Vec<u64>,
    ggml_type: u32,
    nbytes: u64,
    offset: u64,
    kind: TensorBuildKind,
}

enum TensorBuildKind {
    Immediate(Vec<u8>),
    Merged {
        base_name: String,
        adapter_prefix: String,
        pass_slots: Option<(usize, usize)>,
        per_pass: bool,
        reorder: ReorderMode,
    },
}

fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

fn ggml_nbytes(ggml_type: u32, nelem: u64) -> u64 {
    match ggml_type {
        GGML_TYPE_F32 => nelem * 4,
        GGML_TYPE_BF16 => nelem * 2,
        GGML_TYPE_Q8_0 => {
            assert!(nelem.is_multiple_of(32));
            (nelem / 32) * 34
        }
        _ => unreachable!(),
    }
}

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut base_path: Option<PathBuf> = None;
    let mut adapter_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut num_passes: usize = 2;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => {
                i += 1;
                base_path = Some(PathBuf::from(&args[i]));
            }
            "--adapter" => {
                i += 1;
                adapter_path = Some(PathBuf::from(&args[i]));
            }
            "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(&args[i]));
            }
            "--passes" => {
                i += 1;
                num_passes = args[i].parse().map_err(|e| format!("bad --passes: {e}"))?;
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }
    let base_path = base_path.ok_or("missing --base <gguf>")?;
    let adapter_path = adapter_path.ok_or("missing --adapter <safetensors>")?;
    let output_path = output_path.ok_or("missing --output <overlay.gguf>")?;
    if num_passes < 2 {
        return Err("--passes must be >= 2".into());
    }

    let t0 = Instant::now();
    println!("Opening base GGUF: {}", base_path.display());
    let base = GgufArtifact::open(&base_path).map_err(|e| format!("open base GGUF: {e}"))?;
    let dir = base.directory();
    let arch = dir
        .value("general.architecture")
        .and_then(Value::string)
        .ok_or("missing general.architecture")?;
    if arch != "qwen4exp" {
        return Err(format!("expected qwen4exp base GGUF, got {arch}"));
    }
    let n_layers = dir
        .value("qwen4exp.block_count")
        .and_then(Value::unsigned)
        .ok_or("missing qwen4exp.block_count")? as usize;
    let hidden = dir
        .value("qwen4exp.embedding_length")
        .and_then(Value::unsigned)
        .ok_or("missing qwen4exp.embedding_length")? as usize;
    let hc_streams = dir
        .value("qwen4exp.hyper_connection.count")
        .and_then(Value::unsigned)
        .ok_or("missing qwen4exp.hyper_connection.count")? as usize;
    let hc_dim = hidden * hc_streams;
    let full_attn_interval = dir
        .value("qwen4exp.full_attention_interval")
        .and_then(Value::unsigned)
        .unwrap_or(4) as usize;
    let hk = dir
        .value("qwen4exp.ssm.group_count")
        .and_then(Value::unsigned)
        .ok_or("missing qwen4exp.ssm.group_count")? as usize;
    let hv = dir
        .value("qwen4exp.ssm.time_step_rank")
        .and_then(Value::unsigned)
        .ok_or("missing qwen4exp.ssm.time_step_rank")? as usize;
    let ssm_head_dim = dir
        .value("qwen4exp.ssm.state_size")
        .and_then(Value::unsigned)
        .ok_or("missing qwen4exp.ssm.state_size")? as usize;
    let v_per_k = hv / hk;
    assert_eq!(hk * v_per_k, hv);

    println!(
        "Base qwen4exp: layers={n_layers}, hidden={hidden}, streams={hc_streams} (hc_dim={hc_dim}), GDN HK={hk} HV={hv} S={ssm_head_dim}"
    );

    println!("Loading safetensors adapter: {}", adapter_path.display());
    let lcfg = load_loop_config(&adapter_path)?;
    let st = load_safetensors(&adapter_path)?;
    println!(
        "Loaded {} safetensors tensors; core=[{}..{}), coda={}, passes={}, lora_alpha={}",
        st.len(),
        lcfg.core_start,
        lcfg.core_end,
        lcfg.coda_lora_layers,
        num_passes,
        lcfg.lora_alpha
    );

    // Quick Q8_0 roundtrip sanity check against Seismic's own Q8_0 decoder!
    {
        let sample: Vec<f32> = (0..64).map(|k| ((k as f32) - 31.5) * 0.03125).collect();
        let encoded = encode_q8_0_bytes(&sample);
        let src = Element::gguf_source(Encoding::Q8_0, GgufScales::Own, 64).unwrap();
        let dst = src.converted(Layout::Packet, OperandRecipe::Rounded).unwrap();
        let repacked = dst.repack_host(src, &[1, 64], &encoded).unwrap();
        let decoded = dst.decode_host(&[1, 64], &repacked).unwrap();
        let max_err = sample
            .iter()
            .zip(&decoded)
            .map(|(&a, &b)| (a as f64 - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-2, "Q8_0 sanity check failed: max_err={max_err}");
        println!("Q8_0 self-check against Seismic decoder passed (max_err={max_err:.6})");
    }

    let req = |name: &str| -> Result<&SafetensorData, String> {
        st.get(name)
            .ok_or_else(|| format!("missing required adapter tensor {name}"))
    };

    let mut planned: Vec<PlannedTensor> = Vec::new();
    let mut cur_offset = 0u64;
    let mut push_tensor = |name: String, logical_dims: Vec<u64>, ggml_type: u32, kind: TensorBuildKind| {
        let nelem: u64 = logical_dims.iter().product();
        let nbytes = ggml_nbytes(ggml_type, nelem);
        let offset = align_up(cur_offset, ALIGNMENT);
        cur_offset = offset + nbytes;
        planned.push(PlannedTensor {
            name,
            logical_dims,
            ggml_type,
            nbytes,
            offset,
            kind,
        });
    };

    let core_len = lcfg.core_end - lcfg.core_start;

    // 1. Pre-folded HCWorkspaceEntry & HCCrossPassMixer per extra pass p in 1..num_passes
    for p in 1..num_passes {
        let p_idx = p - 1;
        let rem_idx = num_passes - 1 - p;

        let norm_s = req("workspace_entry.norm_s.weight")?;
        let norm_a = req("workspace_entry.norm_a.weight")?;
        let entry_a = req("workspace_entry.entry_a")?;
        let entry_b = req("workspace_entry.entry_b")?;
        let mut gs = req("workspace_entry.g_state_base")?.data.clone();
        let mut gm = req("workspace_entry.g_mix_base")?.data.clone();
        if lcfg.per_pass_conditioning {
            if let (Some(gsp), Some(gsr), Some(gmp), Some(gmr)) = (
                st.get("workspace_entry.g_state_pass"),
                st.get("workspace_entry.g_state_rem"),
                st.get("workspace_entry.g_mix_pass"),
                st.get("workspace_entry.g_mix_rem"),
            ) {
                let ns = gsp.shape[0];
                let pi = clamp_slot(p_idx, ns, lcfg.max_slot);
                let ri = clamp_slot(rem_idx, ns, lcfg.max_slot);
                for j in 0..hc_dim {
                    gs[j] += gsp.data[pi * hc_dim + j] + gsr.data[ri * hc_dim + j];
                    gm[j] += gmp.data[pi * hc_dim + j] + gmr.data[ri * hc_dim + j];
                }
            }
        }
        for v in &mut gs {
            *v = v.tanh();
        }
        push_tensor(
            format!("loop.p{p}.entry.norm_s.weight"),
            vec![hc_dim as u64],
            GGML_TYPE_F32,
            TensorBuildKind::Immediate(encode_f32_bytes(&norm_s.data)),
        );
        push_tensor(
            format!("loop.p{p}.entry.norm_a.weight"),
            vec![hc_dim as u64],
            GGML_TYPE_F32,
            TensorBuildKind::Immediate(encode_f32_bytes(&norm_a.data)),
        );
        push_tensor(
            format!("loop.p{p}.entry.entry_a.weight"),
            vec![entry_a.shape[0] as u64, entry_a.shape[1] as u64],
            GGML_TYPE_F32,
            TensorBuildKind::Immediate(encode_f32_bytes(&entry_a.data)),
        );
        push_tensor(
            format!("loop.p{p}.entry.entry_b.weight"),
            vec![entry_b.shape[0] as u64, entry_b.shape[1] as u64],
            GGML_TYPE_F32,
            TensorBuildKind::Immediate(encode_f32_bytes(&entry_b.data)),
        );
        push_tensor(
            format!("loop.p{p}.entry.gs_eff"),
            vec![hc_dim as u64],
            GGML_TYPE_F32,
            TensorBuildKind::Immediate(encode_f32_bytes(&gs)),
        );
        push_tensor(
            format!("loop.p{p}.entry.gm_eff"),
            vec![hc_dim as u64],
            GGML_TYPE_F32,
            TensorBuildKind::Immediate(encode_f32_bytes(&gm)),
        );

        for step in 0..core_len {
            let pfx = format!("core_steps.{step}.mixer.");
            let nw = req(&format!("{pfx}norm.weight"))?;
            let ma = req(&format!("{pfx}mix_a"))?;
            let mb = req(&format!("{pfx}mix_b"))?;
            let mut gv = req(&format!("{pfx}gamma"))?.data.clone();
            let mut dv = req(&format!("{pfx}delta_kappa"))?.data.clone();
            if lcfg.per_pass_conditioning {
                if let (Some(gp), Some(gr), Some(dp), Some(dr)) = (
                    st.get(&format!("{pfx}gamma_pass")),
                    st.get(&format!("{pfx}gamma_rem")),
                    st.get(&format!("{pfx}dkappa_pass")),
                    st.get(&format!("{pfx}dkappa_rem")),
                ) {
                    let ns = gp.shape[0];
                    let pi = clamp_slot(p_idx, ns, lcfg.max_slot);
                    let ri = clamp_slot(rem_idx, ns, lcfg.max_slot);
                    for j in 0..hc_dim {
                        gv[j] += gp.data[pi * hc_dim + j] + gr.data[ri * hc_dim + j];
                        dv[j] += dp.data[pi * hc_dim + j] + dr.data[ri * hc_dim + j];
                    }
                }
            }
            push_tensor(
                format!("loop.p{p}.step.{step}.mixer.norm.weight"),
                vec![hc_dim as u64],
                GGML_TYPE_F32,
                TensorBuildKind::Immediate(encode_f32_bytes(&nw.data)),
            );
            push_tensor(
                format!("loop.p{p}.step.{step}.mixer.mix_a.weight"),
                vec![ma.shape[0] as u64, ma.shape[1] as u64],
                GGML_TYPE_F32,
                TensorBuildKind::Immediate(encode_f32_bytes(&ma.data)),
            );
            push_tensor(
                format!("loop.p{p}.step.{step}.mixer.mix_b.weight"),
                vec![mb.shape[0] as u64, mb.shape[1] as u64],
                GGML_TYPE_F32,
                TensorBuildKind::Immediate(encode_f32_bytes(&mb.data)),
            );
            push_tensor(
                format!("loop.p{p}.step.{step}.mixer.g_eff"),
                vec![hc_dim as u64],
                GGML_TYPE_F32,
                TensorBuildKind::Immediate(encode_f32_bytes(&gv)),
            );
            push_tensor(
                format!("loop.p{p}.step.{step}.mixer.dk_eff"),
                vec![hc_dim as u64],
                GGML_TYPE_F32,
                TensorBuildKind::Immediate(encode_f32_bytes(&dv)),
            );
        }
    }

    let qk_rows = 2 * hk * ssm_head_dim;
    let layer_targets = |is_attn: bool| -> Vec<(&'static str, &'static str, ReorderMode)> {
        let mut v = Vec::new();
        if is_attn {
            v.push(("attn_q.weight", "self_attn.q_proj", ReorderMode::None));
            v.push(("attn_k.weight", "self_attn.k_proj", ReorderMode::None));
            v.push(("attn_v.weight", "self_attn.v_proj", ReorderMode::None));
            v.push(("attn_output.weight", "self_attn.o_proj", ReorderMode::None));
        } else {
            v.push((
                "attn_qkv.weight",
                "linear_attn.in_proj_qkv",
                ReorderMode::VRows {
                    row_offset: qk_rows,
                    hdim: ssm_head_dim,
                },
            ));
            v.push((
                "attn_gate.weight",
                "linear_attn.in_proj_z",
                ReorderMode::VRows {
                    row_offset: 0,
                    hdim: ssm_head_dim,
                },
            ));
            v.push((
                "ssm_alpha.weight",
                "linear_attn.in_proj_a",
                ReorderMode::VRows {
                    row_offset: 0,
                    hdim: 1,
                },
            ));
            v.push((
                "ssm_beta.weight",
                "linear_attn.in_proj_b",
                ReorderMode::VRows {
                    row_offset: 0,
                    hdim: 1,
                },
            ));
            v.push((
                "ssm_out.weight",
                "linear_attn.out_proj",
                ReorderMode::VCols { hdim: ssm_head_dim },
            ));
        }
        v.push(("ffn_gate_inp.weight", "mlp.gate", ReorderMode::None));
        v.push(("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj", ReorderMode::None));
        v.push(("ffn_up_shexp.weight", "mlp.shared_expert.up_proj", ReorderMode::None));
        v.push(("ffn_down_shexp.weight", "mlp.shared_expert.down_proj", ReorderMode::None));
        v
    };

    let target_ggml_type = |base_enc: Encoding| -> u32 {
        match base_enc {
            Encoding::F32 => GGML_TYPE_F32,
            Encoding::BF16 | Encoding::F16 => GGML_TYPE_BF16,
            _ => GGML_TYPE_Q8_0,
        }
    };

    // 2. Pass-p merged core layers (p in 1..num_passes, lid in core_start..core_end)
    for p in 1..num_passes {
        let p_idx = p - 1;
        let rem_idx = num_passes - 1 - p;
        for step in 0..core_len {
            let lid = lcfg.core_start + step;
            let is_attn = (lid + 1).is_multiple_of(full_attn_interval);
            for (gguf_suffix, lora_suffix, reorder) in layer_targets(is_attn) {
                let adapter_prefix = format!("core_steps.{step}.layer.{lora_suffix}");
                if !st.contains_key(&format!("{adapter_prefix}.lora_a")) {
                    continue;
                }
                let base_name = format!("blk.{lid}.{gguf_suffix}");
                let desc = dir
                    .tensor(&base_name)
                    .ok_or_else(|| format!("missing base tensor {base_name}"))?;
                let ggml_type = target_ggml_type(desc.encoding);
                push_tensor(
                    format!("loop.p{p}.blk.{lid}.{gguf_suffix}"),
                    desc.shape.clone(),
                    ggml_type,
                    TensorBuildKind::Merged {
                        base_name,
                        adapter_prefix,
                        pass_slots: Some((p_idx, rem_idx)),
                        per_pass: lcfg.per_pass_conditioning,
                        reorder,
                    },
                );
            }
        }
    }

    // 3. Coda merged layers (lid in core_end..core_end + coda_lora_layers), overriding base names!
    let n_coda = lcfg.coda_lora_layers.min(n_layers.saturating_sub(lcfg.core_end));
    for j in 0..n_coda {
        let lid = lcfg.core_end + j;
        let is_attn = (lid + 1).is_multiple_of(full_attn_interval);
        for (gguf_suffix, lora_suffix, reorder) in layer_targets(is_attn) {
            let adapter_prefix = format!("coda.{j}.{lora_suffix}");
            if !st.contains_key(&format!("{adapter_prefix}.lora_a")) {
                continue;
            }
            let base_name = format!("blk.{lid}.{gguf_suffix}");
            let desc = dir
                .tensor(&base_name)
                .ok_or_else(|| format!("missing base tensor {base_name}"))?;
            let ggml_type = target_ggml_type(desc.encoding);
            push_tensor(
                base_name.clone(),
                desc.shape.clone(),
                ggml_type,
                TensorBuildKind::Merged {
                    base_name,
                    adapter_prefix,
                    pass_slots: None,
                    per_pass: false,
                    reorder,
                },
            );
        }
    }

    println!(
        "Planned {} overlay tensors ({:.2} MiB payload); writing GGUF v3 to {}",
        planned.len(),
        cur_offset as f64 / (1024.0 * 1024.0),
        output_path.display()
    );

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let out_file =
        File::create(&output_path).map_err(|e| format!("create {}: {e}", output_path.display()))?;
    let mut w = BufWriter::with_capacity(8 << 20, out_file);

    // GGUF v3 header
    let meta_count: u64 = 7;
    w.write_all(b"GGUF").map_err(|e| e.to_string())?;
    w.write_all(&3u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(planned.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&meta_count.to_le_bytes())
        .map_err(|e| e.to_string())?;

    // Metadata KVs
    let write_u32_kv = |w: &mut BufWriter<File>, k: &str, v: u32| -> Result<(), String> {
        write_gguf_str(w, k).map_err(|e| e.to_string())?;
        w.write_all(&GGUF_META_UINT32.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
    };
    write_gguf_str(&mut w, "qwen4exp.loop.overlay").map_err(|e| e.to_string())?;
    w.write_all(&GGUF_META_BOOL.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&[1u8]).map_err(|e| e.to_string())?;
    write_u32_kv(&mut w, "qwen4exp.loop.core_start", lcfg.core_start as u32)?;
    write_u32_kv(&mut w, "qwen4exp.loop.core_end", lcfg.core_end as u32)?;
    write_u32_kv(&mut w, "qwen4exp.loop.num_passes", num_passes as u32)?;
    write_u32_kv(&mut w, "qwen4exp.loop.entry_rank", lcfg.entry_rank as u32)?;
    write_u32_kv(&mut w, "qwen4exp.loop.mixer_rank", lcfg.mixer_rank as u32)?;
    write_gguf_str(&mut w, "qwen4exp.loop.norm_eps").map_err(|e| e.to_string())?;
    w.write_all(&GGUF_META_FLOAT32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&1e-6f32.to_le_bytes())
        .map_err(|e| e.to_string())?;

    // Tensor info table (GGUF dims are reversed relative to logical row-major dims!)
    for t in &planned {
        write_gguf_str(&mut w, &t.name).map_err(|e| e.to_string())?;
        w.write_all(&(t.logical_dims.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for &d in t.logical_dims.iter().rev() {
            w.write_all(&d.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&t.ggml_type.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&t.offset.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }

    // Pad header to ALIGNMENT
    w.flush().map_err(|e| e.to_string())?;
    let header_end = w.stream_position().map_err(|e| e.to_string())?;
    let data_start = align_up(header_end, ALIGNMENT);
    let pad = (data_start - header_end) as usize;
    if pad > 0 {
        w.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
    }

    // Stream tensor payloads in order
    let mut written_rel = 0u64;
    let total = planned.len();
    for (idx, t) in planned.into_iter().enumerate() {
        if t.offset > written_rel {
            let p = (t.offset - written_rel) as usize;
            w.write_all(&vec![0u8; p]).map_err(|e| e.to_string())?;
            written_rel = t.offset;
        }
        let bytes = match t.kind {
            TensorBuildKind::Immediate(b) => b,
            TensorBuildKind::Merged {
                base_name,
                adapter_prefix,
                pass_slots,
                per_pass,
                reorder,
            } => {
                let (shape, _enc, mut vals) = decode_base_tensor_f32(&base, &base_name)?;
                let (out_dim, in_dim, delta) = compute_folded_lora_delta(
                    &st,
                    &adapter_prefix,
                    lcfg.lora_alpha,
                    pass_slots,
                    per_pass,
                    lcfg.max_slot,
                    reorder,
                    hk,
                    v_per_k,
                )?
                .ok_or_else(|| format!("missing LoRA {adapter_prefix}"))?;
                assert_eq!(shape, vec![out_dim as u64, in_dim as u64]);
                assert_eq!(vals.len(), delta.len());
                for (dst, &d) in vals.iter_mut().zip(&delta) {
                    *dst += d;
                }
                match t.ggml_type {
                    GGML_TYPE_F32 => encode_f32_bytes(&vals),
                    GGML_TYPE_BF16 => encode_bf16_bytes(&vals),
                    GGML_TYPE_Q8_0 => encode_q8_0_bytes(&vals),
                    _ => unreachable!(),
                }
            }
        };
        assert_eq!(
            bytes.len() as u64,
            t.nbytes,
            "byte length mismatch for {}",
            t.name
        );
        w.write_all(&bytes).map_err(|e| e.to_string())?;
        written_rel += t.nbytes;
        if (idx + 1).is_multiple_of(30) || idx + 1 == total {
            println!(
                "  [{}/{}] wrote {} ({:.1} MiB so far, {:.1}s)",
                idx + 1,
                total,
                t.name,
                written_rel as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);

    // Validate the generated GGUF with `GgufArtifact::open`!
    let check = GgufArtifact::open(&output_path)
        .map_err(|e| format!("self-validation of generated overlay GGUF failed: {e}"))?;
    println!(
        "DONE in {:.1}s! Validated overlay GGUF: {} tensors, {:.2} MiB",
        t0.elapsed().as_secs_f64(),
        check.directory().tensors.len(),
        std::fs::metadata(&output_path)
            .map_err(|e| e.to_string())?
            .len() as f64
            / (1024.0 * 1024.0)
    );
    Ok(())
}
