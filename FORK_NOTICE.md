# Experimental Fork Notice (`qoder3/magnitude`, branch `exp/looped-qwen4exp`)

This branch is an **unofficial experimental fork** based on [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude) (Apache License 2.0, Copyright 2026 Magnitude AI Inc.).

It is **not** an official Magnitude release and is **not** endorsed by Magnitude AI Inc. Please report any issues with this fork or its pre-releases only to `qoder3/magnitude`, not to upstream `magnitudedev/magnitude`.

## Summary of Modifications (Apache 2.0 Section 4(b))

Relative to upstream `magnitudedev/magnitude` `main`, this branch combines three sets of modifications:

1. **Opt-in SSD Prefix Cache** (based on `feat/ssd-prefix-cache`, PR #340):
   - Content-addressed KV block persistence and recurrent-state (GDN/SSM) checkpointing to SSD across worker restarts (`MAGNITUDE_PREFIX_CACHE_ENABLE=1`).
   - Lazy idle-debounce and shutdown flushing, configurable disk budget (`MAGNITUDE_PREFIX_CACHE_MAX_MB`), TTL, and compute-gated admission.
2. **Native Looped `qwen4exp` Support (`T=2`, Apple Silicon Metal + CPU)**:
   - Transparent overlay GGUF shard mounting (`MAGNITUDE_QWEN4EXP_LOOP_OVERLAY`) in `inference/engine/artifacts/src/gguf.rs`.
   - Pre-folded overlay generator (`inference/engine/executor/examples/build_loop_overlay.rs`) supporting `alesha-pro/Looped-Qwen3.8-Flash-Next` (`HCWorkspaceEntry`, `HCCrossPassMixer`, core pass-1 and coda LoRA folding with exact HF-to-GGUF V-head permutation).
   - Native Metal and CPU kernels (`hc_loop_entry`, `hc_loop_mixer`) in `inference/engine/kernels/kernels/`.
   - 64-logical-layer unrolling and certified/bound transition graphs with automatic 48-layer physical MoE expert deduplication across passes in `inference/engine/families/{contracts,qwen4exp}` and `inference/engine/executor`.
3. **Expanded GBNF Grammar AST Node Limit for Large MCP Toolsets**:
   - Raised `MAX_NODES` from `100_000` to `1_000_000` in `inference/engine/grammar/src/gbnf.rs` (proportional to the existing 8 MiB `MAX_SOURCE` cap) so agents with large multi-MCP tool schemas do not fail with `grammar exceeds node limit`.

## Platform & Weight Licensing Notes

- **Supported backend in this experimental build:** macOS Apple Silicon (`aarch64-apple-darwin`, Metal + CPU). CUDA and Vulkan native kernels for `hc_loop_entry`/`hc_loop_mixer` are not included in this build.
- **No model weights or adapter files are redistributed** in this repository or its releases. Users obtain base GGUF weights and the loop adapter directly from their respective upstream sources under their own licenses:
  - Base `Qwen3.8-Flash-Next` weights: Qwen Community License 1.0 (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`).
  - Looped adapter weights & reference design: [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) and [alesha-pro/Strata](https://github.com/alesha-pro/Strata) (MIT).
