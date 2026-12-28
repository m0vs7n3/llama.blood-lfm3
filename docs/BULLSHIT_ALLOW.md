# Scanner allowlist

Only entries reviewed as acceptable false positives or justified structural/large-file
exceptions are listed here. Every entry has a reason, owner and expiry.

## bench/modal_cuda.py
- reason: the opt/blood paths are inside the ephemeral remote Modal container image, not host paths.
- owner: lfm-lead
- expiry: 2027-06-30
- rule: absolute_path

## src/kernels/cuda/common.cuh
- reason: The file header is a documented kernel-argument table, not commented-out code; false positive.
- owner: lfm-lead
- expiry: 2027-06-30
- rule: commented_code

## src/cpu_bridge.c
- reason: Per-kernel scalar dispatch/ABI boilerplate (nested-loop closings and attention contract setup) is structural; extracting helpers would add indirection to independent kernel handlers.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/d1.blood
- reason: Single-module d1 grammar, calibration, readouts and CLI; justification recorded in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/cpu_bridge.c
- reason: Scalar reference kernels for every bridge op are kept in one translation unit for CPU parity builds; justification in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/vulkan_bridge.c
- reason: Complete bc_* Vulkan ABI, loader and kernel contracts in one translation unit; justification in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/kernels/vulkan/**
- reason: Structural GLSL per-unit preamble/layout and include-helper repetition after inc/*.inc dedupe; not duplicated logic (one residual duplicate in mul_mm_dec_q6_K_r1h.comp is queued for kernel-slimmer).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: duplicate_function

## src/kernels/vulkan/**
- reason: Structural GLSL per-unit preamble/layout and include-helper repetition after inc/*.inc dedupe; kernel bodies share boilerplate layout/bindings, not algorithm logic.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/matmul_dec.metal
- reason: Repeated Metal kernel parameter lists for the r8/r1/r16 decode variants are structural ABI declarations, not duplicated logic.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/matmul_pre.metal
- reason: Repeated vector-store lines write decoded quant rows in the three prefill decoders; structural vectorization boilerplate.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block
