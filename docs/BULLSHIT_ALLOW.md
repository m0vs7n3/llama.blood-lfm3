# Scanner allowlist

Only entries reviewed as acceptable false positives or justified structural/large-file
exceptions are listed here. Every entry has a reason, owner and expiry.

## bench/modal_cuda.py
- reason: the opt/blood paths are inside the ephemeral remote Modal container image, not host paths.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: absolute_path

## src/kernels/cuda/common.cuh
- reason: The file header is a documented kernel-argument table, not commented-out code; false positive.
- owner: m0vs7n3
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

## src/kernels/vulkan/add.comp
- reason: Structural GLSL per-unit preamble/layout repetition after inc/*.inc dedupe; kernel body shares bindings boilerplate, not algorithm logic.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/add_rms_norm.comp
- reason: Structural GLSL per-unit preamble/layout repetition after inc/*.inc dedupe; kernel body shares bindings boilerplate, not algorithm logic.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/d1_logits.comp
- reason: Structural GLSL per-unit preamble/layout repetition after inc/*.inc dedupe; kernel body shares bindings boilerplate, not algorithm logic.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/lfm3_ffn_gu_q4_K_r1.comp
- reason: Structural GLSL per-unit preamble/layout repetition after inc/*.inc dedupe; kernel body shares bindings boilerplate, not algorithm logic.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/mul_mm_dec_q4_K_r1.comp
- reason: Structural GLSL per-unit preamble/layout repetition after inc/*.inc dedupe; kernel body shares bindings boilerplate, not algorithm logic.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/vulkan_bridge.c
- reason: Repeated error-cleanup paths in bc_cb_begin_impl release partially constructed Vulkan objects before returning; structural C cleanup boilerplate.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/matmul_dec.metal
- reason: Upstream Metal decode matmul variants repeat structural threadgroup/loop setup across quant types.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/matmul_pre.metal
- reason: Upstream Metal prefill matmul variants repeat structural threadgroup/loop setup across quant types.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block
