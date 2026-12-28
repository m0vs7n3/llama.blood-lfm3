# Scanner allowlist

Only entries reviewed as acceptable false positives are listed here. Every entry
has a reason, owner and expiry.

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

