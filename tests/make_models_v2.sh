#!/usr/bin/env bash
# Builds the PR 2 test models from the Q4_0 files: bash tests/make_models_v2.sh
# Requantizing loses quality, so these files are for parity checks only. Finished files are kept.
# models/ is gitignored. There is no 3B F16 file: it needs about 6.4 GB, too much for a 16 GB machine.
set -euo pipefail
cd "$(dirname "$0")/.."
Q=bench/baseline/llama-b13707/llama-quantize

make_model() { # IN OUT TYPE
  if [ -s "$2" ]; then echo "keep $2"; return; fi
  [ -s "$1" ] || { echo "missing $1"; exit 1; }
  # Only a finished file gets the final name, so an interrupted run cannot leave a broken model.
  "$Q" --allow-requantize "$1" "$2.part" "$3" 8 >"$2.log" 2>&1 || { tail -20 "$2.log"; echo "llama-quantize failed for $2"; exit 1; }
  mv "$2.part" "$2"
  echo "made $2"
}

make_model models/l32-1b-q4_0.gguf models/l32-1b-q4_k_m.gguf Q4_K_M
make_model models/l32-1b-q4_0.gguf models/l32-1b-q8_0.gguf Q8_0
make_model models/l32-1b-q4_0.gguf models/l32-1b-f16.gguf F16
make_model models/l32-1b-q4_0.gguf models/l32-1b-bf16.gguf BF16
make_model models/l32-3b-q4_0.gguf models/l32-3b-q4_k_m.gguf Q4_K_M
