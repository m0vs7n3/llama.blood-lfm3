#!/usr/bin/env bash
# Builds the PR 2 test models from the Q4_0 files: bash tests/make_models_v2.sh
# Requantizing loses quality, so these files are for parity checks only. Finished files are kept.
# models/ is gitignored. There is no 3B F16 file: it needs about 6.4 GB, too much for a 16 GB machine.
# Test: tests/check_v2_scripts.py
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
MODELS_DIR="${MODELS_DIR:-models}"
Q="${LLAMA_QUANTIZE:-bench/baseline/llama-b13707/llama-quantize}"

WORK=""
cleanup() {
  if [ -n "${WORK:-}" ]; then rm -rf -- "$WORK"; fi
}
trap cleanup EXIT

check_regular_or_absent() { # PATH LABEL
  if [ -L "$1" ] || { [ -e "$1" ] && [ ! -f "$1" ]; }; then
    echo "unsafe $2 path (symlink or non-regular file): $1" >&2
    exit 1
  fi
}

make_model() { # IN OUT TYPE
  local src="$1" out="$2" type="$3"
  check_regular_or_absent "$out" target
  check_regular_or_absent "$out.part" part
  if [ -s "$out" ]; then echo "keep $out"; return 0; fi
  [ -s "$src" ] || { echo "missing $src" >&2; exit 1; }
  local outdir base tmp_out log
  outdir="$(dirname -- "$out")"
  base="$(basename -- "$out")"
  mkdir -p -- "$outdir"
  WORK="$(mktemp -d "$outdir/.make_models.XXXXXX")"
  tmp_out="$WORK/$base"
  log="$WORK/quantize.log"
  # Only a finished, verified file gets the final name, so an interrupted run cannot leave a broken model.
  "$Q" --allow-requantize "$src" "$tmp_out" "$type" 8 >"$log" 2>&1 || { tail -20 "$log"; echo "llama-quantize failed for $out" >&2; exit 1; }
  if [ -L "$tmp_out" ] || [ ! -f "$tmp_out" ] || [ ! -s "$tmp_out" ]; then
    echo "llama-quantize produced no regular output for $out" >&2
    exit 1
  fi
  check_regular_or_absent "$out" target
  mv -- "$tmp_out" "$out"
  rm -rf -- "$WORK"
  WORK=""
  echo "made $out"
}

make_model "$MODELS_DIR/l32-1b-q4_0.gguf" "$MODELS_DIR/l32-1b-q4_k_m.gguf" Q4_K_M
make_model "$MODELS_DIR/l32-1b-q4_0.gguf" "$MODELS_DIR/l32-1b-q8_0.gguf" Q8_0
make_model "$MODELS_DIR/l32-1b-q4_0.gguf" "$MODELS_DIR/l32-1b-f16.gguf" F16
make_model "$MODELS_DIR/l32-1b-q4_0.gguf" "$MODELS_DIR/l32-1b-bf16.gguf" BF16
make_model "$MODELS_DIR/l32-3b-q4_0.gguf" "$MODELS_DIR/l32-3b-q4_k_m.gguf" Q4_K_M
