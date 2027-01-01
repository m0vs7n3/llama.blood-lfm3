#!/usr/bin/env bash
# Downloads the PR 3A models into models/ and checks their SHA-256. Files already there are kept.
# Run from the repo root: bash tests/fetch_models_v2.sh   (about 8.5 GB)
# Test: tests/check_v2_scripts.py
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
MODELS_DIR="${MODELS_DIR:-models}"
mkdir -p -- "$MODELS_DIR"

PART=""
cleanup() {
  if [ -n "${PART:-}" ]; then rm -f -- "$PART"; fi
}
trap cleanup EXIT

check_regular_or_absent() { # PATH LABEL
  if [ -L "$1" ] || { [ -e "$1" ] && [ ! -f "$1" ]; }; then
    echo "unsafe $2 path (symlink or non-regular file): $1" >&2
    exit 1
  fi
}

get() { # get FILE SHA256 HF_REPO HF_FILE
  local file="$1" sum="$2" repo="$3" remote="$4"
  local f="$MODELS_DIR/$file" url="https://huggingface.co/$repo/resolve/main/$remote"
  check_regular_or_absent "$f" target
  check_regular_or_absent "$f.part" part
  if [ -s "$f" ]; then
    printf '%s  %s\n' "$sum" "$f" | shasum -a 256 -c - || { echo "wrong checksum: $f"; exit 1; }
    return 0
  fi
  PART="$(mktemp "$MODELS_DIR/.${file}.part.XXXXXX")"
  check_regular_or_absent "$PART" part
  curl -fL --retry 5 --no-progress-meter -o "$PART" "$url"
  if ! printf '%s  %s\n' "$sum" "$PART" | shasum -a 256 -c -; then
    echo "wrong checksum: $PART" >&2
    exit 1
  fi
  check_regular_or_absent "$f" target
  mv -- "$PART" "$f"
  PART=""
}
get qwen3-0.6b-q4_k_m.gguf ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_K_M.gguf
get qwen3-0.6b-q8_0.gguf 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf
get qwen3-4b-q4_k_m.gguf 7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5 Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf
get l31-8b-q4_k_m.gguf 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
