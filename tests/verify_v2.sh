#!/usr/bin/env bash
# Run from the repo root: bash tests/verify_v2.sh pr1|pr2|pr3a|pr4a|pr4b|pr5a|pr5b
# Every stage first runs the frozen `bash tests/verify.sh m5`, then the zero-network seal check,
# then its own checks. Raw output goes to verify-output/. The last line is PASS or FAIL.
# Run one stage at a time: two GPU jobs at once distort the speed numbers.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.blood/bin:$PATH"
M1=models/l32-1b-q4_0.gguf
M3=models/l32-3b-q4_0.gguf
run() { printf '\n$ %s\n' "$*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
py() { run bash tests/py.sh "$@"; }

base() {
  # Old binaries go first, so a failed build cannot leave a stale one behind.
  run rm -f blood_cpp gate0_run gate1_run
  run bash tests/verify.sh m5
  run bash tests/check_seal.sh
  run blood build gate1.main --release -o gate1_run
}
pr1() {
  base
  py tests/check_sampler.py "$M1"
  py tests/check_chat.py "$M1"
  py tests/check_parity_v2.py "$M1" --bos 128000
  py tests/check_generate.py "$M1" "$M3"
}
pr2() {
  base
  py tests/kernel_cases_v2.py
  run bash tests/make_models_v2.sh
  # The Q4_0 parity of PR 1 again: PR 2 changed how its kernels split the work.
  py tests/check_parity_v2.py "$M1" --bos 128000
  for m in l32-1b-q4_k_m l32-1b-q8_0 l32-1b-f16 l32-1b-bf16 l32-3b-q4_k_m; do
    py tests/check_parity_v2.py "models/$m.gguf" --bos 128000
  done
  py tests/check_agents_v2.py models/l32-3b-q4_k_m.gguf
}
pr3a() {
  run bash tests/fetch_models_v2.sh
  base
  # Our tokenizer uses only the CPU, so this check runs beside the kernel and chat checks.
  local tok_log=verify-output/pr3a-tokenizer.log tok_pid
  bash tests/py.sh tests/check_tokenizer_v2.py models/qwen3-0.6b-q4_k_m.gguf models/qwen3-4b-q4_k_m.gguf models/l31-8b-q4_k_m.gguf >"$tok_log" 2>&1 &
  tok_pid=$!
  py tests/kernel_cases_v2.py
  py tests/check_chat.py "$M1"
  py tests/check_chat_qwen3.py models/qwen3-0.6b-q4_k_m.gguf
  wait "$tok_pid" || { cat "$tok_log"; echo "FAILED: tests/check_tokenizer_v2.py"; exit 1; }
  run cat "$tok_log"
  py tests/check_parity_v2.py "$M1" --bos 128000
  for m in qwen3-0.6b-q4_k_m qwen3-0.6b-q8_0 qwen3-4b-q4_k_m; do
    py tests/check_parity_v2.py "models/$m.gguf"
  done
  py tests/check_parity_v2.py models/l31-8b-q4_k_m.gguf --bos 128000
  py tests/check_agents_v2.py models/qwen3-4b-q4_k_m.gguf
}
pr4a() {
  run rm -f llama-blood-server
  base
  run blood test server
  run blood build llama_blood_server.main --release -o llama-blood-server
  run bash tests/check_seal.sh llama-blood-server
  # The chat template and the tokenizer changed, so their checks run again.
  py tests/check_chat.py "$M1"
  py tests/check_chat_qwen3.py models/qwen3-0.6b-q4_k_m.gguf
  run uv run --no-project --python 3.13 --with-requirements tests/requirements_server.txt \
    python -u tests/check_server.py "$M1" models/qwen3-0.6b-q4_k_m.gguf models/l32-3b-q4_k_m.gguf
}
pr4b() {
  run rm -f llama-blood-server
  base
  run blood test src -k "import"
  run blood test src -k "copy_from"
  run blood test server
  run blood build llama_blood_server.main --release -o llama-blood-server
  run bash tests/check_seal.sh llama-blood-server
  py tests/check_kvstore.py "$M1" models/l32-3b-q4_k_m.gguf
  # The engine loop changed, so the server checks run again.
  run uv run --no-project --python 3.13 --with-requirements tests/requirements_server.txt \
    python -u tests/check_server.py "$M1" models/qwen3-0.6b-q4_k_m.gguf models/l32-3b-q4_k_m.gguf
}
# The Mac half. The Linux and CUDA half is `modal run bench/modal_cuda.py::cpu` and `::gpu`.
pr5a() {
  run rm -f llama-blood-server
  base
  run blood test server
  run blood build llama_blood_server.main --release -o llama-blood-server
  run bash tests/check_seal.sh llama-blood-server
  py tests/kernel_cases_cuda.py
}
# PR 5B changed only the CUDA side, so its Mac half is the same.
pr5b() { pr5a; }

stage="${1:-}"
case "$stage" in pr1|pr2|pr3a|pr4a|pr4b|pr5a|pr5b) ;; *) echo "usage: bash tests/verify_v2.sh pr1|pr2|pr3a|pr4a|pr4b|pr5a|pr5b"; exit 2 ;; esac
mkdir -p verify-output
log="verify-output/v2-$stage-$(date -u +%Y%m%dT%H%M%SZ).log"
( "$stage" ) 2>&1 | tee "$log"
rc=("${PIPESTATUS[@]}")
if [ "${rc[0]}" -eq 0 ] && [ "${rc[1]}" -eq 0 ]; then echo PASS | tee -a "$log" || exit 1; else printf 'stage exit %s, tee exit %s\nFAIL\n' "${rc[0]}" "${rc[1]}" | tee -a "$log"; exit 1; fi
