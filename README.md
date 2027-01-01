# llama.blood — LFM3 (Vulkan)

A fork of [`llama.blood`](https://github.com/Heman10x-NGU/llama.blood) that adds the
LiquidAI **LFM3** model family — **LFM3-1.7B**, **LFM3-1.7B-Cyber**, and the **LFM3-2B /
d1-2B decision model** — to the Blood + Vulkan inference engine.

Everything is pure Blood with thin C bridges (no C++ runtime, no Python in the inference
path). The original llama.blood Apple Metal engine, CUDA/CPU bridges, multi-agent
scheduler and tests remain in the tree; all new LFM3 code lives in `src/lfm3*.blood`,
`src/d1*.blood`, `src/kernels/vulkan/lfm3_*` and `server/lfm3.blood`.

## Highlights

- **Zero-copy weights.** The GGUF file is memory-mapped read-only and imported straight
  into Vulkan via `VK_EXT_external_memory_host` (fallback: 4 MiB `pread` chunks into the
  Vulkan buffer). The 1.10 GB Q4_K_M models run at **~1.2 GB peak RSS with ~50 MB
  anonymous memory**.
- **Fast Vulkan kernels.** 128×128 vec4-tiled prefill matmuls, q4_K/q6_K single-row
  decode matmuls, split-K decode attention with K/V sharing (also for sliding-window
  layers), a replayable per-band decode command buffer, and fused tiny-op kernels
  (`rms_norm + add_rms_norm`, `swiglu`, `ffn_gate + ffn_up`).
- **Opt-in Q8_0 KV cache** (`--kv-q8`, Vulkan, head_dim 128): ~1.94× smaller KV, e.g.
  1,561 → 1,373 MiB peak RSS at 32K context.
- **Streaming server.** OpenAI `/v1/chat/completions`, `/v1/completions`,
  `/v1/responses` (+ `/v1/models`, `/v1/models/{id}`) and Anthropic `/v1/messages`
  (+ `/v1/messages/count_tokens`), incremental SSE, thinking exposed as
  `reasoning_content` / `thinking` blocks or Responses reasoning items, shared-prefix
  cache, and `/health` + `/v1/health` with architecture, ctx, KV bytes and prefix-cache counters.
- **Built-in verification.** Greedy parity against saved llama.cpp oracles
  (`tests/oracle/`), template cross-check against BloodLFM, Cyber chat/tool oracle,
  long-context oracle, replay determinism, d1 fixture requests/answers
  (`tests/fixtures/d1/`) and small GLSL tests. Measured numbers and provenance are in
  [`docs/stats/lfm3_results.json`](docs/stats/lfm3_results.json).

## Models

No model weights are included. All commands take a GGUF path.

| Model | File (Q4_K_M, ~1.10 GB) | What it is |
|---|---|---|
| LFM3-1.7B | LiquidAI LFM3-1.7B GGUF | 24-layer hybrid: 13 short-conv + 5 sliding-window + 6 full attention layers, SwiGLU FFN, sandwich RMSNorm, tied embeddings |
| LFM3-1.7B-Cyber | Cyber fine-tune GGUF | Same architecture; Cyber chat/tool template (`<tool_call>`) |
| LFM3-2B (d1-2B) | LiquidAI d1-2B GGUF | LFM3-VL-2B backbone post-trained as a decision model: one packed forward pass, calibrated JSON answers (choice / noul / score / number / text / date) |

LiquidAI models are available from the [LiquidAI Hugging Face organisation](https://huggingface.co/LiquidAI)
and are governed by the LFM Open License v1.0 (`LFM_OPEN_LICENSE.txt`).

## Benchmarks

Apple M5, Vulkan compute (one GPU process at a time), Q4_K_M models.
**Baseline** = the initial port recorded in `bench/results/baseline_*.json`;
**Blood** = the current build recorded in `bench/results/blood_*.json`.

`bench/bench_lfm3.py` with the 3,292-token `shared_3072` prompt (n=32, ctx=4096,
rounds=3, warmup=1), and the long-context config (32,751-token prompt, ctx=32768, n=8):

| Workload | Baseline | Blood | Speedup |
|---|---:|---:|---:|
| LFM3-1.7B prefill | 12,946 ms · 254.3 tok/s | **6,783 ms · 485.3 tok/s** | **1.91×** |
| LFM3-1.7B decode | 1,246 ms · 25.7 tok/s | **321 ms · 99.7 tok/s** | **3.88×** |
| LFM3-1.7B-Cyber prefill | 13,179 ms · 249.8 tok/s | **6,784 ms · 485.3 tok/s** | **1.94×** |
| LFM3-1.7B-Cyber decode | 1,272 ms · 25.2 tok/s | **323 ms · 99.1 tok/s** | **3.94×** |
| Official longctx 32,751 tok (ctx 32768, n=8) | 432.8 s · 75.7 tok/s prefill | **103.8 s · 315 tok/s** | **4.17×** |
| Official longctx peak RSS | 2,125 MiB | **1,560 MiB** | — |

Generated tokens match the baseline token-for-token in every run (the 32,751-token
prompt also matches the llama.cpp oracle tokens); both use the same benchmark protocol.

Other measurements on the current build:

| Measurement | Result |
|---|---:|
| `Hello`, n=8 | prefill 10 ms, decode ~74 ms (108 tok/s), peak RSS 1,224 MiB |
| 4,081-token prompt, n=8 | prefill 8,704 ms · 469 tok/s, decode 74 ms, peak RSS 1,224 MiB |
| 40,977-token prompt (`--ctx 49152`), n=2 | prefill 151.2 s · 271 tok/s, peak RSS 1,750 MiB |

### LFM3-2B / d1-2B decision model

`bcpp d1` runs one packed forward pass and returns calibrated JSON answers (no generated
text). The memory pass — zero-copy weight mapping plus per-pack lazily sized scratch
instead of `--ctx`-sized buffers — cuts peak RSS by ~40% with byte-identical answers:

| d1-2B decision request (93 tokens, `--ctx 4096`) | Baseline | Blood | Change |
|---|---:|---:|---:|
| Peak RSS | 1,907 MiB | **1,139 MiB** | **−40%** |
| Wall time | 0.78 s | **0.70 s** | **1.11×** |
| Answer JSON (choice/noul, score, number+estimate, date+text) | — | **byte-identical** | — |

`bench/results/{baseline,blood}_d1_decision.json`.

Memory on the 1.10 GB files (peak `VmHWM`, `smaps_rollup` Anonymous ~50 MiB; weights are
file-backed and reclaimable):

| Run | Peak RSS |
|---|---:|
| LFM3-2B d1-2B decision request (93 tokens) | **1,139 MiB** |
| LFM3-1.7B official / Cyber, ctx 4096 | **1,224 MiB** / **1,223 MiB** |
| LFM3-1.7B, `--ctx 32768` | 1,561 MiB (FP16 KV) → **1,373 MiB** (`--kv-q8`) |

Decode is dominated by single-row weight streaming (~1.08 GB/token) at the device's measured
saturation (~125–130 GB/s on this machine); the 3,292-token benchmark includes ~0.7 ms of attention.

## Build

Requirements: Linux with the [Blood 0.0.22](https://github.com/anomalyco/blood) compiler
(`blood`), the Vulkan loader (`libvulkan.so.1`) and `glslangValidator` or `glslc`
(optionally `spirv-val`). If your Blood toolchain needs extra shared libraries, add them
to `LD_LIBRARY_PATH`.

```sh
bash tools/build_vulkan.sh                     # compile .comp shaders -> generated vulkan_spirv.h
blood build bcpp.main --release -o bcpp         # CLI
blood build llama_blood_server.main --release -o llama-blood-server
```

The generated `src/kernels/vulkan/vulkan_spirv.h` is not committed; upstream Metal (macOS)
and CUDA/CPU bridges stay in `src/` (the LFM3 Vulkan kernels are Linux/Vulkan).

## Usage

```sh
# Help and model inspection
./bcpp --help
./bcpp info model.gguf

# Greedy generation (raw prompt) / chat with the LFM3 template
./bcpp lfm3 model.gguf --prompt "The capital of France is" -n 32 --json
./bcpp lfm3 model.gguf --chat --prompt "Name three rivers." -n 64
./bcpp lfm3 model.gguf --chat --no-think --tools tools.json --prompt "Weather in Paris?" -n 128
./bcpp lfm3 model.gguf --file prompt.txt -n 32 --ctx 4096 --kv-q8 --json

# d1-2B decision model (one pass over a packed set)
./bcpp d1 d1-2B-Q4_K_M.gguf --request request.json --ctx 4096

# Server (OpenAI + Anthropic compatible, SSE streaming)
./llama-blood-server model.gguf --port 8080 --ctx 4096
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name three rivers."}],"max_tokens":128,"stream":true}'
curl http://127.0.0.1:8080/health
```

`request.json` for `d1` is a JSON object with an optional `state` string and a `questions`
object (e.g. `{"risk":{"type":"choice","instructions":"…","criteria":{"disk":"…"}}}`).

`bcpp lfm3 --json` fields: `prompt_ids`, `tokens`, `prompt_tokens`, `prefill_ms`,
`decode_ms`, `prefill_tok_s`, `decode_tok_s`, `est_decode_gbs`, `model_bytes`,
`peak_rss_kib`, `kv_q8`, `cache`; with `--chat` also `content`, `thinking`,
`tool_calls` (`{"name","arguments"}`, not the OpenAI server shape).

## Testing

```sh
blood check
blood test src -k lfm3 -k d1 --release      # LFM3 + d1 unit tests (18/18)
blood test server -k "LFM3" --release       # LFM3 server tests (22/22)
bash tests/check_cli_ux.sh                  # CLI help/usage exit codes (offline)
python3 tests/check_lfm3_parity.py MODEL ./bcpp [--oracle oracle.json]   # vs llama-server
python3 tests/check_lfm3_chat_oracle.py CYBER_MODEL ./bcpp               # embedded Cyber oracle
python3 tests/check_lfm3_template_crosscheck.py MODEL ./bcpp
python3 tests/check_lfm3_replay.py MODEL ./bcpp
python3 tests/check_lfm3_longctx.py MODEL ./bcpp --ctx 4096 --n 8
```

The parity script checks greedy tokens against a saved llama.cpp oracle, or records one
with a local `llama-server` (`LLAMA_SERVER` / on `PATH`). Saved official/Cyber oracles
live in `tests/oracle/`; `bash tests/check_lfm3_smoke.sh MODEL` is the standalone CLI
smoke check (selfcheck, tokenize, `lfm3 --json`). d1 request fixtures and expected
answers are under `tests/fixtures/d1/`. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
for layout, backend support and large-file justifications.

## Repository layout

```text
src/lfm3.blood, src/lfm3_*.blood     LFM3 graph, cache/checkpoint, chat template, agents
src/d1*.blood                        d1-2B decision model graph, parsing and calibrated readouts
src/enc_*.blood, src/kernel_api.blood matmul/ops encoders and kernel contracts
src/vulkan_bridge.c, src/cpu_bridge.c, src/cuda_bridge.c, src/metal_bridge.m   FFI bridges
src/kernels/vulkan/                  Vulkan compute shaders (LFM3, d1, generic matmuls/ops)
src/kernels/cuda, src/kernels/*.metal  upstream CUDA / Metal kernels
server/                              HTTP server (OpenAI/Anthropic routes, engines, tests)
bench/                               benchmark harness and baseline measurements
tests/                               Python oracle/parity/long-context/replay checks
docs/README.md                       documentation index
docs/LFM3.md                         LFM3 architecture, memory, build, server, benchmarks
docs/D1_SPEC.md                      d1-2B decision-model spec, packing, readout, shapes
docs/ARCHITECTURE.md                 layout, support matrix, evidence and large-file notes
docs/VERIFICATION.md                 verification gates, benchmarks and evidence log
docs/BULLSHIT_ALLOW.md               reviewed scanner allowlist entries
docs/stats/lfm3_results.json         benchmark, memory and parity evidence summary
docs/archive/                        historical reports (PLAN, GATE0, PONYTAIL_REPORT)
tests/oracle/                        saved llama.cpp greedy parity oracles
tests/fixtures/d1/                   d1 request fixtures with expected answers
```

## Documentation

- [`docs/README.md`](docs/README.md) — index: [`LFM3.md`](docs/LFM3.md) · [`D1_SPEC.md`](docs/D1_SPEC.md) · [`ARCHITECTURE.md`](docs/ARCHITECTURE.md)
  · [`VERIFICATION.md`](docs/VERIFICATION.md) · [`BULLSHIT_ALLOW.md`](docs/BULLSHIT_ALLOW.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`THIRD_PARTY.md`](THIRD_PARTY.md)

## Known limits

- Tested on Linux + Vulkan (Apple M5 via Vulkan); other Vulkan GPUs should work but are
  untested. `--kv-q8` requires `head_dim == 128`. The 128×128 prefill matmul kernels use
  32 KiB shared memory (the maximum on this device).
- `--kv-q8` changes attention arithmetic slightly: greedy parity vs llama.cpp is 20/20 on
  official LFM3-1.7B and 17/20 on Cyber (FP16 default is 20/20 on both). See
  [`docs/LFM3.md`](docs/LFM3.md).
- No bundled tokenizer/model weights; prompts are tokenised from GGUF metadata.
- Server has no authentication or TLS, binds `127.0.0.1` only, has no queue timeout or
  `Retry-After`, and `--allow-origin` exposes the unauthenticated local API; bodies are
  capped at 16 MiB and request structure is bounded (see [`docs/LFM3.md`](docs/LFM3.md) Server limits). LFM3 serves one request at a time and its prefix cache keeps one full exact checkpoint (up to ~400 MiB at 32K context).

## Credits and license

MIT — see [`LICENSE`](LICENSE) and [`THIRD_PARTY.md`](THIRD_PARTY.md).

- Base engine: [`llama.blood`](https://github.com/Heman10x-NGU/llama.blood) by Hemant (Blood + Metal, llama.cpp in pure Blood).
- LFM3 template/tokenizer cross-checks reference [`BloodLFM`](https://github.com/shanmukh05/BloodLFM) (MIT).
- The zero-copy host-memory import and Q8_0 KV cache design were inspired by the Dory2 Vulkan work in the same llama.blood family (no code copied).
- LFM3 / d1-2B model definitions follow LiquidAI's published models; weights are not included and remain under the LFM Open License v1.0.
