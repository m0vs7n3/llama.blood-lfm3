# LFM3 (LiquidAI) in llama.blood

This tree adds native LFM3 support to `blood.cpp`: the 1.7B text models and the 2B
decision model. LFM3 and d1 inference run on the Vulkan (Linux) backend; the upstream
CPU/Metal/CUDA bridges remain for generic Llama/Qwen, and the CPU bridge lacks the
`lfm3_attn_q4` kernel LFM3 requires (d1 has a temporary CPU-bridge package-swap path).
See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full support matrix.

## Models

| Model | File | Command |
|---|---|---|
| LFM3-1.7B (official) | `LFM3-1.7B-Q4_K_M.gguf` (1.10 GB) | `bcpp lfm3 MODEL --prompt TEXT -n N [--ctx N] [--json]` |
| LFM3-1.7B-Cyber | `cyber-lfm3-1.7b-Q4_K_M.gguf` (1.10 GB) | same as above (`--chat`, `--tools FILE` for tool calls) |
| LFM3-2B (d1-2B decision) | `d1-2B-Q4_K_M.gguf` (1.10 GB) | `bcpp d1 MODEL --request FILE --ctx N` |

Architecture: 24 layers = 13 short-conv + 5 sliding-window attention (window 256) +
6 full-attention (GQA 16/4 heads, head_dim 128, partial RoPE), SwiGLU FFN
(`2048 -> 7680 -> 2048`), sandwich RMSNorm, sigmoid attention gate, tied embeddings.
`d1-2B` is the LFM3-VL-2B backbone post-trained as a decision model (one packed forward
pass, next-token distributions at chosen prompt positions; `bcpp d1` returns calibrated
JSON choices/scores/numbers/text/dates).

## Building

Prerequisites: the Blood 0.0.22 compiler (`blood`), a Vulkan 1.1 loader
(`libvulkan.so.1`), and `glslangValidator` or `glslc` (optionally `spirv-val`) on `PATH`.
Add your Blood toolchain libraries to `LD_LIBRARY_PATH` if it needs them.

```sh
bash tools/build_vulkan.sh          # compiles src/kernels/vulkan/*.comp -> vulkan_spirv.h
blood build bcpp.main --release -o bcpp
blood build llama_blood_server.main --release -o llama-blood-server
```

`vulkan_spirv.h` is generated and never committed. Device requirements: Vulkan 1.1
compute with subgroup size 32 arithmetic (`head_dim` 128; shared memory <= 32 KiB for the
prefill matmul kernels, automatically not dispatched above that). `d1_logits.comp` loops
over `n_in` in 2048-element chunks so embedding widths >= 2048 are fully reduced.

## Memory design (near-zero overhead)

Weights are memory-mapped read-only from the GGUF and imported straight into Vulkan via
`VK_EXT_external_memory_host` (`bc_map_file`): no copy, pages stay file-backed and
reclaimable by the OS. Set `BCPP_NO_HOST_IMPORT=1` to force the fallback, which streams
the file with 4 MiB `pread` chunks directly into the Vulkan buffer (single copy, no
mmap + memcpy double residency). Both paths produce identical outputs.

`d1` allocates its per-pack scratch lazily in `D1Graph.forward` for the actual token
count of the pack (the CLI's `--ctx` is only a capacity bound), so a small decision
request holds a few MB of scratch instead of ~840 MB.

Measured on Apple M5 Vulkan (Q4_K_M 1.10 GB models, peak VmHWM / peak `smaps_rollup`
Anonymous):

| Run | Peak RSS | Peak anonymous |
|---|---:|---:|
| `d1-2B` decision request (93 tok, `--ctx 4096`) | **1139 MiB** | **49 MiB** |
| `LFM3-1.7B` `Hello` n=8, ctx 4096 | **1224 MiB** | **50 MiB** |
| `LFM3-1.7B-Cyber` `Hello` n=8, ctx 4096 | **1223 MiB** | **49 MiB** |
| `LFM3-1.7B` longctx 4,081 tokens, ctx 4096 | **1224 MiB** | — |

Before zero-copy import + lazy d1 scratch these were ~1907-2125 MiB (the file was copied
in full and d1 scratch was ctx-sized). `--json` reports `model_bytes` and `peak_rss_kib`.

## Opt-in Q8_0 KV cache (`--kv-q8`)

`bcpp lfm3 MODEL ... --kv-q8` switches the KV cache (Vulkan, `head_dim == 128` only; default
is FP16 and unchanged). Each head/slot stores one f32 scale plus 128 int8 = 33 u32 words
= 132 B per K or V versus 256 B FP16, so the KV cache is **~1.94x smaller** (264 B vs
512 B per head/token for K+V): at `--ctx 32768` peak RSS drops from 1561 MiB to 1373 MiB.
The flag selects the q8 store kernel and q8 variants of the generic, 4-row prefill and
split-K decode attention kernels; state checkpoints (`--cache-dir`) are q8-aware, and a
checkpoint from the other mode is rejected and recomputed.

Token behaviour vs FP16 (greedy, same oracle prompts as the parity suite):

| Model | FP16 (default) | `--kv-q8` |
|---|---:|---:|
| LFM3-1.7B official | 20/20 exact | **20/20 exact** |
| LFM3-1.7B-Cyber | 20/20 exact | **17/20 exact** (3 prompts flip near-ties) |

Six short greedy prompts and the 3,292-token `shared_3072` prompt (32 tokens) also match
FP16 exactly with `--kv-q8`. `--json` reports `"kv_q8": true|false`.

`--no-template` disables the recorded Vulkan decode-step template replay (diagnostics and
regression tests); normal runs keep it enabled and replay once per split-K band
(512/1536/4096 tokens, shared by the host and the decode attention shaders).

## Benchmarks: baseline vs Blood

Apple M5, Vulkan, one GPU process at a time (e.g. under `flock`). Baseline = initial port
(`bench/results/baseline_*.json`), Blood = current build (`bench/results/blood_*.json`),
same prompt and protocol. `bench/bench_lfm3.py --file prompts/shared_3072.txt --n 32
--ctx 4096 --rounds 3 --warmup 1`; longctx = `--file prompts/long_32k.txt --ctx 32768
--n 8`.

| Workload | Baseline | Blood | Speedup |
|---|---:|---:|---:|
| LFM3-1.7B prefill (3,292 tok) | 12,946 ms · 254.3 tok/s | **6,783 ms · 485.3 tok/s** | **1.91×** |
| LFM3-1.7B decode (n=32) | 1,246 ms · 25.7 tok/s | **321 ms · 99.7 tok/s** | **3.88×** |
| LFM3-1.7B-Cyber prefill (3,292 tok) | 13,179 ms · 249.8 tok/s | **6,784 ms · 485.3 tok/s** | **1.94×** |
| LFM3-1.7B-Cyber decode (n=32) | 1,272 ms · 25.2 tok/s | **323 ms · 99.1 tok/s** | **3.94×** |
| Official longctx prefill (32,751 tok, ctx 32768) | 432,833 ms · 75.7 tok/s | **103,756 ms · 315 tok/s** | **4.17×** |
| Official longctx prefill+8 decode (wall) | 434.07 s | **103.85 s** | **4.18×** |
| Official longctx peak RSS | 2,125.2 MiB | **1,559.8 MiB** | — |

Tokens match the baseline exactly on every run (including the 32,751-token prompt, whose
tokens also match the llama.cpp oracle). Additional current-build measurements:

- `Hello`, n=64: decode ~99-104 tok/s; peak RSS 1,224 MiB.
- 40,977 tokens at `--ctx 49152`: prefill 151.2 s (271 tok/s), 1,750 MiB peak RSS
  (weights file-backed + 609 MB FP16 KV; ~48 MiB anonymous).
- `--ctx 32768`: 1,561 MiB peak RSS FP16, 1,373 MiB with `--kv-q8`.
- LFM3-2B / d1-2B decision request (93 tokens, `--ctx 4096`): peak RSS 1,907 MiB →
  **1,139 MiB**, wall 0.78 s → **0.70 s**, answers byte-identical on choice/noul, score,
  number+estimate and date+text fixtures.
- `bench/bench_lfm3.py` records JSON summaries in `bench/results/`.

## Server

`llama-blood-server MODEL --port 18093 [--ctx 4096] [--no-think]` serves LFM3 and Cyber:
OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`, incremental SSE streaming,
`reasoning_content` / Anthropic `thinking` blocks, prefix-cache reuse across requests
(token-identical to a fresh prefill), `/v1/models`, `/health` with
`architecture, model, ctx, kv_bytes, active, queued, steps, prefix_cache_hits,
prefix_cache_tokens`.

## Verification

```sh
blood check
blood test src -k lfm3 -k d1 --release      # 16/16
blood test server -k "LFM3" --release       # 9/9
python3 tests/check_lfm3_parity.py MODEL BIN --oracle tests/oracle/oracle_official_g10.json
python3 tests/check_lfm3_chat_oracle.py CYBER_MODEL BIN
python3 tests/check_lfm3_template_crosscheck.py MODEL BIN
python3 tests/check_lfm3_replay.py MODEL BIN
python3 tests/check_lfm3_splitk_boundary.py MODEL BIN   # 380->540 token boundary: template/no-template, FP16/Q8
python3 tests/check_lfm3_longctx.py MODEL BIN --ctx 4096 --n 8 --port 18095
bash tests/check_lfm3_smoke.sh MODEL
```

Saved official and Cyber greedy parity oracles are in `tests/oracle/`; d1 request
fixtures and expected answers are in `tests/fixtures/d1/`. Measured benchmark, memory
and parity values are consolidated in [`stats/lfm3_results.json`](stats/lfm3_results.json).

See [`README.md`](../README.md), [`ARCHITECTURE.md`](ARCHITECTURE.md) and
[`THIRD_PARTY.md`](../THIRD_PARTY.md) for credits and third-party licenses.
