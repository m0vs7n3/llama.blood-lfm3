# Architecture

`llama.blood` is a pure-Blood inference engine with a thin C ABI (`bc_*`) and
platform bridges. This fork adds the LiquidAI LFM3 hybrid family (LFM3-1.7B,
LFM3-1.7B-Cyber) and the d1-2B decision model on Vulkan, plus an OpenAI/Anthropic
streaming server.

## Layout

| Path | Role |
|---|---|
| `src/lfm3.blood`, `src/lfm3_*.blood` | LFM3 loader, hybrid short-conv/SWA/full graph, q8 KV cache, exact checkpoint export/import and BLAKE3 prefix cache, Cyber chat/template parser, `lfm3-agents` |
| `src/d1.blood`, `src/d1_parse.blood` | d1-2B packed-set forward pass, question validation, calibrated readouts, number/date/JSON-span parsers |
| `src/graph.blood`, `src/model.blood`, `src/gguf_loader.blood`, `src/tokenizer.blood`, `src/chat.blood` | Upstream Llama/Qwen3 graph, GGUF loader, BPE tokenizer and generic templates |
| `src/enc_*.blood`, `src/kernel_api.blood`, `src/io_util.blood` | Kernel encoders/contracts and shared CLI stdio helpers |
| `src/kernels/vulkan/*.comp` | Vulkan compute kernels; `tools/build_vulkan.sh` compiles them to a gitignored header |
| `src/kernels/{cuda,*.metal}` | Upstream CUDA/Metal kernels for generic Llama/Qwen |
| `src/vulkan_bridge.c`, `src/cpu_bridge.c`, `src/cuda_bridge.c`, `src/metal_bridge.m` | `bc_*` FFI bridges; `src/bc_bridge_common.h` holds shared ABI helpers |
| `server/` | HTTP server (OpenAI + Anthropic routes, generic and LFM3 engines, tests) |
| `bench/`, `tests/`, `docs/` | Benchmark harness/results, oracle/parity/unit checks and evidence |

## Model and backend support

| Model | Vulkan | CPU scalar bridge | Metal / CUDA (upstream) |
|---|---|---|---|
| Llama / Qwen3 | Full | Supported when the package links `cpu_bridge.c` | Supported |
| LFM3-1.7B / LFM3-1.7B-Cyber | Full (FP16 KV and `--kv-q8`) | Not supported: `Lfm3Graph.open` requires `lfm3_attn_q4`, which `cpu_bridge.c` does not implement | No LFM3 kernels |
| d1-2B | Full | Pure readout/parser tests run everywhere; full forward requires Vulkan or a temporary CPU-bridge package swap | No d1 kernels |

LFM3 and d1 therefore run on the Vulkan backend. The upstream CPU/Metal/CUDA
bridges and generic Llama/Qwen paths remain in the tree; do not claim LFM3
support for them.

Weight formats: F16, Q4_0, Q4_1, Q8_0, Q4_K, Q6_K, BF16 (`token_embd` excludes
Q4_1). Tokenizer pre-tokenizers: `llama-bpe`, `lfm2`, `qwen2`. Chat templates:
Llama3/ChatMl/Gemma generically; LFM3 uses the Cyber ChatML/tool template from
`src/chat_lfm3.blood`.

## Data flow

1. `Model.open` / `Lfm3Model.open` / `D1Model.open` memory-map the GGUF read-only
   and validate metadata/tensor layout.
2. `Lfm3Graph` allocates hybrid state (short-conv history, SWA rings, full KV),
   encodes kernels into command buffers and supports exact state checkpoints.
3. `Lfm3Engine` (server) runs one request at a time with a single in-memory
   prefix snapshot; the generic `Engine` batches up to 16 rows and has an optional
   on-disk KV block cache.
4. `Reply`/`Filter` turn tokens into OpenAI/Anthropic SSE or JSON responses.

## Verification and evidence

- `tests/oracle/` holds the saved llama.cpp greedy parity oracles for official
  LFM3 and Cyber; run `tests/check_lfm3_parity.py MODEL ./bcpp --oracle ...`.
- `tests/fixtures/d1/req*.json` are weight-free d1 request fixtures with
  reference answers next to each request.
- `docs/stats/lfm3_results.json` consolidates benchmark, memory and parity
  numbers from `bench/results/*.json`, `README.md`, `docs/LFM3.md` and the local
  handoff logs.
- `tests/check_lfm3_smoke.sh` is the standalone CLI smoke check (selfcheck,
  tokenize, greedy `lfm3 --json`). `docs/archive/PLAN.md` and `docs/archive/GATE0.md` are
  historical upstream build-process notes, not current support claims.

## Files above the scanner line budget

These files exceed the scanner's LOC budget for concrete single-module reasons;
they are kept whole to avoid cross-module namespace/FFI churn:

- `src/d1.blood` — d1 question grammar, prompt/group construction, calibration
  tables, readouts, and CLI; box/boxes readout code stays with the model's
  required calibration tables while the CLI rejects box questions explicitly.
- `src/vulkan_bridge.c` — complete `bc_*` ABI, dynamic Vulkan loader, host-memory
  import/fallback, command-buffer encoding, and kernel contract table in one
  translation unit.
- `src/cpu_bridge.c` — scalar reference implementations of every generic/d1/LFM3
  bridge kernel plus ABI lifecycle, used for CPU parity builds. Its per-kernel
  dispatch/ABI brace patterns are structural; `docs/BULLSHIT_ALLOW.md` records the
  justified exceptions for these files and for shader/kernel boilerplate.
