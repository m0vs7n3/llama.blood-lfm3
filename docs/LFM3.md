# LFM3 (LiquidAI) in llama.blood

This tree adds native LFM3 support to `bcpp`: the 1.7B text models and the 2B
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

Exact state checkpoints (`Lfm3Graph.export_state` / `import_state`, used by `--cache-dir`
and the server prefix cache) allocate one `Bytes` buffer sized to
`LFM3_CKPT_HEADER + payload_len`; each GPU read lands directly at its final checkpoint
offset, and `import_state` writes borrowed payload slices without per-part copies. The
format, header fields, and validation checks are unchanged. The server keeps one full
exact prefix snapshot in memory (tens of MiB at 4K context, ~400 MiB at 32K FP16).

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
same prompt and protocol. Run from the repository root after building `./bcpp`:

```sh
python3 bench/bench_lfm3.py MODEL --file tests/prompts/shared_3072.txt --n 32 --ctx 4096 --rounds 3 --warmup 1
python3 tests/check_lfm3_longctx.py MODEL ./bcpp --ctx 32768 --n 8
```

The 32,751-token long-context prompt is generated at runtime from
`tests/prompts/shared_3072.txt` by `tests/check_lfm3_longctx.py`; no `long_32k.txt`
file is committed. The `bench/results/*longctx*` JSON files record the original
local prompt name. See [`../bench/README.md`](../bench/README.md) for the harness and
legacy upstream files (`bench/run_bench.py` is a deprecated wrapper).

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

`llama-blood-server MODEL [OPTIONS]` serves LFM3/Cyber and generic Llama/Qwen models on
127.0.0.1. Run `./llama-blood-server --help` for all flags; `--port`, `--ctx`,
`--no-think`, and `--allow-origin` apply to both backends, while `--tail`, `--agents`,
`--chat-template`, `--kv-cache-dir`, and `--kv-cache-size` are generic-model options
(ignored with a warning for LFM3).

Endpoints (`OPTIONS` preflight is registered for each API path):

- `GET /health` and `GET /v1/health` (alias): generic models return
  `{"status","active","queued","steps"}`; LFM3 returns those plus `architecture`,
  `model`, `ctx`, `kv_bytes`, `prefix_cache_hits`, and `prefix_cache_tokens`.
- `GET /v1/models`: single-model OpenAI list object (`owned_by: "local"`, id is the
  GGUF basename without `.gguf`).
- `GET /v1/models/{id}`: the same model object when `id` matches the served model;
  otherwise `404` with OpenAI error code `model_not_found`.
- `POST /v1/chat/completions`: accepted body fields are `messages` (roles `system`,
  `developer`, `user`, `assistant`, `tool`; content string or text parts),
  `tools`, `tool_choice` `"auto"` or `"none"`, `max_tokens` or
  `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`,
  `seed`, `stop`, `stream`, `stream_options.include_usage`, and
  `chat_template_kwargs.enable_thinking`. `n` above 1 is rejected. The server rejects
  `response_format`, `logprobs: true`, `top_logprobs`, nonzero `presence_penalty` or
  `frequency_penalty`, non-empty `logit_bias`, `parallel_tool_calls`, `best_of` above
  1, and required/named `tool_choice` objects with `400` and error code
  `unsupported_parameter`; `logprobs: false`, zero penalties, and empty `logit_bias`
  are accepted as no-ops. `model` is informational and unknown fields are ignored.
  Omitted `max_tokens` means as many tokens as fit in the context.
- `POST /v1/messages` and `POST /v1/messages/count_tokens`: accepted fields are
  `messages` (roles `user`, `assistant`, `system`; content text, `tool_use`,
  `tool_result`, or skipped thinking blocks), `system`, `tools` with `input_schema`,
  `tool_choice` object with `type` `"auto"` or `"none"`, `max_tokens` (required for
  `/v1/messages`, optional for `count_tokens`), `temperature`, `top_p`, `top_k`,
  `min_p`, `repeat_penalty`, `seed`, `stop_sequences`, and `stream`. `thinking` and
  `metadata` are rejected with `400` (`unsupported_parameter`), as are `tool_choice`
  types `any`/`tool`, named tools, and `disable_parallel_tool_use`. Thinking output is
  controlled by the server `--no-think` flag.
- `POST /v1/completions` and `POST /v1/responses`: the subset documented below.
  The endpoint accepts OpenAI/Anthropic-shaped JSON and returns either one JSON object
  or SSE (`text/event-stream`) depending on `stream`.

### Accepted subset details

`POST /v1/completions` (legacy OpenAI text completions): JSON `prompt` (string only;
array prompts are rejected with 400), `max_tokens`, `temperature`, `top_p`, `top_k`,
`min_p`, `repeat_penalty`, `seed`, `stop`, `stream`, `stream_options.include_usage`.
Rejects `echo` true, `logprobs`, `suffix`, `tools`/`functions`, `n > 1`, and
`best_of > 1` with a 400 OpenAI error object. The prompt is tokenized as raw text with
the tokenizer's `add_bos` rule (no chat template; LFM3 thinking prefill is off).
Non-stream response: `{"id":"cmpl-TAG","object":"text_completion","created":...,
"model":...,"choices":[{"text":...,"index":0,"logprobs":null,
"finish_reason":"stop"|"length"}],"usage":{"prompt_tokens", "completion_tokens",
"total_tokens"}}`. Streaming SSE: opening empty `text_completion` chunk, per-piece
`text_completion` chunks, a final empty-text chunk with `finish_reason`, an empty-
`choices` usage chunk when `include_usage` is true, then `data: [DONE]`. A raw prompt
that makes the model emit a parsed tool call is returned as visible JSON text because
tools are refused on this route.

`POST /v1/responses` (OpenAI Responses subset): JSON `input` (string or array of
message objects; roles `system`/`developer`/`user`/`assistant`; content string or
parts with type `input_text`, `output_text`, or `text`), optional `instructions`
(prepended system message), `max_output_tokens` (falls back to `max_tokens`),
`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `stop`, `stream`,
and flat `tools` (`{"type":"function","name":...,"description":...,"parameters":...}`)
with `tool_choice` `"auto"` or `"none"`. Rejects `previous_response_id`,
`conversation`, `background:true`, non-function tools, tool-choice objects, and other
input item/content types with 400. `reasoning` must be an object if present but does
not change thinking; use `--no-think` for that. Tool prompts reuse the chat tool path.
Non-stream response: `{"id":"resp_TAG","object":"response","created_at":...,
"status":"completed","error":null,"incomplete_details":null,"model":...,
"output":[...],"usage":{"input_tokens","output_tokens","total_tokens"}}`; `status`
becomes `"incomplete"` with `incomplete_details:{"reason":"max_output_tokens"}` on a
length stop. `output` contains a reasoning item
`{"id":"rs_TAG","type":"reasoning","status":"completed","summary":[{"type":
"summary_text","text":<thinking>}]}` when thinking is non-empty, a message item
`{"id":"msg_TAG","type":"message","status":"completed","role":"assistant",
"content":[{"type":"output_text","text":<reply>,"annotations":[]}]}` (present even
when empty unless function calls are the only output), and `function_call` items for
parsed tool calls. Streaming SSE uses `event: <type>` + `data:` JSON with `type` and
increasing `sequence_number`: `response.created`, `response.in_progress`, reasoning
events (`response.output_item.added`, `response.reasoning_summary_part.added`,
`response.reasoning_summary_text.delta`, `response.reasoning_summary_text.done`,
`response.reasoning_summary_part.done`, `response.output_item.done`), message events
(`response.output_item.added`, `response.content_part.added`,
`response.output_text.delta`, `response.output_text.done`,
`response.content_part.done`, `response.output_item.done`), function-call events
(`response.output_item.added`, `response.function_call_arguments.delta`,
`response.function_call_arguments.done`, `response.output_item.done`), and ends with
`response.completed` (`response.incomplete` on length); there is no `data: [DONE]`
sentinel. Stream failures emit an `error` event with the OpenAI error object.

Error envelopes: OpenAI-style routes return
`{"error":{"message":...,"type":"invalid_request_error"|"server_error","param":null,"code":...}}`
with machine-readable `code` values `unsupported_parameter`, `model_not_found`, and
`overloaded` where applicable (otherwise `null`). Anthropic routes and any path under
`/v1/messages` (including `/v1/messages/count_tokens` and unknown subpaths) return
`{"type":"error","error":{"type":"invalid_request_error"|"not_found_error"|
"overloaded_error"|"api_error","message":...}}`; Anthropic error bodies have no
`code` field. Requests with a bad `Host`, disallowed `Origin`, or non-JSON `POST`
content type are refused with 403 or 415 before route handling. Health and model
endpoints are read-only `GET`s; all `/health` aliases share the same body.

Server limits: there is no authentication, no TLS, no queue timeout, and no
`Retry-After` header. The server binds `127.0.0.1` only, enforces a 16 MiB request body
cap, and accepts at most 256 live requests (LFM3 serves one generation at a time and
reuses the prefix of the previous request; generic models batch up to `--agents`
requests). Returned `503` bodies use code `overloaded`. `--allow-origin` lets any
allowed web origin call the unauthenticated local API, so use it only with origins
you trust; put a local reverse proxy in front for remote access or authentication.

Request structure is bounded as defense in depth (over-limit fields return `400` in the
route's OpenAI/Anthropic error envelope; valid requests are unchanged): at most 1024
messages per request (`input` items plus `instructions` on `/v1/responses`), 256
content parts per message/array, 128 tools, 128 tool calls per assistant message
(`tool_calls` or `tool_use` blocks), 16 stop strings of at most 1024 bytes each, tool
or function names of at most 64 bytes, tool descriptions of at most 1024 bytes, tool
call arguments JSON of at most 262144 bytes, tool-definition JSON printed into the
prompt of at most 131072 bytes, and `/v1/responses` `instructions` of at most 131072
bytes. Tool JSON serialization stops at its byte limit, and the stop filter holds at
most one stop-string prefix (at most 1024 bytes).

## Verification

```sh
blood check
blood test src -k lfm3 -k d1 --release      # 18/18
blood test server -k "LFM3" --release       # 22/22
bash tests/check_cli_ux.sh                  # CLI help/exit-code checks (offline)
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
