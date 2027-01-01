# Verification — llama.blood LFM3 (Vulkan)

Independent W3 verification of `polish/A` commit `0de17a5` on Linux/aarch64 with Blood `0.0.22`
and the Vulkan compute bridge, 2026-12-28 UTC (current branch HEAD `2c516fa` adds the
prefix-cache payload-size fix `78be03a`; server e2e was re-run on that HEAD as noted below).
Full Vulkan support is provided for LFM3-1.7B, LFM3-1.7B-Cyber and the d1-2B decision model;
the Metal/CUDA/CPU bridges and upstream llama paths remain in the tree. Model weights are not
bundled (LFM Open License v1.0).

## Inputs / provenance

- Official LFM3-1.7B Q4_K_M: 1,099,627,808 B, SHA-256 `3793e1e6…c93c4`.
- LFM3-1.7B-Cyber Q4_K_M: 1,099,632,896 B, SHA-256 `78aa685d…ddf54`.
- d1-2B Q4_K_M: 1,099,636,928 B, SHA-256 `cffbc507…7220a`.
- Oracle JSONs committed at `tests/oracle/oracle_official_g10.json` (`d381b389…776`) and
  `tests/oracle/oracle_cyber_g10.json` (`ae643b3c…b01`): 20 prompts x n=10, greedy llama.cpp
  reference; copied from local-only `HANDOFF/` originals before commit.
- d1 request fixtures committed at `tests/fixtures/d1/req1_choice_noul.json`,
  `req2_score.json`, `req3_number.json`, `req4_date_text.json` (README in that directory).

## Build, static checks, scanner

Clean clone at `0de17a5`; no local artifacts; `git status --short` clean after all runs.
- `bash tools/build_vulkan.sh` (65 kernels) and `blood check`: PASS.
- `blood build bcpp.main --release -o bcpp` and `llama_blood_server.main -o llama-blood-server`: PASS.
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`.
- `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=18` (allowlist entries have
  reason/owner/expiry; reviewed: Modal container tool paths, CUDA comment table, justified LOC ceilings
  and structural GLSL/Metal/CPU-dispatch/C-cleanup repetition).
- `blood test src -k lfm3 -k d1 --release`: 16/16 PASS.
- `blood test server -k "LFM3" --release`: 9/9 PASS.

## Correctness gates

| Gate | Result | Evidence (W3 measurement) |
|---|---|---|
| Greedy parity official (20 prompts, n=10) | **PASS** 20/20 exact | `check_lfm3_parity.py --oracle tests/oracle/oracle_official_g10.json` |
| Greedy parity Cyber (20 prompts, n=10) | **PASS** 20/20 exact (1 trailing-EOS normalized) | same with `oracle_cyber_g10.json` |
| Cyber chat/tool oracle | **PASS** `CHAT_ORACLE PASS` (plain + tools; thinking/tool calls match) | `check_lfm3_chat_oracle.py` |
| Template crosscheck official + Cyber | **PASS** 4/4 prompt-id cases each | `check_lfm3_template_crosscheck.py` |
| Replay determinism official + Cyber | **PASS** greedy and sampled identical | `check_lfm3_replay.py` |
| Long context ctx=4096 n=8 | **PASS** 4,081 tokens, boundary over-ctx clean error | prefill 14,696 ms, decode 119 ms, tokens [34,331,2251,20,6628,34,331,2251], peak RSS 1,222.5 MiB |
| Long context ctx=32768 n=8 (>32K guard) | **PASS** 32,753 tokens, boundary clean error | wall 212.11 s, prefill 210,369 ms (155.69 tok/s), decode 466 ms (17.17 tok/s), peak RSS 1,560.3 MiB |
| `BCPP_NO_HOST_IMPORT=1` equality | **PASS** official/Cyber `prompt_ids`+`tokens` identical; all 4 d1 stdout byte-identical | measured 2026-12-28 UTC |
| d1 4 fixtures vs pre-change `b037f29` | **PASS** stdout byte-identical on all 4 | req1 1,137.8 MiB / 0.743 s; req2 1,129.7 MiB / 0.753 s; req3 1,138.9 MiB / 0.764 s; req4 1,139.3 MiB / 0.794 s; anon 46.0–50.5 MiB; limits RSS<=1,350,000 kB, wall<=0.9 s |
| Memory official / Cyber Hello n=8 ctx4096 | **PASS** peak RSS 1,224.4 / 1,223.3 MiB, anon 50.2 / 49.1 MiB | limits 1.45 GB / 300 MB |

## Split-K decode threshold fix (2027-01-01)

Audit finding: `lfm3_attn_dec.comp` and `lfm3_attn_dec_q8.comp` selected 4 splits at `total0 >= 384`
while host `lf_dec_splits` had been aligned to `total >= 512` in `f073e18`, and the recorded
template grid was sized from `template_splits`. Verification on this base showed the host
`use_dec` gate (`total >= 512`) kept positions 384..511 on the generic attention path, so a
380-token prompt generating 160 tokens matched the llama-server oracle exactly even before the
fix; the 384 shader band was a latent mismatch, not a live token error through the CLI path.
The non-template Vulkan fallback did fail once exercised (`--no-template`): decode attention
did not bind positions (binding 5) and ran the merge dispatch on the compute pipeline.

Fix:
- Both Vulkan decode attention shaders now use the host bands 512/1536/4096 (4/8/16 splits);
  `use_dec` is gated by `splits > 1u32` instead of a separate literal 512.
- Template and non-template paths share `enc_attn_bufs` (always binds positions) and always
  dispatch the phase-1 merge pipeline; merge pipelines are created even when templates are
  unavailable, and the CPU bridge contract accepts the positions buffer argument.
- Added diagnostic `--no-template` and regression test `tests/check_lfm3_splitk_boundary.py`
  (fixed 380-token prompt from `tests/prompts/splitk_boundary.txt`, 160 greedy tokens, committed
  llama-server oracle in `tests/expected/lfm3_splitk_boundary.json`). It checks source band
  equality and runs FP16/Q8_0 x template/no-template, all exact.

Evidence (2027-01-01 UTC, official LFM3-1.7B-Q4_K_M, Vulkan/aarch64, single GPU process under
the shared GPU lock):
- `tests/check_lfm3_splitk_boundary.py --self-test`: `SPLITK_BOUNDARY SELFTEST PASS`.
- `tests/check_lfm3_splitk_boundary.py MODEL ./bcpp`: 4/4 cases `SPLITK_BOUNDARY PASS`.
- `blood check`: ok; `blood test src -k lfm3 -k d1 --release`: 18/18; `blood test server -k "LFM3" --release`: 14/14.
- `check_lfm3_parity.py --oracle oracle_official_g10.json`: 20/20 exact; `check_lfm3_replay.py`: PASS.
- `bullshit_scan.py . --check`: `findings=0 suppressed=18`.

## Benchmarks — `shared_3072` (3,292 tokens, n=32, ctx=4096, rounds=3, warmup=1)

Median of 3 measured rounds after warmup; tokens stable and equal to the committed baseline JSON
(`bench/results/{baseline,blood}_{official,cyber}_shared_3072.json`):

| Model | Decode tok/s (gate >=97) | Prefill tok/s (gate >=480) | Tokens |
|---|---:|---:|---|
| LFM3-1.7B official | **102.89** (311 ms median) | **488.50** (6,739 ms median) | exact match, stable |
| LFM3-1.7B-Cyber | **102.56** (312 ms median) | **486.12** (6,772 ms median) | exact match, stable |

(The benchmark was started after GPU cooldown; an external unrelated CPU-only process was present
during W3, so values are conservative.)

## Server e2e (ports 18093/18094)

PASS on official and Cyber at `2c516fa`: `/health` reports `status=ok`, `architecture=lfm3`,
model, ctx=4096, `kv_bytes=55,574,528`, counters; `/v1/models`; OpenAI and Anthropic
stream/non-stream return content `"4"` and non-empty thinking (`reasoning_content` / thinking
blocks, 211 / 231 chars); stream == non-stream == CLI; repeated >=256-token prompt increments
`prefix_cache_hits=1`, `prefix_cache_tokens=624` and returns the same answer on both models.

W3 at frozen `0de17a5` found and reported the prefix-cache defect: the second identical
625-token request returned `{"error":{"message":"checkpoint length does not match its header",
"type":"server_error"}}` and `prefix_cache_hits` stayed 0 (reproduced on baseline `b037f29`).
Cause: `checkpoint_header`/`import_state` computed full-KV payload as `n_full * 2 * pos_bytes`
(per-head) while `export_state` wrote each of `kv_heads` heads. Fixed by `78be03a
fix(lfm3): include kv_heads in checkpoint full-KV payload size`; targeted W3 re-check on
`2c516fa` (clean clone, external e2e harness, official+Cyber) passed as above; scanner remained
`findings=0 suppressed=13`. Subsequent `polish/A` commit `f073e18` added review fixes (including
regression tests for `78be03a`, prefix-cache hit guard, and split `</tool_call>` streaming), raising
unit tests to `16/16` (`src`) and `9/9` (`server`); removing the scanner's 5-group truncation
loophole surfaced 3 previously-hidden structural entries, now allowlisted (`findings=0 suppressed=18`).

## Hygiene

- Clean clone contains no weights, generated SPIR-V, binaries or local `HANDOFF/` files; tracked
  d1 fixtures/oracles are intentional and hashes match the local references.
- Scanner findings 0, suppressed allowlist items reviewed (18).

## Server API extensions (2027-01-01)

CPU-only verification of `/v1/completions` and `/v1/responses` on branch
`improve/server-api` at commit `e1fc57c` (no GPU/model runs were performed; memory was
too tight for model e2e):
- `blood check`: PASS.
- `blood test src -k lfm3 -k d1 --release`: 16/16 PASS.
- `blood test server -k "LFM3" --release`: 14/14 PASS (9 existing plus 5 new tests
  covering request validation, non-stream/stream shapes, max-token fields, SSE event
  order, and function-call output items).
- `blood build bcpp.main --release` and `blood build llama_blood_server.main
  --release`: PASS.
- `bash tools/build_vulkan.sh`: 65 kernels PASS.
- `python3 -m py_compile` on 34 tracked Python files: PASS.
- `python3 tools/bullshit_scan.py --self-test` (22 fixture findings) and `--check`:
  `findings=0 suppressed=18` (unchanged allowlist).
The new routes reuse the existing request/generation/SSE path in both the LFM3 and
generic engines; `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`,
`/v1/models`, and `/health` keep their prior behavior. Model-backed e2e for the new
endpoints remains unmeasured in this run (see the 2026-12-28 server e2e above for the
existing routes).

## Integration merge (2027-01-01)

Merged branches `improve/server-api`, `improve/lfm3-splitk-fix` and
`improve/security-hardening` into `improve/integration` (source merge commit `070d32b`).
Re-verified on Linux/aarch64 with the merged tree:
- `bash tools/build_vulkan.sh`: 65 kernels PASS (generated header not tracked).
- `blood check`: ok; `blood build bcpp.main --release -o bcpp` and
  `blood build llama_blood_server.main --release -o llama-blood-server`: PASS.
- `blood test src -k lfm3 -k d1 --release`: 18/18 PASS (includes cache path/symlink
  hardening tests from `improve/security-hardening`).
- `blood test server -k "LFM3" --release`: 14/14 PASS (includes `/v1/completions` and
  `/v1/responses` coverage from `improve/server-api`).
- `python3 -m py_compile` on 36 tracked Python files: PASS.
- `python3 tests/check_lfm3_splitk_boundary.py --self-test`:
  `SPLITK_BOUNDARY SELFTEST PASS`; `python3 tests/check_lfm3_parity.py --self-test`:
  `PARITY SELFTEST PASS (11/11)`.
- `python3 tests/check_v2_scripts.py`: `ok: v2 script safety tests`.
- `python3 tests/check_lfm3_parity.py CYBER_MODEL ./bcpp --oracle
  tests/oracle/oracle_cyber_g10.json`: `PARITY 20/20 exact` (GPU run under the shared
  GPU lock; official model was not present locally, so the split-K boundary model run
  remains unmeasured here and its committed branch evidence is recorded above).
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`;
  `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=18`.

## UX/DX pass (2027-01-01)

CPU-only verification of the CLI/help, server API consistency, docs/benchmark and
scanner changes on branch `improve/ux`:
- `blood check`: ok.
- `blood test src -k lfm3 -k d1 --release`: 18/18 PASS.
- `blood test server -k "LFM3" --release`: 18/18 PASS (the prior 14 tests plus 4 new
  tests covering chat/messages unsupported-parameter 400s and error codes,
  `/v1/models/{id}` lookup/404, and path-based error envelopes).
- `blood build bcpp.main --release -o bcpp` and
  `blood build llama_blood_server.main --release -o llama-blood-server`: PASS.
- `bash tools/build_vulkan.sh`: 65 kernels PASS.
- `bash tests/check_cli_ux.sh`: `CLI UX PASS` (stdout `--help`/`help`/no-arg/version
  exit 0, argv0-aware name, stderr usage errors exit 2, LFM3/d1/generate/agents/server
  missing/invalid argument checks without GPU initialization).
- `python3 -m py_compile` on 36 tracked Python files: PASS.
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`;
  `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=18`.
- `python3 tests/check_v2_scripts.py`: `ok: v2 script safety tests`.

No model weights or GPU were used in this pass, so live model generation and
model-backed server e2e for the new `/v1/health`, `/v1/models/{id}` and stricter
parameter validation were not re-run here; those routes reuse the existing request
and engine paths verified above and in the earlier server e2e section.

## Request limits hardening (2027-01-01)

CPU-only verification of defense-in-depth request validation on branch
`improve/request-limits` (base `f445db8`; no GPU/model runs were performed):
- `blood check`: ok.
- `blood test src -k lfm3 -k d1 --release`: 18/18 PASS.
- `blood test server -k "LFM3" --release`: 22/22 PASS (the prior 18 tests plus 4
  new boundary tests covering message/content-part/tool/tool-call counts,
  stop-string length, tool name/description/argument/JSON sizes, `/v1/responses`
  instructions, and intact accepted fields).
- `blood build bcpp.main --release -o bcpp` and
  `blood build llama_blood_server.main --release -o llama-blood-server`: PASS.
- `bash tools/build_vulkan.sh`: 65 kernels PASS.
- `python3 -m py_compile` on 36 tracked Python files: PASS.
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`;
  `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=18`.
- Hand-written source LOC: 34,290 (207 files; +279 from 34,011 at base) plus the
  597-LOC scanner = 34,887 including scanner; still below the 35,234 target.
  README remains 220 lines.

No model weights or GPU were used, so model-backed server e2e for the new
structural 400 responses was not re-run here; unit tests call the parsers
directly and reuse the existing route error-envelope code.

## Checkpoint host-copy optimization (2027-01-01)

CPU-only verification on `improve/prefix-cache-perf` (base `db28ec2`):
- `blood check`: ok.
- `blood test src -k lfm3 -k d1 --release`: 18/18 PASS.
- `blood test server -k "LFM3" --release`: 22/22 PASS.
- `blood build bcpp.main --release -o bcpp` and
  `blood build llama_blood_server.main --release -o llama-blood-server`: PASS.
- `bash tools/build_vulkan.sh`: 65 kernels PASS.
- `python3 -m py_compile` on tracked Python files: PASS.
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`;
  `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=18`.

Model check on LFM3-1.7B-Cyber (Vulkan, shared GPU lock; base vs optimized binary):
- `bcpp lfm3 MODEL --file tests/prompts/shared_3072.txt -n 1 --ctx 4096 --cache-dir DIR`
  wrote byte-identical 46,862,560-byte cache files (`cmp`), with identical `prompt_ids`
  and tokens `[14527]`.
- `bcpp lfm3 MODEL --chat --no-think --prompt "Hello" -n 2 --ctx 512 --cache-dir DIR`
  wrote byte-identical 6,557,920-byte cache files (`cmp`), with identical `tokens`
  `[207, 35808]` and `content`.
- Prefill wall time stayed GPU-bound (6.70-6.76 s at 3,292 tokens; run noise), so no
  TTFT speedup is claimed. Peak RSS in the saved 3,292-token pair was 1,273,504 KiB
  (optimized) vs 1,322,368 KiB (base); single sample only. A 32K export benchmark was
  not run (host memory was tight); the checkpoint format and validation are unchanged.
