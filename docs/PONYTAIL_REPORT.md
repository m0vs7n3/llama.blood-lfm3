# Code-size and duplication report — llama.blood-lfm3

## Provenance and method

- Scope: git-tracked hand-written source and documentation in this repository.
  W0 reference commit `b037f29`; prior source-fix ancestor `78be03a` (metrics
  below reflect current working-tree counts after the `polish/A` review fixes).
- LOC definition: physical lines in git-tracked `.blood`, `.c`, `.h`, `.cpp`,
  `.hpp`, `.m`, `.mm`, `.metal`, `.cu`, `.cuh`, `.comp`, `.inc`, `.glsl`, `.py`,
  `.sh` files plus `Makefile` and `CMakeLists.txt`, excluding generated,
  vendored, asset, result and model trees/files (`src/unicode_tables.blood`,
  `src/vulkan/vulkan.h`, `docs/blood-ref/`, `docs/upstream/`, `bench/results/`,
  `tests/expected/`, `tests/prompts/`, `models/`, `build/`, `.blood/`).
- Scanner scope: the mandated truth/hygiene gate `tools/bullshit_scan.py`
  (597 LOC, 1 file) is counted separately. The primary table below is
  product/tooling source at the source-polish commit excluding that audit tool;
  the scanner-inclusive row shows the complete final tree for transparency.
- Duplicate/dead/documentation scan: git-tracked files at the same commits. Its
  code LOC metric excludes `.inc` templates while the canonical count includes
  them (this repository has 1,301 `.inc` LOC); duplicate block counts cover the
  same hand-written blocks.
- W0 baseline and reduction target: 41,452 LOC; a 15 percent reduction target
  is 35,234 LOC.
- Numeric metrics are recorded in `docs/stats/ponytail_metrics.json`.

## Result (W0 -> final)

| Metric | W0 | Final |
|---|---:|---:|
| Hand-written LOC | 41,452 LOC | 32,412 LOC |
| Hand-written LOC incl. scanner (204 files, final tree) | 41,452 LOC | 33,013 LOC (20.36% saved — PASS) |
| Source files | 179 | 203 |
| README lines | 200 lines | 210 lines |
| All Markdown lines | 2,048 lines | 2,536 lines |
| Duplicate function groups / raw repeated-body lines | 64 / 3,377 | 22 / 88 |
| Repeated 5-line windows / upper duplicate lines | 898 / 39,830 | 80 / 1,165 |
| Dead private symbols | 2 | 0 |
| Documentation duplicate lines / paragraphs | 1 / 0 | 2 / 0 |
| Comment/LOC ratio | 3.6 percent | 4.7 percent |

Saved 9,040 LOC (21.81% of baseline), 2,822 LOC below the target. Status:
**PASS**. Including the mandated 601-LOC audit scanner, the final tree is
33,013 LOC (20.36% saved), still 2,221 LOC below target — **PASS**.

Verification evidence retained: 15/15 Blood unit tests (`lfm3`/`d1`), 7/7 LFM3
server tests, and greedy parity 20/20 for official LFM3-1.7B FP16, 20/20 for
Cyber FP16, 20/20 for official with `--kv-q8`, and 17/20 for Cyber with
`--kv-q8` (see `docs/LFM3.md` and `README.md`).

## Largest final files (W0 -> final)

- `src/d1.blood`: 2,400 -> 2,398 LOC — d1-2B packed-set graph, validation,
  calibrated readouts and parsers; one cohesive module tied to oracle fixtures.
- `src/vulkan_bridge.c`: 2,060 -> 2,075 LOC — complete `bc_*` Vulkan ABI,
  loader and kernel contracts in one C translation unit.
- `src/cpu_bridge.c`: 1,933 -> 1,916 LOC — scalar CPU reference kernels for
  parity and fallback builds.
- `src/lfm3.blood`: 1,465 -> 1,428 LOC — LFM3 loader/graph, quantized KV,
  checkpoint export/import and BLAKE3 prefix cache.
- `server/lfm3.blood`: 706 -> 704 LOC — LFM3 server request/streaming path.

These files remain above the 1,500-line review threshold where noted; the
rationale is recorded in `docs/ARCHITECTURE.md` and the scanner allowlist.

## Accepted changes and rejected cuts

- Accepted: shared Vulkan include/helper templates for prefill/decode matmuls,
  embeddings, attention, KV store and RoPE; shared CLI stdio helpers; shared
  `bc_*` bridge helpers; removal of dead private helpers and unused constants;
  added architecture/allowlist docs and oracle/d1 fixtures.
- Rejected: editing any member of `docs/FROZEN.sha256` (frozen tests/gate
  files); deleting tests or gate deliverables; stripping comments to reduce
  lines; excluding new `.inc` template lines from the canonical LOC count;
  merging shaders without byte-identical SPIR-V/parity evidence; deleting
  evidence docs to lower documentation line counts.
- No test or feature loss was accepted for line-count savings.
