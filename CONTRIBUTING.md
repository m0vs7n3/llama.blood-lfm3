# Contributing to llama.blood-lfm3

Thanks for helping improve the LFM3 / d1-2B Vulkan runtime! By participating,
you agree to follow the security policy in [`SECURITY.md`](SECURITY.md).

## Requirements

- Linux with the pinned [Blood `0.0.22`](https://github.com/anomalyco/blood)
  compiler (`blood`), a Vulkan 1.1 loader (`libvulkan.so.1`), and
  `glslangValidator` or `glslc` (optional `spirv-val`).
- Python 3 (`stdlib` only for the core checks/unit tests). Oracle/parity scripts
  optionally use a local `llama-server` (`LLAMA_SERVER` or on `PATH`).
- No model weights are committed. LFM3/d1 GGUFs are downloaded separately from
  LiquidAI; weight-dependent checks skip or require an explicit model path.

## Build

```sh
blood pkg fetch
bash tools/build_vulkan.sh                     # .comp -> generated src/kernels/vulkan/vulkan_spirv.h
blood build bcpp.main --release -o bcpp
blood build llama_blood_server.main --release -o llama-blood-server
```

`src/kernels/vulkan/vulkan_spirv.h` and `src/kernels/vulkan/*.spv` are generated
and must never be committed. Upstream Metal/CUDA artifacts are generated and
ignored for the same reason.

## Tests

Fast checks (no weights, no GPU — also run in CI on `ubuntu-24.04` x86_64):

```sh
blood check
blood test src -k lfm3 -k d1 --release      # LFM3 + d1 unit tests
blood test server -k "LFM3" --release       # LFM3 server tests
bash tests/check_cli_ux.sh                  # CLI help/exit codes (after building bcpp/server)
python3 -m py_compile $(git ls-files '*.py')
python3 tools/bullshit_scan.py --self-test
python3 tools/bullshit_scan.py . --check    # truth/hygiene/claim gate
```

Real-weight verification (one GPU process at a time; see README Testing and
`docs/LFM3.md` for model paths and expected oracles):

```sh
python3 tests/check_lfm3_parity.py MODEL ./bcpp [--oracle oracle.json]
python3 tests/check_lfm3_chat_oracle.py CYBER_MODEL ./bcpp
python3 tests/check_lfm3_template_crosscheck.py MODEL ./bcpp
python3 tests/check_lfm3_replay.py MODEL ./bcpp
python3 tests/check_lfm3_longctx.py MODEL ./bcpp --ctx 4096 --n 8
```

Do not change parity outputs, tolerances, prompts, or benchmark results to make
a check pass. New/changed claims in docs must match committed evidence in
`bench/results/` or documented verification logs.

## Style and conventions

- Inference code is pure Blood with thin C bridges (`src/vulkan_bridge.c` and
  the upstream CPU/CUDA/Metal bridges). Keep new code in the same style and
  namespace; no new dependencies without updating `package.lock`.
- Vulkan shaders live in `src/kernels/vulkan/*.comp` and are compiled by
  `tools/build_vulkan.sh`; keep generated headers out of commits.
- Do not edit files listed in `docs/FROZEN.sha256`.
- Keep docs honest: state known limits, untested backends and exact commands;
  prefer linking existing docs over duplicating tables.
- Keep `README.md` concise, with working relative links and real numbers.

## Pull requests

1. Branch from `main` and keep changes focused.
2. Run the fast checks above; run relevant real-weight checks if you touched
   inference, kernels, tokenizer or server behavior.
3. Make sure `git status --porcelain` is clean after builds (generated files
   ignored) and the scanner reports zero non-allowlisted findings.
4. Describe tests/evidence and any limitations in the PR body. Report security
   issues privately via `SECURITY.md`, not in a public PR/issue.
