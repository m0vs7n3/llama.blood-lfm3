# Benchmarks

The current harness for LFM3, LFM3-Cyber and d1 benchmarks is
`bench/bench_lfm3.py`. It drives `bcpp lfm3 MODEL ... --json` and reports
prefill/decode medians, token stability and the last JSON summary.

Run from the repository root after building `./bcpp`:

```sh
python3 bench/bench_lfm3.py MODEL --file tests/prompts/shared_3072.txt --n 32 --ctx 4096 --rounds 3 --warmup 1
python3 bench/bench_lfm3.py CYBER_MODEL --file tests/prompts/shared_3072.txt --n 32 --ctx 4096 --rounds 3 --warmup 1
```

The long-context prompt (about 32K tokens) is generated at runtime from
`tests/prompts/shared_3072.txt` by `tests/check_lfm3_longctx.py`; it is not
committed. Run the long-context check with:

```sh
python3 tests/check_lfm3_longctx.py MODEL ./bcpp --ctx 32768 --n 8
```

`bench/results/` holds committed benchmark evidence: `baseline_*.json` and
`blood_*.json` for the LFM3/Cyber/d1 workloads, plus the long-context results.
The shared-3072 and long-context JSON files record the prompt file name used by
the original local run.

## Legacy upstream files

These files are inherited from upstream llama.blood and are not part of the
LFM3 benchmark path:

- `bench/run_bench.py` — deprecated wrapper that prints the current command and exits 2.
- `bench/modal_cuda.py` — upstream Modal/CUDA checks for generic Llama/Qwen models.
- `bench/results/m4_3b_full.json` — old upstream M4 3B result.

See `docs/LFM3.md` for measured numbers and protocol details.
