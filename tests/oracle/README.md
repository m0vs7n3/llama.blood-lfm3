# LFM3 greedy parity oracles

`oracle_official_g10.json` and `oracle_cyber_g10.json` are saved llama.cpp greedy
references for the 20 prompts in `tests/check_lfm3_parity.py` (`n=10`, `ctx=512`,
greedy llama-server completion, recorded 2026-12-26).

Run the parity check against a saved oracle (no `llama-server` needed):

```sh
python3 tests/check_lfm3_parity.py MODEL ./bcpp --oracle tests/oracle/oracle_official_g10.json
python3 tests/check_lfm3_parity.py CYBER_MODEL ./bcpp --oracle tests/oracle/oracle_cyber_g10.json
```

The expected `20/20` counts and the `--kv-q8` results are recorded in
`docs/stats/lfm3_results.json`; the opaque-oracle files contain only prompt text,
token IDs, and decoded content (no model weights or local paths).
