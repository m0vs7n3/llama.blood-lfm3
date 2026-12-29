#!/usr/bin/env python3
"""Benchmark LFM3 / Cyber generation on the Vulkan (or CPU) bridge.

Usage (from the repo root):
    bench/bench_lfm3.py MODEL [--bin ./bcpp] (--file FILE | --prompt TEXT)
                         [--n 32] [--ctx 4096] [--rounds 3] [--warmup 1]
                         [--cache-dir DIR] [--label NAME] [--out FILE]
                         [--chat] [--no-think]

Runs `bcpp lfm3 MODEL ... --json`, parses the JSON line, and reports:
  prefill_tok_s = prompt_tokens * 1000 / prefill_ms
  decode_tok_s  = n * 1000 / decode_ms
plus average per-token times and the generated token ids (for parity checks).
Medians are over the measured rounds (warmup runs are discarded).
The last stdout line is `BENCH_LFM3 {json}`.
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time


def run_once(args):
    cmd = [
        args.bin, "lfm3", args.model,
        "-n", str(args.n),
        "--ctx", str(args.ctx),
        "--json",
    ]
    if args.file is not None:
        cmd += ["--file", args.file]
    else:
        cmd += ["--prompt", args.prompt]
    if args.chat:
        cmd += ["--chat"]
    if args.no_think:
        cmd += ["--no-think"]
    if args.cache_dir:
        cmd += ["--cache-dir", args.cache_dir]
    if args.extra:
        cmd += shlex.split(args.extra)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if r.returncode != 0:
        sys.exit(f"FAIL ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}\n{r.stdout[-2000:]}")
    rows = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    if not rows:
        sys.exit(f"FAIL: no JSON line from bcpp:\n{r.stdout[-2000:]}")
    j = rows[-1]
    pt = j.get("prompt_tokens", 0)
    prefill_ms = j.get("prefill_ms", 0)
    decode_ms = j.get("decode_ms", 0)
    gen_tok = len(j.get("tokens", []))
    timed_steps = max(gen_tok - 1, 0)
    decode_tok_s = j.get("decode_tok_s")
    if not decode_tok_s:
        decode_tok_s = round(timed_steps * 1000.0 / decode_ms, 2) if decode_ms and timed_steps > 0 else None
    rec = {
        "prompt_tokens": pt,
        "gen_tokens": gen_tok,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "wall_ms": round(wall_ms, 3),
        "prefill_tok_s": round(pt * 1000.0 / prefill_ms, 2) if prefill_ms else None,
        "decode_tok_s": decode_tok_s,
        "cache": j.get("cache"),
        "tokens": j.get("tokens", []),
    }
    return rec


def median(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 3) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--bin", default="./bcpp")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--file")
    g.add_argument("--prompt")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--extra", default="")
    args = ap.parse_args()

    for _ in range(args.warmup):
        w = run_once(args)
        print(f"warmup prompt_tokens={w['prompt_tokens']} prefill={w['prefill_ms']}ms decode={w['decode_ms']}ms", flush=True)
    rounds = [run_once(args) for _ in range(args.rounds)]
    for i, r in enumerate(rounds):
        print(f"round {i}: prompt={r['prompt_tokens']} tok  prefill={r['prefill_ms']}ms "
              f"({r['prefill_tok_s']} tok/s)  decode={r['gen_tokens']} tok in {r['decode_ms']}ms "
              f"({r['decode_tok_s']} tok/s)  wall={r['wall_ms']}ms", flush=True)
    tokens = rounds[-1]["tokens"]
    all_same = all(r["tokens"] == tokens for r in rounds)
    summary = {
        "label": args.label,
        "model": os.path.basename(args.model),
        "prompt_file": args.file,
        "prompt_tokens": rounds[0]["prompt_tokens"],
        "n": args.n,
        "ctx": args.ctx,
        "rounds": args.rounds,
        "prefill_ms_median": median([r["prefill_ms"] for r in rounds]),
        "prefill_tok_s_median": median([r["prefill_tok_s"] for r in rounds]),
        "decode_ms_median": median([r["decode_ms"] for r in rounds]),
        "decode_tok_s_median": median([r["decode_tok_s"] for r in rounds]),
        "tokens_stable": all_same,
        "tokens": tokens,
    }
    out = json.dumps(summary)
    print("BENCH_LFM3 " + out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out + "\n")


if __name__ == "__main__":
    main()
