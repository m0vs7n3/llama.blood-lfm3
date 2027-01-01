#!/usr/bin/env python3
"""Deprecated upstream llama.blood benchmark harness.

The original script compared an Apple Metal `blood_cpp` binary against a local
llama.cpp `b13707` build, old `models/l32-3b-q4_0.gguf` paths, and `tests/py.sh`.
Those artifacts are not part of this repository. LFM3 / Cyber / d1 benchmarks use
`bench/bench_lfm3.py` with the committed prompt fixtures under `tests/prompts/`.
"""
import sys


def main():
    print("bench/run_bench.py is deprecated and does not run models.", file=sys.stderr)
    print("Use one of the current benchmark commands instead:", file=sys.stderr)
    print("  python3 bench/bench_lfm3.py MODEL --file tests/prompts/shared_3072.txt --n 32 --ctx 4096 --rounds 3 --warmup 1", file=sys.stderr)
    print("  python3 tests/check_lfm3_longctx.py MODEL ./bcpp --ctx 32768 --n 8", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
