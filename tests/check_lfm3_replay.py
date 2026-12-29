#!/usr/bin/env python3
"""Flight-recorder-style replay check: the same prompt + seed must reproduce
identical tokens, in both greedy and sampled modes.

Usage: python3 tests/check_lfm3_replay.py MODEL BIN
Prints REPLAY PASS on success.
"""
import json
import subprocess
import sys


def run(bin_path, model, extra):
    args = [bin_path, "lfm3", model, "--prompt", "Name three rivers.", "-n", "24",
            "--json"] + extra
    out = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        print("STDOUT:", out.stdout[-2000:])
        print("STDERR:", out.stderr[-2000:])
        raise SystemExit(f"bcpp failed rc={out.returncode}")
    lines = [l for l in out.stdout.strip().splitlines() if l.strip()]
    return json.loads(lines[-1])


def main():
    model, bin_path = sys.argv[1], sys.argv[2]
    cases = [
        ("greedy", []),
        ("sampled", ["--chat", "--temp", "0.7", "--top-p", "0.95", "--seed", "42"]),
    ]
    for label, extra in cases:
        a = run(bin_path, model, extra)
        b = run(bin_path, model, extra)
        ok = a["tokens"] == b["tokens"] and len(a["tokens"]) > 0
        print(f"{label}: n={len(a['tokens'])} first={a['tokens'][:8]} replay_identical={ok}")
        if not ok:
            print("FAIL", a["tokens"], b["tokens"])
            raise SystemExit(1)
    print("REPLAY PASS")


if __name__ == "__main__":
    main()
