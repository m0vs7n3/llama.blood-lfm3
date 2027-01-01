#!/usr/bin/env python3
"""LFM3 split-K decode threshold and template-band boundary regression check.

Usage (from the repo root):
    tests/check_lfm3_splitk_boundary.py MODEL BINARY [--ctx 1024]
    tests/check_lfm3_splitk_boundary.py --self-test

MODEL should be the official LFM3-1.7B-Q4_K_M.gguf. The fixed prompt has 380
tokens and the check generates 160 tokens, so decode crosses both the old 384
threshold and the split-K/template band transition at total 512.

Checks:
  1. Source thresholds match: lfm3.blood lf_dec_splits bands, the use_dec gate,
     and both Vulkan decode attention shaders (FP16 and Q8_0) must agree.
  2. Persistent-template replay, `--no-template`, and both `--kv-q8` variants all
     produce the exact committed greedy oracle tokens for the boundary prompt.
"""
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT = os.path.join(ROOT, "tests", "prompts", "splitk_boundary.txt")
ORACLE = os.path.join(ROOT, "tests", "expected", "lfm3_splitk_boundary.json")
SHADERS = [
    os.path.join(ROOT, "src", "kernels", "vulkan", "lfm3_attn_dec.comp"),
    os.path.join(ROOT, "src", "kernels", "vulkan", "lfm3_attn_dec_q8.comp"),
]


def source_thresholds():
    """Return (host bands, [(shader path, bands), ...]) parsed from source."""
    host = open(os.path.join(ROOT, "src", "lfm3.blood"), encoding="utf-8").read()
    m = re.search(r"priv fn lf_dec_splits\(total: u32\) -> u32 \{(.*?)\n\}", host, re.S)
    if not m:
        raise RuntimeError("lf_dec_splits not found in src/lfm3.blood")
    body = m.group(1)
    host_bands = [(int(t), int(s)) for t, s in re.findall(r"total\s*>=\s*(\d+)u32\s*\{\s*(\d+)u32", body)]
    if "else { 1u32 }" not in body:
        raise RuntimeError("lf_dec_splits default band changed")
    host_bands.append((0, 1))
    gate = re.search(r"let use_dec =.*?\n\s*&&[^\n]*", host, re.S)
    if not gate or "splits > 1u32" not in gate.group(0):
        raise RuntimeError("use_dec gate must follow lf_dec_splits (splits > 1u32)")
    shaders = []
    for path in SHADERS:
        text = open(path, encoding="utf-8").read()
        line = next((ln for ln in text.splitlines() if "uint splits = " in ln), "")
        bands = [(int(t), int(s)) for t, s in re.findall(r"total0\s*>=\s*(\d+)u\s*\?\s*(\d+)u", line)]
        if not bands or not re.search(r":\s*1u;\s*$", line):
            raise RuntimeError(f"could not parse split bands in {path}")
        bands.append((0, 1))
        shaders.append((path, bands))
    return host_bands, shaders


def check_sources():
    host, shaders = source_thresholds()
    ok = True
    for path, bands in shaders:
        if bands != host:
            ok = False
            print(f"FAIL source thresholds: {os.path.relpath(path, ROOT)} bands {bands} != host {host}")
        else:
            print(f"ok   source thresholds: {os.path.relpath(path, ROOT)} matches host {host}")
    return ok


def run_bcpp(binp, model, n, ctx, extra):
    cmd = [binp, "lfm3", model, "--file", PROMPT, "-n", str(n),
           "--ctx", str(ctx), "--ignore-eos", "--json"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"bcpp {' '.join(extra)} failed rc={r.returncode}: {r.stderr.strip()[-400:]}")
    lines = [l for l in r.stdout.splitlines() if l.strip().startswith("{")]
    if not lines:
        raise RuntimeError("bcpp --json printed no JSON line")
    return json.loads(lines[-1])


def check_case(name, binp, model, n, ctx, extra, want_prompt_tokens, oracle):
    data = run_bcpp(binp, model, n, ctx, extra)
    got = [int(t) for t in data.get("tokens", [])]
    pt = data.get("prompt_tokens")
    if pt != want_prompt_tokens:
        print(f"FAIL {name}: prompt_tokens={pt} expected {want_prompt_tokens}")
        return False
    if len(got) != len(oracle):
        print(f"FAIL {name}: generated {len(got)} tokens, expected {len(oracle)}")
        return False
    if got != oracle:
        i = next((k for k, (a, b) in enumerate(zip(got, oracle)) if a != b), 0)
        print(f"FAIL {name}: first diff at token {i} (total {want_prompt_tokens + i}): "
              f"got {got[max(0, i - 3):i + 4]} oracle {oracle[max(0, i - 3):i + 4]}")
        return False
    print(f"ok   {name}: {len(got)} tokens exact match oracle")
    return True


def main():
    ap = argparse.ArgumentParser(description="LFM3 split-K decode boundary regression check")
    ap.add_argument("model", nargs="?")
    ap.add_argument("binary", nargs="?")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--self-test", action="store_true", help="check source/token bands only (no weights)")
    args = ap.parse_args()
    if args.self_test:
        ok = check_sources()
        print("SPLITK_BOUNDARY SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    if not args.model or not args.binary:
        sys.exit("usage: check_lfm3_splitk_boundary.py MODEL BINARY [--ctx N] | --self-test")
    if not os.path.isfile(args.model):
        sys.exit(f"FAIL: model not found: {args.model}")
    if not (os.path.isfile(args.binary) and os.access(args.binary, os.X_OK)):
        sys.exit(f"FAIL: binary not found or not executable: {args.binary}")
    ok = check_sources()
    with open(ORACLE, encoding="utf-8") as f:
        exp = json.load(f)
    oracle = [int(t) for t in exp["tokens"]]
    ptok = int(exp["prompt_tokens"])
    n = len(oracle)
    cases = [
        ("fp16 template", []),
        ("fp16 no-template", ["--no-template"]),
        ("q8 template", ["--kv-q8"]),
        ("q8 no-template", ["--kv-q8", "--no-template"]),
    ]
    for name, extra in cases:
        ok = check_case(name, args.binary, args.model, n, args.ctx, extra, ptok, oracle) and ok
    print("SPLITK_BOUNDARY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
