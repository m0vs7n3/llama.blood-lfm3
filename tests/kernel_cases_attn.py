"""Attention kernels for every shape of the CUDA port: python3 tests/kernel_cases_attn.py

kernel_cases_v2.py checks 2 and 4 query heads per KV head at head size 128. This file adds the rest:
R = 2, 3, 4, and 8 at head sizes 64 and 128, so that R = 8 at 128 (Qwen3 32B) is covered. Same inputs,
reference, and limit (largest absolute error 1e-3) as there. The Metal library has no R = 8, so run it
on CUDA only.

  decode (prefix, tail, and merge) with 1, 8, and 16 rows, and prefixes of 0, 1, 257, and 1025 tokens
  prefill of 1, 8, and 33 rows after 0 and 512 tokens

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import sys

import kernel_cases_v2 as kc

SHAPES = [(r, d) for d in (64, 128) for r in (2, 3, 4, 8)]


def cases():
    """(label, head size, function, arguments)"""
    out = []
    for r, d in SHAPES:
        out += [(f"attn_decode R={r} D={d:3} rows={b:2} prefix={p}", d, kc.attn_decode, (r, b, p))
                for b in (1, 8, 16) for p in (0, 1, 257, 1025)]
        out += [(f"attn_prefill R={r} D={d:3} n={n} pos0={p}", d, kc.attn_prefill, (r, n, p))
                for n in (1, 8, 33) for p in (0, 512)]
    return out


def main():
    bad, top, todo = 0, 0.0, cases()
    for label, d, f, args in todo:
        kc.D = d  # the functions read the head size from their module
        try:
            err = f(*args)
        except Exception as ex:
            print(f"FAIL {label}: {ex}")
            bad += 1
            continue
        bad += not err <= kc.TOL
        top = max(top, err)
        print(f"{'ok  ' if err <= kc.TOL else 'FAIL'} {label} abs_err={err:.2e}")
    ok = bad == 0 and len(todo) == 144
    print(f"kernel_cases_attn: {len(todo) - bad}/{len(todo)} cases, worst {top:.2e}:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
