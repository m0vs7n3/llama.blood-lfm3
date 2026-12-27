"""The Q4_0 prefill cases of kernel_cases_v2.py through one pipeline: python3 tests/kernel_cases_cuda.py

Runs `gate1_run kernel mm-pre-q4_0`, which opens only `mul_mm_pre_q4_0`, so it works on CUDA before the
other kernels are ported. It also runs on a Mac, where it checks the Metal kernel. Same inputs, reference,
and 1e-3 limit as kernel_cases_v2.py: rows 1, 65, 512 x output counts 96, 130, 1024, over all 7 widths.
Any failure exits nonzero. The last line is PASS or FAIL.
"""
import sys

from kernel_cases_v2 import HIGH, TOL, TYPES, WIDTHS, run_case, self_test

Q4_0 = 2


def main():
    self_test()
    # kernel_cases_v2.py takes the widths in turn over all types, so each type starts at its own offset.
    k = 9 * list(TYPES).index(Q4_0)
    bad, worst, total = 0, 0.0, 0
    for n in (1, 65, 512):
        for n_out in (96, 130, 1024):
            n_in = WIDTHS[k % len(WIDTHS)]
            k += 1
            total += 1
            label = f"mul_mm_pre Q4_0 in={n_in:5} out={n_out:4} n={n:3}"
            try:
                err = run_case("mm-pre-q4_0", Q4_0, n_in, n_out, n)
            except Exception as ex:
                print(f"FAIL {label}: {ex}")
                bad += 1
                continue
            bad += not err <= TOL
            worst = max(worst, err)
            print(f"{'ok  ' if err <= TOL else 'FAIL'} {label} rel_err={err:.2e}{' HIGH' if err > HIGH else ''}")
    ok = bad == 0 and total == 9
    print(f"kernel_cases_cuda: {total - bad}/{total} cases, worst {worst:.2e}:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
