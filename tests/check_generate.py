"""PR 1 CLI check. Usage (from the repo root): check_generate.py MODEL_1B MODEL_3B

1. Seeds: the same seed twice gives the same bytes, and two seeds give different text, for
   `generate` (plain and `--chat`) and for `agents`, where agent i samples with seed + i, so two
   agents with the same suffix must differ, and agent 1 of a `--seed 5` run must give the same
   tokens as a separate one-agent run with `--seed 6`.
2. Streaming: `generate` on MODEL_3B runs in a pseudo-terminal, and its first output must
   arrive before half of the total run time.
3. Speed: what sampling adds to a decode step on MODEL_3B must be within 3 percent of a greedy
   step. `gate1_run sample-bench` times that work directly (the logits readback plus one draw at
   `--temp 0.8`), which another GPU job on the machine barely affects. It is compared with the
   fastest greedy step seen, since contention only makes steps slower. The end-to-end ratio of
   `--temp 0.8` to greedy decode tok/s is not held to 3 percent: runs swing by 15 to 30 percent on
   a shared machine, more than the 3 percent this would need to resolve. It must still be at least
   0.50, which catches a sampler that is broken rather than slow. Runs go in blocks of four,
   greedy, sampled, sampled, greedy, so a run's place in a burst and slow drift cancel. Every run
   must give exactly SPEED_N tokens and finite timings, with decode and prefill time above zero.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import math
import os
import pty
import select
import statistics
import subprocess
import sys
import tempfile
import time

SPEED_BLOCKS = 3
SPEED_N = 128
SPEED_SLACK = 0.03
RATIO_FLOOR = 0.50


def run(args):
    r = subprocess.run(["./blood_cpp"] + args, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} exited {r.returncode}: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout


def check_seeds(m1, tmp):
    bad = 0
    base = ["generate", m1, "--prompt", "Once upon a time", "-n", "48", "--ignore-eos", "--temp", "0.8"]
    a, b, c = run(base + ["--seed", "42"]), run(base + ["--seed", "42"]), run(base + ["--seed", "43"])
    if a != b:
        print("BAD generate: seed 42 twice gave different bytes"); bad += 1
    if a == c:
        print("BAD generate: seeds 42 and 43 gave the same text"); bad += 1
    chat = ["generate", m1, "--chat", "--prompt", "Write a short poem about rain.", "-n", "40", "--ignore-eos"]
    x, y, z = run(chat + ["--seed", "7"]), run(chat + ["--seed", "7"]), run(chat + ["--seed", "8"])
    if x != y:
        print("BAD generate --chat: seed 7 twice gave different bytes"); bad += 1
    if x == z:
        print("BAD generate --chat: seeds 7 and 8 gave the same text"); bad += 1
    prefix = os.path.join(tmp, "prefix.txt")
    sufs = os.path.join(tmp, "suffixes.json")
    with open(prefix, "w") as f:
        f.write("Here is a story about a dragon.")
    with open(sufs, "w") as f:
        json.dump([" Once", " Once"], f)
    ag = ["agents", m1, "--prefix", prefix, "--suffixes", sufs, "-n", "32", "--ignore-eos", "--json", "--temp", "0.9"]
    p = json.loads(run(ag + ["--seed", "5"]).decode().strip().splitlines()[-1])["tokens"]
    q = json.loads(run(ag + ["--seed", "5"]).decode().strip().splitlines()[-1])["tokens"]
    if p != q:
        print("BAD agents: seed 5 twice gave different tokens"); bad += 1
    if p[0] == p[1]:
        print("BAD agents: agents 0 and 1 share a suffix and seeds 5 and 6, but gave the same tokens"); bad += 1
    one = os.path.join(tmp, "one.json")
    with open(one, "w") as f:
        json.dump([" Once"], f)
    solo = ["agents", m1, "--prefix", prefix, "--suffixes", one, "-n", "32", "--ignore-eos", "--json", "--temp", "0.9"]
    r = json.loads(run(solo + ["--seed", "6"]).decode().strip().splitlines()[-1])["tokens"]
    if len(r) != 1 or r[0] != p[1]:
        print("BAD agents: agent 1 of --seed 5 differs from a one-agent run with --seed 6"); bad += 1
    if bad == 0:
        print("ok  seeds: same seed same bytes, other seed other text (generate, generate --chat, agents), "
              "agent i uses seed + i")
    return bad


def check_stream(m3):
    cmd = ["./blood_cpp", "generate", m3, "--prompt", "Tell me a long story about the sea.", "-n", "256",
           "--ignore-eos", "--temp", "0.8", "--seed", "1"]
    master, slave = pty.openpty()
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=slave, stderr=subprocess.DEVNULL)
    os.close(slave)
    first, total, got = None, 0, b""
    while True:
        ready, _, _ = select.select([master], [], [], 0.05)
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                chunk = b""
            if not chunk:
                break
            if first is None and chunk.strip():
                first = time.monotonic() - t0
            got += chunk
        elif proc.poll() is not None:
            break
    proc.wait()
    total = time.monotonic() - t0
    os.close(master)
    if proc.returncode != 0 or first is None:
        print(f"BAD stream: exit {proc.returncode}, {len(got)} bytes")
        return 1
    ok = first < total / 2
    print(f"{'ok ' if ok else 'BAD'} stream: first output at {first:.2f} s of {total:.2f} s ({len(got)} bytes)")
    return 0 if ok else 1


def decode_tps(m3, prompt_file, extra):
    out = run(["generate", m3, "--file", prompt_file, "-n", str(SPEED_N), "--ignore-eos", "--json"] + extra)
    j = json.loads(out.decode().strip().splitlines()[-1])
    n = len(j["tokens"])
    if n != SPEED_N:
        raise RuntimeError(f"generate {' '.join(extra)} gave {n} tokens, not {SPEED_N}")
    dec, pre = float(j["decode_ms"]), float(j["prefill_ms"])
    if not (math.isfinite(dec) and math.isfinite(pre) and dec > 0 and pre > 0):
        raise RuntimeError(f"generate {' '.join(extra)} reported bad timings: decode_ms {dec}, prefill_ms {pre}")
    return SPEED_N * 1000.0 / dec


def check_speed(m3, tmp):
    prompt = json.load(open("tests/expected/greedy_3b.json"))["entries"][0]["prompt"]
    path = os.path.join(tmp, "speed.txt")
    with open(path, "w") as f:
        f.write(prompt)
    decode_tps(m3, path, [])  # warm up
    greedy, sampled, ratios = [], [], []
    for k in range(SPEED_BLOCKS):
        g1 = decode_tps(m3, path, [])
        s1 = decode_tps(m3, path, ["--temp", "0.8", "--seed", str(2 * k)])
        s2 = decode_tps(m3, path, ["--temp", "0.8", "--seed", str(2 * k + 1)])
        g2 = decode_tps(m3, path, [])
        greedy += [g1, g2]
        sampled += [s1, s2]
        ratios.append((s1 + s2) / (g1 + g2))
    b = subprocess.run(["./gate1_run", "sample-bench", m3], capture_output=True, text=True)
    if b.returncode != 0:
        raise RuntimeError(f"sample-bench exited {b.returncode}: {b.stderr.strip()[-300:]}")
    words = b.stderr.split()
    us = float(words[words.index("median") + 1])
    if not (math.isfinite(us) and us > 0):
        raise RuntimeError(f"sample-bench reported a bad median: {b.stderr.strip()}")
    step_us = 1e6 / max(greedy)
    if not (math.isfinite(step_us) and step_us > 0):
        raise RuntimeError(f"bad fastest greedy step: {step_us} us")
    share = us / step_us
    ok = share <= SPEED_SLACK
    print(f"{'ok ' if ok else 'BAD'} speed: sampling adds {us:.0f} us per token ({b.stderr.strip()}), "
          f"{share * 100:.2f}% of the fastest greedy step ({step_us:.0f} us), limit {SPEED_SLACK * 100:.0f}%")
    r = statistics.median(ratios)
    floor_ok = r >= RATIO_FLOOR
    print(f"{'ok ' if floor_ok else 'BAD'} end to end (floor {RATIO_FLOOR:.2f}): median block ratio --temp 0.8 / greedy {r:.3f} ({(r - 1) * 100:+.1f}%), "
          f"blocks {[round(x, 3) for x in ratios]}, median greedy {statistics.median(greedy):.1f} tok/s, "
          f"--temp 0.8 {statistics.median(sampled):.1f} tok/s")
    print(f"    greedy runs {[round(x, 1) for x in greedy]}, sampled runs {[round(x, 1) for x in sampled]}")
    return (0 if ok else 1) + (0 if floor_ok else 1)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: check_generate.py MODEL_1B MODEL_3B")
    m1, m3 = sys.argv[1], sys.argv[2]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            bad = check_seeds(m1, tmp) + check_stream(m3) + check_speed(m3, tmp)
        ok = bad == 0
    except Exception as ex:
        print(f"FAIL: {ex}")
        ok = False
    print("check_generate:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
