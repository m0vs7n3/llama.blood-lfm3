"""PR 1 sampler check. Usage (from the repo root): check_sampler.py MODEL

Part 1: 200 random logit vectors, a third of them with many equal logits, some with banned
tokens (-FLT_MAX or -Inf, as `ignore_eos` masks), and random settings for every filter.
`gate1_run sample-dist DIR` runs `Sampler.dist`; a NumPy version of the same chain (penalties,
top-k, top-p, min-p, temperature; f32 logits and f64 normalization like the Blood code) is the
reference. The kept IDs must be equal, in order, and each probability must agree within 1e-5.
Then 4 vectors the sampler must refuse (empty of drawable tokens, NaN, +Inf): `sample-dist`
must exit nonzero.

Part 2: 20 real prompts (tests/expected/greedy_1b.json) on MODEL. `gate1_run prompt-dist MODEL DIR`
runs the prompt through the real graph and samples the first new token's distribution. That
distribution must match the NumPy chain on the same logits (as in part 1), and must match
llama-server b13707 with `post_sampling_probs: true` and `n_probs: 40` within 0.01 for every ID
either side keeps (an ID the other side drops counts as 0). The settings rotate over four sets,
one with a repeat penalty over the prompt tokens.

Every distribution is validated first: finite probabilities in (0, 1], summing to 1 within 1e-4,
unique IDs inside the vocabulary, and as many IDs as probabilities. Logits read back must be
finite. Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np

SERVER = "bench/baseline/llama-b13707/llama-server"
PROMPTS = "tests/expected/greedy_1b.json"
N_RANDOM = 200
PROB_TOL = 1e-5
SERVER_TOL = 0.01
N_PROBS = 40

# (temperature, top_k, top_p, min_p, repeat_penalty, repeat_last_n) for part 2.
REAL_SETTINGS = [
    (0.8, 40, 0.95, 0.05, 1.0, 64),
    (1.0, 10, 0.9, 0.0, 1.0, 64),
    (0.5, 40, 0.8, 0.02, 1.0, 64),
    (1.0, 20, 1.0, 0.0, 1.3, 64),
]

F32 = np.float32
FLT_MAX = F32(np.finfo(np.float32).max)
SUM_TOL = 1e-4


def ref_dist(logits, temp, top_k, top_p, min_p, penalty, last_n, recent):
    """The chain of src/sampler.blood, ties toward the lower ID. None when nothing can be drawn."""
    l = np.array(logits, dtype=F32)
    n = len(l)
    if penalty != 1.0:
        window = recent[-last_n:] if last_n > 0 else []
        for t in dict.fromkeys(window):
            if t >= n or l[t] <= -FLT_MAX:
                continue
            v = l[t]
            with np.errstate(over="ignore"):
                w = v * F32(penalty) if v <= 0 else v / F32(penalty)
            l[t] = min(w, FLT_MAX)
    if temp <= 0:
        best = int(np.argmax(l))
        return None if l[best] <= -FLT_MAX else ([best], [1.0])
    k = n if top_k == 0 or top_k > n else top_k
    order = np.lexsort((np.arange(n), -l))[:k]
    order = order[l[order] > -FLT_MAX]
    if len(order) == 0:
        return None
    vals = l[order]
    if top_p < 1.0:
        p = softmax(vals, 1.0)
        s, keep = 0.0, len(order)
        for i in range(len(order)):
            s += float(p[i])
            if s >= float(F32(top_p)):
                keep = i + 1
                break
        order, vals = order[:keep], vals[:keep]
    if min_p > 0.0:
        floor = F32(vals[0] + F32(np.log(F32(min_p))))
        keep = 1
        while keep < len(vals) and vals[keep] >= floor:
            keep += 1
        order, vals = order[:keep], vals[:keep]
    p = softmax(vals, float(F32(temp)))
    keep = len(p)
    while keep > 1 and p[keep - 1] <= 0:
        keep -= 1
    return [int(x) for x in order[:keep]], [float(x) for x in p[:keep]]


def softmax(vals, temp):
    """Probabilities as f32, normalized in f64 like src/sampler.blood."""
    e = np.exp((vals.astype(np.float64) - float(vals[0])) / temp)
    s = 0.0
    for x in e:
        s += float(x)
    return (e / s).astype(F32)


def write_params(d, temp, top_k, top_p, min_p, penalty, last_n, recent):
    w = struct.pack("<f", temp) + struct.pack("<I", top_k) + struct.pack("<ff", top_p, min_p)
    w += struct.pack("<f", penalty) + struct.pack("<II", last_n, len(recent))
    w += struct.pack(f"<{len(recent)}I", *recent)
    with open(os.path.join(d, "params.bin"), "wb") as f:
        f.write(w)


def read_dist(d):
    raw = open(os.path.join(d, "dist.bin"), "rb").read()
    pairs = [struct.unpack_from("<If", raw, i) for i in range(0, len(raw), 8)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {r.returncode}: {r.stderr.strip()[-400:]}")


def valid_dist(ids, ps, n_vocab):
    """None when (ids, ps) is a well-formed distribution, else what is wrong."""
    if len(ids) != len(ps):
        return f"{len(ids)} IDs but {len(ps)} probabilities"
    if not ids:
        return "no tokens kept"
    if len(set(ids)) != len(ids):
        return "an ID is kept twice"
    if any(t < 0 or t >= n_vocab for t in ids):
        return "an ID is outside the vocabulary"
    for p in ps:
        if math.isnan(p) or math.isinf(p) or p <= 0.0 or p > 1.0:
            return f"bad probability {p!r}"
    total = math.fsum(ps)
    if not abs(total - 1.0) <= SUM_TOL:
        return f"probabilities sum to {total!r}"
    return None


def same_dist(ids, ps, ref, n_vocab):
    """None when ours is valid and equals the reference, else what is wrong."""
    err = valid_dist(ids, ps, n_vocab)
    if err:
        return f"ours is invalid: {err}"
    if ref is None:
        return "the reference has nothing to draw, but ours kept tokens"
    rids, rps = ref
    if ids != rids:
        return f"kept IDs differ: ours {ids[:8]}... ({len(ids)}), ref {rids[:8]}... ({len(rids)})"
    worst = max(abs(a - b) for a, b in zip(ps, rps))
    if not worst <= PROB_TOL:
        return f"probability differs by {worst:.2e}"
    return None


def random_case(rng, k):
    n = int(rng.choice([1, 2, 3, 7, 50, 1000, 4096, 32000]))
    if k % 3 == 0:
        # Many ties: a few distinct levels.
        logits = rng.integers(-4, 5, n).astype(F32) * F32(0.5)
    elif k % 3 == 1:
        logits = (rng.standard_normal(n) * 3).astype(F32)
    else:
        logits = rng.uniform(-10, 10, n).astype(F32)
    if k % 17 == 0:
        logits[:] = F32(1.25)
    if k % 5 == 0 and n > 1:
        # Bans, as ignore_eos masks them, but never all of them.
        m = rng.integers(0, n, max(1, n // 10))
        logits[m] = -FLT_MAX if k % 2 == 0 else -np.inf
        logits[int(rng.integers(0, n))] = F32(0.5)
    temp = float(rng.choice([0.0, 0.3, 0.8, 1.0, 1.7]))
    top_k = int(rng.choice([0, 1, 5, 40, n + 3]))
    top_p = float(rng.choice([1.0, 0.95, 0.7, 0.5, 0.1, 0.0]))
    min_p = float(rng.choice([0.0, 0.0, 0.05, 0.2, 0.9]))
    penalty = float(rng.choice([1.0, 1.0, 1.1, 0.8, 2.0]))
    last_n = int(rng.choice([0, 4, 64]))
    recent = [int(x) for x in rng.integers(0, n + 5, int(rng.integers(0, 12)))]
    return logits, (temp, top_k, top_p, min_p, penalty, last_n, recent)


def gate1_dist(d, logits, prm):
    """Runs sample-dist; returns (ok, ids, ps)."""
    logits.astype("<f4").tofile(os.path.join(d, "logits.bin"))
    write_params(d, *prm)
    r = subprocess.run(["./gate1_run", "sample-dist", d], capture_output=True, text=True)
    if r.returncode != 0:
        return False, [], []
    ids, ps = read_dist(d)
    return True, ids, ps


def part_random(tmp):
    rng = np.random.default_rng(20261226)
    bad, ties, banned = 0, 0, 0
    for k in range(N_RANDOM):
        logits, prm = random_case(rng, k)
        d = os.path.join(tmp, f"r{k}")
        os.makedirs(d)
        ran, ids, ps = gate1_dist(d, logits, prm)
        ref = ref_dist(logits, *prm)
        if len(set(logits.tolist())) < len(logits):
            ties += 1
        if (logits <= -FLT_MAX).any():
            banned += 1
        err = same_dist(ids, ps, ref, len(logits)) if ran else ("sample-dist failed" if ref is not None else None)
        if err is not None:
            print(f"FAIL random case {k} (n {len(logits)}, settings {prm[:6]}): {err}")
            bad += 1
    print(f"part 1: {N_RANDOM - bad}/{N_RANDOM} random vectors match NumPy ({ties} have equal logits, {banned} have banned tokens)")
    refuse = {
        "all banned": np.array([-FLT_MAX, -np.inf, -FLT_MAX], dtype=F32),
        "all banned, greedy": np.array([-np.inf, -np.inf], dtype=F32),
        "NaN": np.array([1.0, np.nan, 0.5], dtype=F32),
        "+Inf": np.array([1.0, np.inf], dtype=F32),
    }
    refused_bad = 0
    for i, (name, logits) in enumerate(refuse.items()):
        d = os.path.join(tmp, f"x{i}")
        os.makedirs(d)
        temp = 0.0 if "greedy" in name else 0.8
        ran, _, _ = gate1_dist(d, logits, (temp, 40, 0.95, 0.05, 1.0, 64, []))
        if ran:
            print(f"FAIL refuse case {name}: sample-dist accepted it")
            refused_bad += 1
    print(f"part 1: {len(refuse) - refused_bad}/{len(refuse)} vectors with nothing valid to draw are refused")
    return bad == 0 and refused_bad == 0


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def start_server(model, port):
    srv = subprocess.Popen([SERVER, "-m", model, "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1", "--port", str(port)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return srv
        except Exception:
            if srv.poll() is not None:
                break
            time.sleep(0.3)
    srv.terminate()
    raise RuntimeError("llama-server did not start")


def part_server(model, tmp):
    entries = json.load(open(PROMPTS))["entries"]
    port = free_port()
    srv = start_server(model, port)
    refs = []
    try:
        for k, e in enumerate(entries):
            temp, top_k, top_p, min_p, pen, last_n = REAL_SETTINGS[k % len(REAL_SETTINGS)]
            r = post(port, "/completion", {
                "prompt": e["prompt_ids"], "n_predict": 1, "temperature": temp, "top_k": top_k, "top_p": top_p,
                "min_p": min_p, "repeat_penalty": pen, "repeat_last_n": last_n, "n_probs": N_PROBS,
                "post_sampling_probs": True, "cache_prompt": False, "seed": 1,
            })
            refs.append({t["id"]: t["prob"] for t in r["completion_probabilities"][0]["top_probs"]})
    finally:
        srv.terminate()
        srv.wait()
    bad, worst_all = 0, 0.0
    for k, (e, server) in enumerate(zip(entries, refs)):
        temp, top_k, top_p, min_p, pen, last_n = REAL_SETTINGS[k % len(REAL_SETTINGS)]
        ids = [int(x) for x in e["prompt_ids"]]
        d = os.path.join(tmp, f"p{k}")
        os.makedirs(d)
        with open(os.path.join(d, "ids.bin"), "wb") as f:
            f.write(struct.pack(f"<{len(ids)}I", *ids))
        write_params(d, temp, top_k, top_p, min_p, pen, last_n, ids)
        run(["./gate1_run", "prompt-dist", model, d])
        ours_ids, ours_ps = read_dist(d)
        logits = np.fromfile(os.path.join(d, "logits.bin"), "<f4")
        if len(logits) == 0 or not np.isfinite(logits).all():
            print(f"FAIL prompt {k}: the logits read back are empty or not finite")
            bad += 1
            continue
        ref = ref_dist(logits, temp, top_k, top_p, min_p, pen, last_n, ids)
        err = same_dist(ours_ids, ours_ps, ref, len(logits))
        if err is None:
            err = valid_dist(list(server), list(server.values()), len(logits))
            err = f"the server's distribution is invalid: {err}" if err else None
        if err is not None:
            print(f"FAIL prompt {k}: {err}")
            bad += 1
            continue
        ours = dict(zip(ours_ids, ours_ps))
        # The server lists at most N_PROBS IDs; compare everything it lists and everything we keep
        # that ranks within N_PROBS.
        keys = set(server) | set(ours_ids[:N_PROBS])
        worst = max(abs(ours.get(t, 0.0) - server.get(t, 0.0)) for t in keys)
        ok = worst <= SERVER_TOL
        worst_all = max(worst, worst_all)
        dropped = sorted(set(server) ^ set(ours_ids))
        print(f"{'ok ' if ok else 'BAD'} prompt {k:2}: kept ours {len(ours_ids):2} server {len(server):2}, worst prob gap {worst:.4f}"
              + (f", kept by one side only {dropped}" if dropped else ""))
        if not ok:
            bad += 1
    print(f"part 2: {len(entries) - bad}/{len(entries)} prompts within {SERVER_TOL} of llama-server, worst gap {worst_all:.4f}")
    return bad == 0 and len(entries) == 20


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: check_sampler.py MODEL")
    model = sys.argv[1]
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ok1 = part_random(tmp)
            ok2 = part_server(model, tmp)
            ok = ok1 and ok2
    except Exception as ex:
        print(f"FAIL: {ex}")
        ok = False
    print("check_sampler:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
