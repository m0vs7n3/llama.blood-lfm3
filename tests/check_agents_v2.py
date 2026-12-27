"""8 and 16 agents against solo runs of the same prompts. Usage (from the repo root):

    check_agents_v2.py MODEL

The shared prefix is the start of tests/prompts/shared_3072.txt, long enough to span two prefix
chunks of 512 tokens. The 16 suffixes are the 8 of tests/prompts/suffixes.json plus 8 variants.
For 8 and for 16 agents, agent a's 64 greedy tokens must equal those of `agents` run with suffix a
alone, which uses the one-row kernels. A difference passes only under the frozen tie rule, judged by
llama-server at the first different token i, on the prompt plus the solo tokens before i: the two
picks must be the server's two best tokens, with a log-probability gap under 0.03. At most 1 agent in
8 and 2 in 16 may pass that way.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_parity_v2 import TIE_GAP, free_port, post, start_server, top2  # noqa: E402

N = 64
PREFIX_CHARS = 2000
CHUNK = 512  # bcpp.PREFIX_CHUNK


def cli(args):
    r = subprocess.run(["./blood_cpp"] + args, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"{args[0]} exited {r.returncode}: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def agents(model, prefix, sufs, tmp):
    path = os.path.join(tmp, "sufs.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sufs, f)
    out = cli(["agents", model, "--prefix", prefix, "--suffixes", path, "-n", str(N), "--ignore-eos", "--json"])
    if len(out["tokens"]) != len(sufs) or any(len(t) != N for t in out["tokens"]):
        raise RuntimeError(f"want {len(sufs)} streams of {N} tokens")
    if not math.isfinite(float(out["step_ms"])):
        raise RuntimeError(f"step_ms is {out['step_ms']}")
    return out


def judge(model, diffs, text, sufs, solo):
    """For each (agents, a, i, token), the server's (is a tie, two best tokens)."""
    port = free_port()
    srv = start_server(model, port)
    verdicts = []
    try:
        def ids(content, bos):
            return post(port, "/tokenize", {"content": content, "add_special": bos, "parse_special": True})["tokens"]
        prefix_ids = ids(text, True)
        for _, a, i, tok in diffs:
            prompt = prefix_ids + ids(sufs[a], False) + solo[a][:i]
            r = post(port, "/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0, "ignore_eos": True,
                                           "n_probs": 10, "cache_prompt": False})
            best = top2(r["completion_probabilities"][0])
            tie = len(best) == 2 and {best[0][0], best[1][0]} == {solo[a][i], tok} and best[0][1] - best[1][1] < TIE_GAP
            verdicts.append((tie, best))
    finally:
        srv.terminate()
        srv.wait()
    return verdicts


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: check_agents_v2.py MODEL")
    model, bad = sys.argv[1], 0
    try:
        with open("tests/prompts/shared_3072.txt", encoding="utf-8") as f:
            text = f.read()[:PREFIX_CHARS]
        with open("tests/prompts/suffixes.json", encoding="utf-8") as f:
            base = json.load(f)
        sufs = base + [s.replace("Agent ", "Reviewer ").replace("\nAnswer:", "\nShort answer:") for s in base]
        if len(set(sufs)) != 16:
            raise RuntimeError(f"want 16 different suffixes, got {len(set(sufs))}")
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "prefix.txt")
            with open(prefix, "w", encoding="utf-8") as f:
                f.write(text)
            solo = []
            for s in sufs:
                out = agents(model, prefix, [s], tmp)
                if not CHUNK < int(out["prefix_len"]) <= 2 * CHUNK:
                    raise RuntimeError(f"prefix has {out['prefix_len']} tokens, want two chunks")
                solo.append(out["tokens"][0])
            diffs, same = [], {}
            for n in (8, 16):
                out = agents(model, prefix, sufs[:n], tmp)
                same[n] = 0
                for a in range(n):
                    i = next((j for j in range(N) if out["tokens"][a][j] != solo[a][j]), None)
                    if i is None:
                        same[n] += 1
                    else:
                        diffs.append((n, a, i, out["tokens"][a][i]))
                print(f"{n} agents: step_ms {float(out['step_ms']):.2f} (not gated)")
        verdicts = judge(model, diffs, text, sufs, solo) if diffs else []
        for n in (8, 16):
            ties = 0
            for (m, a, i, tok), (tie, best) in zip(diffs, verdicts, strict=True):
                if m != n:
                    continue
                print(f"{'TIE' if tie else 'FAIL'} {n} agents, agent {a} at token {i}: solo {solo[a][i]}, batched {tok}, server top2 {best}")
                ties += tie
                bad += not tie
            if ties > n // 8:
                print(f"FAIL: {ties} of {n} agents used the tie path, at most {n // 8} may")
                bad += 1
            if same[n] + ties != n:
                bad += 1
            print(f"{n} agents: {same[n]} identical to solo, {ties} by tie")
    except Exception as ex:
        print(f"FAIL: {ex!r}")
        bad += 1
    print(f"check_agents_v2 {os.path.basename(model)}:", "PASS" if bad == 0 else "FAIL")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
