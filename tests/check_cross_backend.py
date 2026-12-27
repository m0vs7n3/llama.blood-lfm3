"""Greedy tokens of this machine against tokens recorded on another one. Usage (from the repo root):

    check_cross_backend.py --record MODEL FILE   on the Mac: writes our tokens for the 20 prompts
    check_cross_backend.py MODEL FILE            on the CUDA machine: compares

The prompts are those of tests/expected/greedy_1b.json, 64 tokens each. A prompt passes when all
tokens match. At the first difference it passes only under the tie rule: the two picks are the two
best tokens of llama-server b13707 there, with a log-probability gap under 0.03. At most 2 of the 20
may pass that way. Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_parity_v2 import MAX_TIES, N, N_PROMPTS, PROMPTS, TIE_GAP, one_step, ours, top2  # noqa: E402


def run_all(model):
    with open(PROMPTS, encoding="utf-8") as f:
        texts = [e["prompt"] for e in json.load(f)["entries"]]
    with tempfile.TemporaryDirectory() as tmp:
        outs = [ours(model, t, tmp) for t in texts]
    return [{"prompt_ids": o["prompt_ids"], "tokens": o["tokens"]} for o in outs]


def main():
    args = sys.argv[1:]
    record = args[:1] == ["--record"]
    if len(args) != 2 + record:
        sys.exit("usage: check_cross_backend.py [--record] MODEL FILE")
    model, path = args[-2:]
    here = run_all(model)
    if record:
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"model": os.path.basename(model), "entries": here}, separators=(",", ":")) + "\n")
        print(f"wrote {path}")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    there, full, ties, bad = data["entries"], 0, 0, 0
    if data["model"] != os.path.basename(model) or len(there) != N_PROMPTS or len(here) != N_PROMPTS:
        sys.exit(f"FAIL: {path} is not a recording of {N_PROMPTS} prompts for {model}")
    for k, (a, b) in enumerate(zip(there, here)):
        if a["prompt_ids"] != b["prompt_ids"] or len(a["tokens"]) != N or len(b["tokens"]) != N:
            print(f"FAIL prompt {k}: different prompt IDs or token counts")
            bad += 1
            continue
        i = next((j for j in range(N) if a["tokens"][j] != b["tokens"][j]), None)
        if i is None:
            full += 1
            continue
        step = one_step(model, a["prompt_ids"] + a["tokens"][:i])
        best = top2(step) if step else []
        tie = len(best) == 2 and {best[0][0], best[1][0]} == {a["tokens"][i], b["tokens"][i]} and best[0][1] - best[1][1] < TIE_GAP
        print(f"{'TIE' if tie else 'FAIL'} prompt {k} at token {i}: recorded {a['tokens'][i]}, here {b['tokens'][i]}, server top2 {best}")
        ties += tie
        bad += not tie
    ok = bad == 0 and ties <= MAX_TIES and full + ties == N_PROMPTS
    print(f"check_cross_backend {os.path.basename(model)}: full {full}, tie {ties}, bad {bad}:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
