"""v2 end-to-end greedy parity against llama-server b13707. Usage (from the repo root):

    check_parity_v2.py MODEL [--bos ID]

For each of the 20 prompt texts in tests/expected/greedy_1b.json:
  1. llama-server tokenizes the text for MODEL (`/tokenize`, BOS added). Our prompt IDs from
     `generate --json` must equal them, so every model is checked with its own vocabulary. With
     `--bos ID`, the first prompt ID must also be ID.
  2. llama-server decodes 64 greedy tokens with `ignore_eos`, and so do we.
  3. All 64 tokens match, or the frozen tie rule of tests/check_greedy.py applies at the first
     difference i: take the server's two best tokens at i that are not end-of-generation tokens
     (`ignore_eos` bans those, but `top_logprobs` still lists them). The prompt passes only if the
     server's token is the first, ours is the second, and their log-probability gap is under 0.03.
     At most 2 of the 20 prompts may pass that way.
     The server's list of probabilities leaves out tokens that end inside a UTF-8 character, so the
     tokens come from `return_tokens`. When the list is short, the probabilities at i come from a
     second request for one token after the first i.

PARITY_REFERENCE names another file for llama-server to load in place of MODEL. The CUDA checks set it
to the same weights stored as F32 or F16 (bench/modal_cuda.py), because llama.cpp's CUDA kernels round
the input of a product with quantized weights to 8 bits. On the 1B Q4_0 that moves log-probabilities by
up to 0.17 from tests/ref_numpy.py, far more than the tie rule's 0.03. Metal does not round.

Any failure exits nonzero. The last line is PASS or FAIL. Median decode tok/s is printed, not gated.
"""
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

SERVER = "bench/baseline/llama-b13707/llama-server"
PROMPTS = "tests/expected/greedy_1b.json"
N = 64
N_PROMPTS = 20
TIE_GAP = 0.03
MAX_TIES = 2
# Texts of end-of-generation tokens, as in src/tokenizer.blood.
EOG_TEXTS = {
    "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>",
    "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<end_of_turn>", "<eos>",
}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def start_server(model, port):
    # -ub 1 feeds the prompt one token at a time. llama.cpp's Metal kernels for several tokens at once
    # lose precision: on a Q4_K_M 1B their log-probabilities were up to 0.12 from tests/ref_numpy.py,
    # against 0.011 with -ub 1 and 0.003 for ours. The tie rule needs a reference better than 0.03.
    model = os.environ.get("PARITY_REFERENCE", model)
    srv = subprocess.Popen([SERVER, "-m", model, "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1", "-ub", "1", "--port", str(port)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return srv
        except Exception:
            if srv.poll() is not None:
                break
            time.sleep(0.3)
    srv.terminate()
    raise RuntimeError("llama-server did not start")


def one_step(model, prompt):
    """The server's probabilities for the token after `prompt`, or None when it leaves them out."""
    port = free_port()
    srv = start_server(model, port)
    try:
        r = post(port, "/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0, "ignore_eos": True,
                                       "n_probs": 10, "cache_prompt": False})
        return next(iter(r["completion_probabilities"]), None)
    finally:
        srv.terminate()
        srv.wait()


def server_refs(model, texts):
    """For each text: prompt IDs, greedy tokens, and probabilities (possibly fewer than the tokens)."""
    port = free_port()
    srv = start_server(model, port)
    refs = []
    try:
        for text in texts:
            ids = post(port, "/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
            r = post(port, "/completion", {"prompt": ids, "n_predict": N, "temperature": 0, "ignore_eos": True,
                                           "n_probs": 10, "cache_prompt": False, "return_tokens": True})
            refs.append((ids, [int(t) for t in r["tokens"]], r["completion_probabilities"]))
    finally:
        srv.terminate()
        srv.wait()
    return refs


def ours(model, text, tmp):
    path = os.path.join(tmp, "prompt.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run(["./blood_cpp", "generate", model, "--file", path, "-n", str(N), "--ignore-eos", "--json"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"generate exited {r.returncode}: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def top2(step):
    """The server's two best tokens at one step that are not end-of-generation tokens."""
    cands = [(t["id"], t["logprob"]) for t in step["top_logprobs"] if t["token"] not in EOG_TEXTS]
    cands.sort(key=lambda c: -c[1])
    return cands[:2]


def main():
    args = sys.argv[1:]
    bos = None
    if len(args) == 3 and args[1] == "--bos":
        bos = int(args[2])
    elif len(args) != 1:
        sys.exit("usage: check_parity_v2.py MODEL [--bos ID]")
    model = args[0]
    full = ties = bad = 0
    tps = []
    try:
        texts = [e["prompt"] for e in json.load(open(PROMPTS))["entries"]]
        if len(texts) != N_PROMPTS:
            raise RuntimeError(f"want {N_PROMPTS} prompts, {PROMPTS} has {len(texts)}")
        refs = server_refs(model, texts)
        with tempfile.TemporaryDirectory() as tmp:
            for k, (text, (ids, ref, probs)) in enumerate(zip(texts, refs)):
                g = ours(model, text, tmp)
                got = [int(t) for t in g["tokens"]]
                if [int(t) for t in g["prompt_ids"]] != ids:
                    print(f"FAIL prompt {k}: our prompt IDs differ from llama-server's /tokenize")
                    bad += 1
                    continue
                if bos is not None and (not ids or ids[0] != bos):
                    print(f"FAIL prompt {k}: first prompt ID {ids[:1]}, want BOS {bos}")
                    bad += 1
                    continue
                if len(got) != N or len(ref) != N:
                    print(f"FAIL prompt {k}: ours {len(got)} tokens, server {len(ref)}, want {N}")
                    bad += 1
                    continue
                if float(g["decode_ms"]) > 0:
                    tps.append(N * 1000.0 / float(g["decode_ms"]))
                i = next((j for j in range(N) if got[j] != ref[j]), None)
                if i is None:
                    full += 1
                    continue
                whole = [int(s["id"]) for s in probs] == ref
                step = probs[i] if whole else one_step(model, ids + ref[:i])
                best = top2(step) if step else []
                if len(best) == 2:
                    (id0, lp0), (id1, lp1) = best
                    gap = lp0 - lp1
                    if id0 == ref[i] and id1 == got[i] and gap < TIE_GAP:
                        print(f"TIE prompt {k} at token {i}: server {id0} ({lp0:.4f}), ours {got[i]} = second ({lp1:.4f}), gap {gap:.4f}")
                        ties += 1
                        continue
                print(f"FAIL prompt {k} at token {i}: server {ref[i]}, ours {got[i]}, top2 {best}")
                bad += 1
    except Exception as ex:
        print(f"FAIL: {ex}")
        bad += 1
    if ties > MAX_TIES:
        print(f"FAIL: {ties} prompts used the tie path, at most {MAX_TIES} may")
    ok = bad == 0 and ties <= MAX_TIES and full + ties == N_PROMPTS
    med = statistics.median(tps) if tps else 0.0
    print(f"check_parity_v2 {os.path.basename(model)}: full {full}, tie {ties}, bad {bad}, median decode {med:.1f} tok/s (not gated):",
          "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
