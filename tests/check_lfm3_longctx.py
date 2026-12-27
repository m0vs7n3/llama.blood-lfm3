#!/usr/bin/env python3
"""LFM3 long-context stress and boundary checks.

Usage (from the repo root, wrapped in the shared GPU flock when needed):
    tests/check_lfm3_longctx.py MODEL BINARY [--ctx 32768] [--n 8]
        [--quick] [--timeout 900] [--port 18094] [--oracle-json FILE]
        [--llama-server PATH] [--model-label NAME]

What it checks:
  1. prompt > ctx fails cleanly (nonzero exit, "prompt of N tokens exceeds --ctx C") before
     allocating the graph.
  2. --ctx 0 fails cleanly ("LFM3 context must be at least 1 token").
  3. Builds a prompt of ~32K tokens (just under ctx, leaving room for n generated tokens)
     from tests/prompts/shared_3072.txt, runs `bcpp lfm3 MODEL --file PROMPT --ctx C -n N --json`
     and verifies exit 0, prompt_tokens matches the tokenizer count, and sane non-empty tokens.
     It samples /proc/<pid>/status for peak RSS and reports wall/prefill/decode times.
  4. Optional oracle compare: with --oracle-json FILE, starts llama-server on 127.0.0.1:PORT
     (default 18094) with -c CTX, collects greedy tokens for the same 32K prompt, stops the
     server BEFORE invoking bcpp, and compares token ids (tolerating one trailing EOS token
     when the ids are read from GGUF metadata). If FILE already exists it is reused.

Notes:
  - Prompt construction is deterministic and uses only repo fixtures; no extra prompt files
    are written to the repository.
  - The full 32K prefill is slow on the baseline Vulkan bridge (hundreds of seconds); use
    --quick to run only the fast boundary checks.
  - Exit status is 0 only when all performed checks pass.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARED = os.path.join(ROOT, "tests", "prompts", "shared_3072.txt")


def env_with_libs():
    env = os.environ.copy()
    return env


def run_cmd(cmd, timeout, sample_proc=False):
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", env=env_with_libs())
    peak_kb = 0
    timed_out = False
    while p.poll() is None:
        if sample_proc:
            try:
                with open(f"/proc/{p.pid}/status", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            peak_kb = max(peak_kb, int(line.split()[1]))
                            break
            except OSError:
                pass
        if time.time() - t0 > timeout:
            timed_out = True
            p.kill()
            break
        time.sleep(0.5)
    out, err = p.communicate()
    return {
        "returncode": None if timed_out else p.returncode,
        "timed_out": timed_out,
        "stdout": out,
        "stderr": err,
        "wall_s": round(time.time() - t0, 2),
        "peak_rss_mib": round(peak_kb / 1024.0, 1) if peak_kb else None,
    }


def tokenize(binp, model, path):
    r = run_cmd([binp, "tokenize", model, path], timeout=120)
    if r["returncode"] != 0:
        raise RuntimeError(f"tokenize failed: {r['stderr'].strip()[-300:]}")
    line = [l for l in r["stdout"].splitlines() if l.strip()][-1]
    return len(json.loads(line))


def write_prompt(tmp, name, text):
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def make_fit_prompt(tmp, binp, model, ctx, n):
    """Largest tokenizer-verified prefix of repeated shared_3072 that fits with room for n."""
    shared = open(SHARED, encoding="utf-8").read()
    base = shared * 9
    base_path = write_prompt(tmp, "base.txt", base)
    base_n = tokenize(binp, model, base_path)
    # For n generations with prompt length np we need np + n - 2 < ctx, i.e. np <= ctx - n + 1.
    # Leave a small margin below the hard boundary.
    limit = ctx - n + 1 - 8
    if base_n > limit:
        # Fall back to truncating the repeated text for smaller ctx values.
        lo, hi = 0, len(base)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            p = write_prompt(tmp, "probe.txt", base[:mid])
            if tokenize(binp, model, p) <= limit:
                best = base[:mid]
                lo = mid + 1
            else:
                hi = mid - 1
        return write_prompt(tmp, "long_fit.txt", best), tokenize(binp, model, write_prompt(tmp, "long_fit.txt", best))
    lo, hi = 0, len(shared)
    while lo <= hi:
        mid = (lo + hi) // 2
        p = write_prompt(tmp, "probe.txt", base + shared[:mid])
        if tokenize(binp, model, p) <= limit:
            lo = mid + 1
        else:
            hi = mid - 1
    text = base + shared[:max(0, hi)]
    path = write_prompt(tmp, "long_fit.txt", text)
    return path, tokenize(binp, model, path)


def make_over_prompt(tmp, binp, model, ctx):
    shared = open(SHARED, encoding="utf-8").read()
    reps = 11
    while True:
        path = write_prompt(tmp, "long_over.txt", shared * reps)
        np = tokenize(binp, model, path)
        if np > ctx:
            return path, np
        reps += 1


def find_llama_server(override):
    cands = [override, os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
             os.path.join(ROOT, "bench/baseline/llama-b13707/llama-server")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def oracle_tokens(model, prompt_path, ctx, n, port, server_override, timeout):
    prompt = open(prompt_path, encoding="utf-8").read()
    server = find_llama_server(server_override)
    if not server:
        raise RuntimeError("llama-server not found; set LLAMA_SERVER or --llama-server")
    cmd = [server, "-m", model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-t", "4", "--no-warmup", "--no-webui"]
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 150
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited {srv.returncode} before ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() > deadline:
                raise RuntimeError("llama-server not ready within 150s")
            time.sleep(0.3)
        body = {
            "prompt": prompt, "n_predict": n, "temperature": 0.0, "top_k": 1,
            "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "repeat_penalty": 1.0,
            "xtc_probability": 0.0, "dry_multiplier": 0.0, "cache_prompt": False,
            "return_tokens": True,
        }
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        return {
            "prompt": os.path.basename(prompt_path),
            "tokens": [int(t) for t in d.get("tokens", [])],
            "content": d.get("content", ""),
            "timings": d.get("timings"),
        }
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
            srv.wait()


def read_eos_ids(model):
    try:
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import check_lfm3_parity as parity
        return parity.read_gguf_eos_ids(model)
    except Exception:
        return set()


def main():
    ap = argparse.ArgumentParser(description="LFM3 long-context stress and boundary checks")
    ap.add_argument("model")
    ap.add_argument("binary")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="only run boundary checks; skip 32K prefill")
    ap.add_argument("--timeout", type=int, default=900, help="timeout for the long prefill run")
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--oracle-json", default=None,
                    help="saved oracle JSON for the long prompt (created if missing)")
    ap.add_argument("--out", default=None, help="write summary JSON here")
    args = ap.parse_args()

    binp = args.binary
    if not (os.path.isfile(binp) and os.access(binp, os.X_OK)):
        sys.exit(f"FAIL: binary not found or not executable: {binp}")
    if args.ctx <= 0 or args.n <= 0:
        sys.exit("FAIL: --ctx and --n must be positive")

    results = {}
    failures = []

    def check(name, cond, detail=""):
        results[name] = {"ok": bool(cond), "detail": detail}
        print(f"{'ok  ' if cond else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory(prefix="lfm3_longctx_") as tmp:
        shared = open(SHARED, encoding="utf-8").read()
        short_path = write_prompt(tmp, "short.txt", shared[:400])

        # 1. --ctx 0 clean failure
        r = run_cmd([binp, "lfm3", args.model, "--file", short_path, "--ctx", "0", "-n", "1", "--json"], timeout=60)
        check("ctx_zero_clean_failure",
              r["returncode"] not in (0, None)
              and ("at least 1 token" in r["stderr"] or "exceeds --ctx 0" in r["stderr"]),
              f"rc={r['returncode']} stderr={r['stderr'].strip()[:160]!r}")

        # 2. prompt > ctx clean failure (must happen before graph allocation)
        over_path, over_n = make_over_prompt(tmp, binp, args.model, args.ctx)
        r = run_cmd([binp, "lfm3", args.model, "--file", over_path, "--ctx", str(args.ctx),
                     "-n", str(args.n), "--json"], timeout=120)
        want_msg = f"prompt of {over_n} tokens exceeds --ctx {args.ctx}"
        check("prompt_over_ctx_clean_failure",
              r["returncode"] not in (0, None) and want_msg in r["stderr"],
              f"prompt_tokens={over_n} rc={r['returncode']} stderr={r['stderr'].strip()[:200]!r}")
        results["over_prompt_tokens"] = over_n

        fit_path, fit_n = make_fit_prompt(tmp, binp, args.model, args.ctx, args.n)
        check("fit_prompt_below_ctx",
              fit_n + args.n - 2 < args.ctx,
              f"prompt_tokens={fit_n} n={args.n} ctx={args.ctx}")
        results["fit_prompt_tokens"] = fit_n

        if not args.quick:
            oracle = None
            if args.oracle_json:
                if os.path.isfile(args.oracle_json):
                    with open(args.oracle_json, encoding="utf-8") as f:
                        oracle = json.load(f)
                    print(f"oracle: reusing saved {args.oracle_json} (llama-server not started)", flush=True)
                else:
                    oracle = oracle_tokens(args.model, fit_path, args.ctx, args.n, args.port,
                                           args.llama_server, timeout=max(args.timeout, 600))
                    tmp_oracle = args.oracle_json + ".tmp"
                    with open(tmp_oracle, "w", encoding="utf-8") as f:
                        json.dump(oracle, f, indent=1)
                        f.write("\n")
                    os.replace(tmp_oracle, args.oracle_json)
                    print(f"oracle: saved {args.oracle_json} (server stopped)", flush=True)

            r = run_cmd([binp, "lfm3", args.model, "--file", fit_path, "--ctx", str(args.ctx),
                         "-n", str(args.n), "--json"], timeout=args.timeout, sample_proc=True)
            ok = r["returncode"] == 0 and not r["timed_out"]
            data = None
            if ok:
                lines = [l for l in r["stdout"].splitlines() if l.strip().startswith("{")]
                if not lines:
                    ok = False
                else:
                    try:
                        data = json.loads(lines[-1])
                    except Exception:
                        ok = False
            detail = (f"rc={r['returncode']} timed_out={r['timed_out']} wall_s={r['wall_s']} "
                      f"peak_rss_mib={r['peak_rss_mib']}")
            if data:
                detail += (f" prompt_tokens={data.get('prompt_tokens')} prefill_ms={data.get('prefill_ms')} "
                           f"decode_ms={data.get('decode_ms')} tokens={data.get('tokens')}")
            if not ok and r["stderr"]:
                detail += f" stderr={r['stderr'].strip()[-200:]!r}"
            check("long_prefill_completes", ok, detail)
            if data:
                pt = data.get("prompt_tokens")
                toks = data.get("tokens")
                prefill_ms = data.get("prefill_ms") or 0
                decode_ms = data.get("decode_ms") or 0
                results["long_run"] = {
                    "prompt_tokens": pt, "tokens": toks,
                    "prefill_ms": prefill_ms, "decode_ms": decode_ms,
                    "wall_s": r["wall_s"], "peak_rss_mib": r["peak_rss_mib"],
                    "prefill_tok_s": round(pt * 1000.0 / prefill_ms, 2) if prefill_ms else None,
                    "decode_tok_s": round(args.n * 1000.0 / decode_ms, 2) if decode_ms else None,
                }
                check("long_prompt_tokens_match",
                      pt == fit_n, f"cli={pt} tokenizer={fit_n}")
                check("long_sane_tokens",
                      isinstance(toks, list) and 1 <= len(toks) <= args.n
                      and all(isinstance(t, int) and t >= 0 for t in toks),
                      f"n_tokens={len(toks) if isinstance(toks, list) else None} want<= {args.n}")
                if oracle is not None:
                    ref = [int(t) for t in oracle.get("tokens", [])]
                    ours = [int(t) for t in toks]
                    eos = read_eos_ids(args.model)
                    kind = "diff"
                    if ours == ref:
                        kind = "exact"
                    elif len(ref) == len(ours) + 1 and ref[:-1] == ours and ref[-1] in eos:
                        kind = "eos"
                    check("long_oracle_match", kind in ("exact", "eos"),
                          f"kind={kind} ours={ours} oracle={ref} oracle_content={oracle.get('content')!r}")
                    results["oracle"] = {"tokens": ref, "content": oracle.get("content"),
                                         "timings": oracle.get("timings"), "kind": kind}

    summary = {"model": args.model, "binary": binp, "ctx": args.ctx, "n": args.n,
               "results": results, "failures": failures}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
            f.write("\n")
    print("LONGCTX", "PASS" if not failures else f"FAIL ({', '.join(failures)})")
    print(json.dumps(summary))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
