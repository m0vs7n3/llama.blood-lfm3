#!/usr/bin/env python3
"""LFM3 chat / tool-call golden checks against llama.cpp (Cyber defaults embedded).

Usage (from the repo root, wrapped in the shared GPU flock when needed):
    tests/check_lfm3_chat_oracle.py MODEL BINARY [--oracle-json FILE] [--live]
        [--port 18094] [--llama-server PATH] [--timeout 180]

Default: runs `bcpp lfm3 MODEL --chat --prompt ... -n N --ctx 512 --json` with greedy
overrides (`--temp 0 --repeat-penalty 1`) for two cases:
  (a) plain chat prompt, 24 tokens
  (b) tool definition (get_weather) + prompt expecting a tool call, 96 tokens
and compares against a small embedded llama-server (llama.cpp) oracle for Cyber:
  - prompt_ids equal llama-server /apply-template + /tokenize tokens
  - generated token ids equal llama-server /completion greedy tokens, allowing the
    oracle's extra trailing EOS token (read from GGUF metadata)
  - plain chat parses to thinking only, no tool calls; tool case parses to a
    get_weather{"city":"Paris"} call with matching pre-</think> thinking text.

--live starts llama-server on 127.0.0.1:PORT (default 18094), records the oracle
(apply-template, tokenize, greedy /completion with prompts rendered by the model's
chat template), STOPS the server, then invokes bcpp. --oracle-json FILE loads a saved
oracle if present, or creates it from a live server if missing. The embedded oracle is
small (token id arrays and short text only) and needs no server.

Exit status is 0 only when every check passes. Last line is `CHAT_ORACLE PASS` or FAIL.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT_DEFAULT = 18094

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        },
    }
]

CASES = {
    "plain": {
        "messages": [{"role": "user", "content": "What is 2+2? Answer briefly."}],
        "tools": None,
        "n": 24,
        "ctx": 512,
        "expect_tool_calls": [],
    },
    "tools": {
        "messages": [{"role": "user",
                      "content": "What is the weather in Paris? Use the weather tool."}],
        "tools": TOOLS,
        "n": 96,
        "ctx": 512,
        "expect_tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
    },
}

# Small Cyber oracle produced by llama-server (build 5f85959) via /apply-template,
# /tokenize(add_special=false, parse_special=true), and greedy /completion
# (temperature=0, top_k=1, top_p=1, min_p=0, typical_p=1, repeat_penalty=1,
# xtc=0, dry=0, cache_prompt=false, return_tokens=true).
EMBEDDED_ORACLE = {
    "plain": {
        "prompt_tokens": [124894, 124899, 5922, 207, 2992, 355, 229, 26, 19, 26, 39, 41774,
                          21422, 22, 124900, 207, 124899, 63514, 207, 124901],
        "tokens": [25, 22, 229, 7575, 116681, 278, 29649, 28027, 440, 4695, 355, 13564,
                   374, 278, 9632, 302, 229, 26, 309, 229, 26, 7586, 2992, 355],
        "content": '1.  **Analyze the Request:** The user is asking for the sum of 2 and 2 ("What is',
    },
    "tools": {
        "prompt_tokens": [124894, 124899, 23630, 207, 125017, 207, 38184, 2554, 6380, 496,
                          1265, 71, 51492, 1377, 496, 19021, 6380, 496, 4997, 278, 2334,
                          7420, 374, 267, 3270, 1377, 496, 29701, 6380, 36579, 5882, 6380,
                          496, 7022, 1377, 496, 38805, 6380, 36579, 47749, 6380, 36579,
                          5882, 6380, 496, 3987, 1377, 496, 19021, 6380, 496, 34101, 1653,
                          87961, 496, 34503, 6380, 34564, 47749, 13328, 10703, 125018,
                          124900, 207, 124899, 5922, 207, 2992, 355, 278, 7420, 296, 4741,
                          39, 7645, 278, 7420, 6189, 22, 124900, 207, 124899, 63514, 207,
                          124901],
        "tokens": [207, 49, 687, 1016, 278, 1172, 71, 51492, 1446, 310, 1500, 729, 278,
                   2334, 7420, 296, 4741, 318, 124902, 207, 125019, 207, 125021, 1265, 71,
                   51492, 703, 125023, 47749, 703, 41176, 207, 125024, 207, 125022, 207,
                   125020, 124900],
        "content": ("\nI will use the get_weather function to find out the current weather in Paris."
                    "\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\n"
                    "Paris\n</parameter>\n</function>\n</tool_call>"),
    },
}


def env_with_libs():
    env = os.environ.copy()
    return env


def find_llama_server(override):
    cands = [override, os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
             os.path.join(ROOT, "bench/baseline/llama-b13707/llama-server")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def post_json(port, path, body, timeout=180):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def generate_live_oracle(model, port, server_override, timeout):
    server = find_llama_server(server_override)
    if not server:
        raise RuntimeError("llama-server not found; set LLAMA_SERVER or --llama-server")
    cmd = [server, "-m", model, "--host", "127.0.0.1", "--port", str(port),
           "-c", "2048", "-t", "4", "--no-warmup", "--no-webui"]
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = {}
    try:
        deadline = time.time() + 120
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited {srv.returncode} before becoming ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() > deadline:
                raise RuntimeError(f"llama-server not ready on port {port} within 120s")
            time.sleep(0.3)
        for name, case in CASES.items():
            body = {"messages": case["messages"]}
            if case["tools"] is not None:
                body["tools"] = case["tools"]
            rendered = post_json(port, "/apply-template", body)["prompt"]
            toks = post_json(port, "/tokenize",
                             {"content": rendered, "add_special": False, "parse_special": True})["tokens"]
            comp = post_json(port, "/completion", {
                "prompt": rendered,
                "n_predict": case["n"],
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "min_p": 0.0,
                "typical_p": 1.0,
                "repeat_penalty": 1.0,
                "xtc_probability": 0.0,
                "dry_multiplier": 0.0,
                "cache_prompt": False,
                "return_tokens": True,
            }, timeout=timeout)
            gen = comp.get("tokens")
            if not isinstance(gen, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in gen):
                raise RuntimeError(f"llama-server returned invalid tokens for {name}: {gen!r}")
            out[name] = {
                "prompt_tokens": [int(t) for t in toks],
                "tokens": [int(t) for t in gen],
                "content": comp.get("content", ""),
            }
        return out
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


def run_ours(binp, model, case, tmp, timeout):
    tools_path = None
    cmd = [binp, "lfm3", model, "--chat", "--prompt", case["messages"][0]["content"],
           "-n", str(case["n"]), "--ctx", str(case["ctx"]), "--json",
           "--temp", "0", "--repeat-penalty", "1"]
    if case["tools"] is not None:
        tools_path = os.path.join(tmp, "tools.json")
        with open(tools_path, "w", encoding="utf-8") as f:
            json.dump(case["tools"], f)
        cmd += ["--tools", tools_path]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, env=env_with_libs())
    if r.returncode != 0:
        raise RuntimeError(f"bcpp exited {r.returncode}: {r.stderr.strip()[-400:]}")
    lines = [l for l in r.stdout.splitlines() if l.strip().startswith("{")]
    if not lines:
        raise RuntimeError("bcpp --json printed no JSON line")
    return json.loads(lines[-1])


def main():
    ap = argparse.ArgumentParser(description="LFM3 chat/tool golden oracle check (Cyber)")
    ap.add_argument("model")
    ap.add_argument("binary")
    ap.add_argument("--oracle-json", default=None,
                    help="saved oracle JSON path; reused if present, created live if missing")
    ap.add_argument("--live", action="store_true", help="always generate a fresh live oracle")
    ap.add_argument("--port", type=int, default=PORT_DEFAULT)
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        sys.exit(f"FAIL: model not found: {args.model}")
    if not (os.path.isfile(args.binary) and os.access(args.binary, os.X_OK)):
        sys.exit(f"FAIL: binary not found or not executable: {args.binary}")

    oracle = None
    if args.oracle_json and os.path.isfile(args.oracle_json) and not args.live:
        with open(args.oracle_json, encoding="utf-8") as f:
            oracle = json.load(f)
        print(f"oracle: reusing saved {args.oracle_json} (llama-server not started)")
    elif args.live or args.oracle_json:
        try:
            oracle = generate_live_oracle(args.model, args.port, args.llama_server, args.timeout)
        except Exception as ex:
            sys.exit(f"FAIL: could not generate live oracle: {ex}")
        print(f"oracle: generated live on 127.0.0.1:{args.port} (server stopped before bcpp)")
        if args.oracle_json:
            tmp = args.oracle_json + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(oracle, f, indent=1)
                f.write("\n")
            os.replace(tmp, args.oracle_json)
            print(f"oracle: saved {args.oracle_json}")
    else:
        mon = os.path.basename(args.model).lower()
        if "cyber" not in mon:
            sys.exit("FAIL: embedded oracle is for Cyber; pass --oracle-json FILE or --live for other models")
        oracle = EMBEDDED_ORACLE
        print("oracle: using embedded Cyber llama-server golden")

    eos_ids = read_eos_ids(args.model)
    if eos_ids:
        print(f"EOS ids from GGUF metadata: {sorted(eos_ids)}")

    failures = []
    with tempfile.TemporaryDirectory(prefix="lfm3_chat_oracle_") as tmp:
        for name, case in CASES.items():
            if name not in oracle:
                print(f"FAIL {name}: oracle has no entry")
                failures.append(name)
                continue
            ref = oracle[name]
            try:
                ours = run_ours(args.binary, args.model, case, tmp, args.timeout)
            except Exception as ex:
                print(f"FAIL {name}: {ex}")
                failures.append(name)
                continue

            ok = True
            # 1. prompt tokenization
            if ours.get("prompt_ids") != ref.get("prompt_tokens"):
                ok = False
                got, want = ours.get("prompt_ids", []), ref.get("prompt_tokens", [])
                idx = next((i for i in range(min(len(got), len(want))) if got[i] != want[i]),
                           min(len(got), len(want)))
                print(f"FAIL {name} prompt_ids first diff at {idx}: ours {got[idx:idx + 5]} "
                      f"oracle {want[idx:idx + 5]} (lens {len(got)}/{len(want)})")
            else:
                print(f"ok   {name}: prompt_ids match ({len(ref['prompt_tokens'])} tokens)")

            # 2. generated tokens (EOS normalized)
            got_toks = [int(t) for t in ours.get("tokens", [])]
            want_toks = [int(t) for t in ref.get("tokens", [])]
            kind = "diff"
            if got_toks == want_toks:
                kind = "exact"
            elif len(want_toks) == len(got_toks) + 1 and want_toks[:-1] == got_toks \
                    and want_toks[-1] in eos_ids:
                kind = "eos"
            if kind == "diff":
                ok = False
                idx = next((i for i in range(min(len(got_toks), len(want_toks)))
                            if got_toks[i] != want_toks[i]), min(len(got_toks), len(want_toks)))
                print(f"FAIL {name} tokens diff at {idx}: ours {got_toks[idx:idx + 6]} "
                      f"oracle {want_toks[idx:idx + 6]} (lens {len(got_toks)}/{len(want_toks)})")
            elif kind == "eos":
                print(f"ok   {name}: {len(got_toks)} tokens match oracle minus trailing EOS {want_toks[-1]}")
            else:
                print(f"ok   {name}: {len(got_toks)} tokens match oracle exactly")

            # 3. parsed reply checks
            got_calls = ours.get("tool_calls", [])
            if got_calls != case["expect_tool_calls"]:
                ok = False
                print(f"FAIL {name} tool_calls: got {got_calls}, want {case['expect_tool_calls']}")
            else:
                print(f"ok   {name}: tool_calls {got_calls}")
            raw = ref.get("content", "")
            if name == "plain":
                text = (ours.get("thinking", "") + ours.get("content", ""))
                if ours.get("content", "") != "" or not text or text != raw:
                    ok = False
                    print(f"FAIL {name} content: thinking={ours.get('thinking')!r} "
                          f"content={ours.get('content')!r} oracle={raw!r}")
                else:
                    print(f"ok   {name}: thinking text matches oracle ({len(text)} chars)")
            elif "</think>" in raw:
                want_think = raw.split("</think>")[0].strip()
                if ours.get("thinking", "").strip() != want_think:
                    ok = False
                    print(f"FAIL {name} thinking: ours={ours.get('thinking')!r} oracle={want_think!r}")
                else:
                    print(f"ok   {name}: thinking matches oracle pre-</think> text")
            if not ok:
                failures.append(name)

    print("CHAT_ORACLE", "PASS" if not failures else f"FAIL ({', '.join(failures)})")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
