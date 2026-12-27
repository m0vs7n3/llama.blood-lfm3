#!/usr/bin/env python3
"""LFM3 greedy parity check against llama-server (or a saved oracle JSON).

Usage (from the repo root):
    check_lfm3_parity.py MODEL [BLOOD_CPP] [--oracle ORACLE_JSON] [--port PORT]
    check_lfm3_parity.py --self-test

The 20 prompts, n=10, and ctx=512 match the earlier LFM3 parity run. For each prompt:
  - llama-server runs greedy on localhost (default port 18090, or LFM3_PARITY_PORT /
    PARITY_PORT; --port overrides both) with temperature=0, top_k=1, top_p=1, min_p=0,
    typical_p=1, repeat_penalty=1, xtc=0, dry=0, and no prompt caching.
  - `blood_cpp lfm3 MODEL --prompt TEXT -n N --ctx CTX --json` runs our greedy path.
  - If --oracle names an existing JSON file, it is reused and no server starts. If it is
    missing, llama-server is started on the chosen port to create it. Without --oracle,
    the reference is generated live and compared.

EOS normalization: LFM3 stops before emitting EOS, while llama-server's returned token list
can include a trailing EOS token. When our tokens are exactly the oracle tokens minus one
final EOS token (EOS IDs read from the model's GGUF metadata or --eos), we report it as an
EOS match and count it as exact only because the content tokens are identical. EOS IDs are
never guessed from unrelated tokens. Any other difference is printed as a DIFF.

Fixture/self-test mode (--self-test, alias --fixture) needs no model weights: it builds a
tiny GGUF header in a temporary file (metadata only, no tensors), checks EOS extraction,
and tests synthetic JSON oracle parsing and EOS normalization. It does not download or fake
model inference; the notes above document that split.

Exit status is 0 only when all prompts match (including EOS-normalized matches).
The last line is `PARITY x/20 exact`.
"""
import argparse
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Hello",
    "The capital of France is",
    "Write a haiku about rain.",
    "def add(a, b):",
    "2 + 2 =",
    "List three prime numbers:",
    "The chemical symbol for gold is",
    "In JSON, return {\"ok\": true}.",
    "Translate 'good morning' to French:",
    "What is the largest planet in the solar system?",
    "A binary search runs in O(",
    "#include <stdio.h>\nint main() {",
    "The quick brown fox jumps over the",
    "Explain why the sky is blue in one sentence:",
    "SQL: SELECT * FROM users WHERE",
    "1, 1, 2, 3, 5, 8,",
    "The boiling point of water at sea level is",
    "Write a bash command to list files:",
    "Rust: fn main() {",
    "If all cats are mammals and some mammals fly, then",
]
N_DEFAULT = 10
CTX_DEFAULT = 512
PORT_DEFAULT = 18090
EOS_KEYS = {
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eos_id",
    "tokenizer.ggml.end_of_text_token_id",
}
GGUF_FIXED_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_UNPACK = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}


def _read_gguf_string(f):
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("truncated GGUF string length")
    n, = struct.unpack("<Q", raw)
    data = f.read(n)
    if len(data) != n:
        raise ValueError("truncated GGUF string")
    return data.decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype, collect):
    """Read one GGUF metadata value; when collect is False, skip it."""
    if vtype in GGUF_FIXED_SIZES:
        size = GGUF_FIXED_SIZES[vtype]
        data = f.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF scalar")
        if not collect:
            return None
        if vtype == 7:
            return bool(data[0])
        return struct.unpack(GGUF_UNPACK[vtype], data)[0]
    if vtype == 8:
        if collect:
            return _read_gguf_string(f)
        n, = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
        return None
    if vtype == 9:
        header = f.read(12)
        if len(header) != 12:
            raise ValueError("truncated GGUF array header")
        etype, count = struct.unpack("<IQ", header)
        if collect:
            return [_read_gguf_value(f, etype, True) for _ in range(count)]
        if etype in GGUF_FIXED_SIZES:
            f.seek(GGUF_FIXED_SIZES[etype] * count, 1)
        elif etype == 8:
            for _ in range(count):
                n, = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
        else:
            for _ in range(count):
                _read_gguf_value(f, etype, False)
        return None
    raise ValueError(f"unknown GGUF metadata type {vtype}")


def read_gguf_eos_ids(path):
    """Read tokenizer EOS IDs from a GGUF header without reading tensor data."""
    eos = set()
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")
        f.read(8)  # tensor count; metadata follows
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("truncated GGUF header")
        n_kv, = struct.unpack("<Q", raw)
        for _ in range(n_kv):
            key = _read_gguf_string(f)
            vtype, = struct.unpack("<I", f.read(4))
            want = key in EOS_KEYS or key.endswith(".eos_token_id") or key.endswith(".eot_token_id")
            val = _read_gguf_value(f, vtype, want)
            if not want:
                continue
            vals = val if isinstance(val, list) else [val]
            for v in vals:
                if isinstance(v, int) and not isinstance(v, bool):
                    eos.add(v)
    return eos


def classify_tokens(ours, oracle, eos_ids):
    """Return (kind, index, detail) for one token sequence comparison.

    kind is "exact" (identical), "eos" (oracle has only one extra trailing EOS token and
    all content tokens match), or "diff" (anything else).
    """
    if ours == oracle:
        return "exact", None, "tokens match"
    if len(oracle) == len(ours) + 1 and oracle[:-1] == ours and oracle[-1] in eos_ids:
        return "eos", None, f"oracle has only extra trailing EOS token {oracle[-1]}"
    limit = min(len(ours), len(oracle))
    idx = next((i for i in range(limit) if ours[i] != oracle[i]), None)
    if idx is None:
        detail = f"length differs: oracle {len(oracle)}, ours {len(ours)}"
        idx = limit
    else:
        detail = f"first diff at token {idx}: oracle {oracle[idx]}, ours {ours[idx]}"
    return "diff", idx, detail


def validate_oracle_entries(data):
    if not isinstance(data, list):
        raise ValueError("oracle JSON must be a list")
    entries = []
    for i, e in enumerate(data):
        if not isinstance(e, dict):
            raise ValueError(f"oracle entry {i} is not an object")
        prompt = e.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError(f"oracle entry {i} has no string prompt")
        toks = e.get("tokens")
        if not isinstance(toks, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
            raise ValueError(f"oracle entry {i} has invalid tokens")
        entries.append({
            "prompt": prompt,
            "tokens": [int(t) for t in toks],
            "content": e.get("content", "") if isinstance(e.get("content", ""), str) else "",
        })
    return entries


def align_oracle(entries, prompts):
    """Map saved oracle entries onto prompts in the requested order."""
    by_prompt = {}
    for e in entries:
        if e["prompt"] in by_prompt:
            raise ValueError(f"oracle has duplicate prompt {e['prompt']!r}")
        by_prompt[e["prompt"]] = e
    missing = [p for p in prompts if p not in by_prompt]
    if missing:
        raise ValueError(f"oracle is missing {len(missing)} prompt(s), first: {missing[0]!r}")
    return [by_prompt[p] for p in prompts]


def load_oracle(path, prompts):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return align_oracle(validate_oracle_entries(data), prompts)


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def find_llama_server(override=None):
    candidates = [override, os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
                  "bench/baseline/llama-b13707/llama-server"]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise RuntimeError("llama-server not found; set LLAMA_SERVER=/path/to/llama-server")


def post_json(port, path, body, timeout=120):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as ex:
        detail = ex.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"llama-server {path} HTTP {ex.code}: {detail}") from ex


def generate_oracle(model, port, n, ctx, server_override=None):
    """Start llama-server on localhost:port and collect greedy tokens for PROMPTS."""
    server = find_llama_server(server_override)
    if port_in_use(port):
        raise RuntimeError(f"port {port} is already in use; stop that server or set LFM3_PARITY_PORT / --port")
    cmd = [server, "-m", model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(max(ctx, 512)), "-t", "4", "--no-warmup", "--no-webui"]
    print(f"oracle: starting llama-server on 127.0.0.1:{port} ({os.path.basename(model)})")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 120
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited {proc.returncode} before becoming ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() > deadline:
                raise RuntimeError(f"llama-server did not become ready on port {port} within 120s")
            time.sleep(0.2)
        entries = []
        for prompt in PROMPTS:
            body = {
                "prompt": prompt,
                "n_predict": n,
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
            }
            d = post_json(port, "/completion", body)
            toks = d.get("tokens")
            if not isinstance(toks, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
                raise RuntimeError(f"llama-server returned invalid tokens for {prompt!r}: {toks!r}")
            entries.append({
                "prompt": prompt,
                "tokens": [int(t) for t in toks],
                "content": d.get("content", "") if isinstance(d.get("content", ""), str) else "",
            })
        return entries
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def save_oracle(path, entries):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def run_ours(binp, model, prompt, n, ctx, timeout):
    cmd = [binp, "lfm3", model, "--prompt", prompt, "-n", str(n), "--ctx", str(ctx), "--json"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"lfm3 exited {r.returncode}: {r.stderr.strip()[-400:]}")
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if not lines:
        raise RuntimeError("lfm3 --json printed nothing")
    try:
        data = json.loads(lines[-1])
    except json.JSONDecodeError as ex:
        raise RuntimeError(f"lfm3 --json printed invalid JSON: {lines[-1][:300]}") from ex
    toks = data.get("tokens")
    if not isinstance(toks, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
        raise RuntimeError(f"lfm3 --json returned invalid tokens: {toks!r}")
    return [int(t) for t in toks]


def _tiny_gguf(path, eos_id=124900):
    """Write metadata-only GGUF header with a string array to exercise skipping."""
    def s(x):
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    toks = ["a", "<eos>", "b"]
    parts = [
        b"GGUF", struct.pack("<I", 3), struct.pack("<Q", 0), struct.pack("<Q", 4),
        s("general.architecture"), struct.pack("<I", 8), s("lfm3"),
        s("tokenizer.ggml.eos_token_id"), struct.pack("<I", 4), struct.pack("<I", eos_id),
        s("tokenizer.ggml.tokens"), struct.pack("<I", 9),
        struct.pack("<I", 8) + struct.pack("<Q", len(toks)) + b"".join(s(t) for t in toks),
        s("tokenizer.ggml.add_eos_token"), struct.pack("<I", 7), b"\x01",
    ]
    with open(path, "wb") as f:
        f.write(b"".join(parts))


def self_test():
    checks = []

    def check(name, cond, detail=""):
        ok = bool(cond)
        checks.append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))

    eos = {124900}
    check("exact tokens", classify_tokens([1, 2, 3], [1, 2, 3], eos)[0] == "exact")
    check("trailing EOS normalized", classify_tokens([1, 2, 3], [1, 2, 3, 124900], eos)[0] == "eos")
    check("non-EOS extra token is diff", classify_tokens([1, 2, 3], [1, 2, 3, 7], eos)[0] == "diff")
    check("content mismatch before EOS is diff", classify_tokens([1, 2, 4], [1, 2, 3, 124900], eos)[0] == "diff")
    check("EOS in middle is diff", classify_tokens([1, 2, 3], [1, 124900, 3], eos)[0] == "diff")
    check("two extra tokens is diff", classify_tokens([1, 2], [1, 2, 124900, 124900], eos)[0] == "diff")
    check("ours longer is diff", classify_tokens([1, 2, 3], [1, 2], eos)[0] == "diff")

    with tempfile.TemporaryDirectory() as tmp:
        gguf = os.path.join(tmp, "tiny.gguf")
        _tiny_gguf(gguf, 124900)
        try:
            got_eos = read_gguf_eos_ids(gguf)
        except Exception as ex:
            got_eos = f"error: {ex}"
        check("tiny GGUF EOS extraction", got_eos == {124900}, repr(got_eos))

        oracle_path = os.path.join(tmp, "oracle.json")
        raw = [
            {"prompt": "second", "tokens": [4, 5, 124900], "content": "x"},
            {"prompt": "first", "tokens": [1, 2, 3]},
            {"prompt": "extra", "tokens": [9]},
        ]
        with open(oracle_path, "w", encoding="utf-8") as f:
            json.dump(raw, f)
        try:
            with open(oracle_path, encoding="utf-8") as f:
                raw_oracle = json.load(f)
            aligned = align_oracle(validate_oracle_entries(raw_oracle), ["first", "second"])
            aligned_ok = [e["tokens"] for e in aligned] == [[1, 2, 3], [4, 5, 124900]]
        except Exception as ex:
            aligned_ok, aligned = False, str(ex)
        check("JSON oracle parsing and prompt alignment", aligned_ok, repr(aligned))

        malformed_ok = False
        try:
            validate_oracle_entries([{"prompt": "p", "tokens": [1, True]}])
        except ValueError:
            malformed_ok = True
        check("malformed oracle token rejected", malformed_ok)

        missing_ok = False
        try:
            align_oracle(validate_oracle_entries([{"prompt": "only", "tokens": [1]}]), ["only", "missing"])
        except ValueError:
            missing_ok = True
        check("missing oracle prompt rejected", missing_ok)

    passed = all(checks)
    print(f"LFM3 PARITY SELFTEST {'PASS' if passed else 'FAIL'} ({sum(checks)}/{len(checks)})")
    return 0 if passed else 1


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="LFM3 greedy parity check against llama-server or a saved oracle JSON.",
        epilog="Port: --port, else env LFM3_PARITY_PORT / PARITY_PORT, else 18090. "
               "Use --self-test for weightless fixture tests.",
    )
    p.add_argument("model", nargs="?", help="LFM3 GGUF model path")
    p.add_argument("binary", nargs="?", help="blood_cpp / bcpp binary (default: ./bcpp then ./blood_cpp)")
    p.add_argument("--bin", dest="bin_opt", help="blood_cpp / bcpp binary path")
    p.add_argument("--oracle", help="saved oracle JSON path; reused if present, created if missing")
    p.add_argument("--port", type=int, default=None, help=f"llama-server localhost port (default {PORT_DEFAULT})")
    p.add_argument("--n", type=int, default=N_DEFAULT, help=f"tokens to generate (default {N_DEFAULT})")
    p.add_argument("--ctx", type=int, default=CTX_DEFAULT, help=f"context length (default {CTX_DEFAULT})")
    p.add_argument("--eos", default=None, help="comma-separated EOS token IDs (default: from GGUF metadata)")
    p.add_argument("--llama-server", default=None, help="path to llama-server (default: LLAMA_SERVER or PATH)")
    p.add_argument("--timeout", type=int, default=600, help="per-prompt lfm3 timeout in seconds (default 600)")
    p.add_argument("--self-test", "--fixture", dest="self_test", action="store_true",
                   help="run weightless GGUF/oracle/EOS fixture tests and exit")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return self_test()
    if not args.model:
        print("FAIL: MODEL is required unless --self-test is used", file=sys.stderr)
        return 2
    if not os.path.isfile(args.model):
        print(f"FAIL: model not found: {args.model}", file=sys.stderr)
        return 1
    binp = args.bin_opt or args.binary
    if not binp:
        binp = "./bcpp" if os.path.exists("./bcpp") else "./blood_cpp"
    if not (os.path.isfile(binp) and os.access(binp, os.X_OK)):
        print(f"FAIL: binary not found or not executable: {binp}", file=sys.stderr)
        return 1
    if args.n <= 0 or args.ctx <= 0:
        print("FAIL: --n and --ctx must be positive", file=sys.stderr)
        return 2

    eos_ids = set()
    if args.eos:
        try:
            eos_ids = {int(x) for x in args.eos.replace(",", " ").split()}
        except ValueError:
            print(f"FAIL: --eos wants comma-separated token IDs, got {args.eos!r}", file=sys.stderr)
            return 2
    else:
        try:
            eos_ids = read_gguf_eos_ids(args.model)
        except Exception as ex:
            print(f"warning: could not read EOS IDs from {args.model}: {ex}; trailing-EOS normalization disabled")
        if eos_ids:
            print(f"EOS ids from GGUF metadata: {sorted(eos_ids)}")

    port = args.port
    if port is None:
        env_port = os.environ.get("LFM3_PARITY_PORT") or os.environ.get("PARITY_PORT")
        try:
            port = int(env_port) if env_port else PORT_DEFAULT
        except ValueError:
            print(f"FAIL: invalid port in environment: {env_port!r}", file=sys.stderr)
            return 2
    if not (1 <= port <= 65535):
        print(f"FAIL: invalid port {port}", file=sys.stderr)
        return 2

    try:
        if args.oracle and os.path.isfile(args.oracle):
            entries = load_oracle(args.oracle, PROMPTS)
            print(f"oracle: reusing saved {args.oracle} (llama-server not started)")
        elif args.oracle:
            entries = generate_oracle(args.model, port, args.n, args.ctx, args.llama_server)
            save_oracle(args.oracle, entries)
            print(f"oracle: saved {args.oracle}")
            entries = align_oracle(validate_oracle_entries(entries), PROMPTS)
        else:
            entries = generate_oracle(args.model, port, args.n, args.ctx, args.llama_server)
            entries = align_oracle(validate_oracle_entries(entries), PROMPTS)
            print(f"oracle: generated live on 127.0.0.1:{port} (server stopped)")
    except Exception as ex:
        print(f"FAIL: {ex}", file=sys.stderr)
        return 1

    exact = eos_matches = 0
    total = len(entries)
    for k, entry in enumerate(entries):
        prompt, ref = entry["prompt"], entry["tokens"]
        try:
            ours = run_ours(binp, args.model, prompt, args.n, args.ctx, args.timeout)
        except Exception as ex:
            print(f"ERR   prompt {k} {prompt!r}: {ex}")
            continue
        kind, idx, detail = classify_tokens(ours, ref, eos_ids)
        if kind == "exact":
            exact += 1
            print(f"ok    prompt {k}: {len(ours)} tokens match")
        elif kind == "eos":
            exact += 1
            eos_matches += 1
            print(f"EOS   prompt {k}: {detail}; content tokens match ({len(ours)}/{len(ours)}); counted as exact")
        else:
            print(f"DIFF  prompt {k}: {detail}")
            print(f"      prompt: {prompt!r}")
            print(f"      oracle ({len(ref)}): {ref}")
            print(f"      ours   ({len(ours)}): {ours}")

    if eos_matches:
        print(f"note: {eos_matches} match(es) ignored one trailing oracle EOS token because our system stops before EOS; "
              "they count as exact only when every content token is identical")
    print(f"PARITY {exact}/{total} exact")
    return 0 if exact == total else 1


if __name__ == "__main__":
    sys.exit(main())
