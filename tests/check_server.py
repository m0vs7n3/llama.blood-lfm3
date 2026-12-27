"""llama-blood-server end to end. Usage (from the repo root):

    uv run --no-project --python 3.13 --with-requirements tests/requirements_server.txt \\
        python tests/check_server.py MODEL TOOL_MODEL SPEED_MODEL

MODEL is a Llama 3 file, TOOL_MODEL a Qwen3 file. The clients are the official `openai` and
`anthropic` packages, plus raw sockets for requests those packages cannot send.

 1. Greedy replies of both APIs, streaming and not, equal `blood_cpp generate --chat`.
 2. Eight streams at once with one system prompt, two of them identical, equal their solo runs. A
    difference passes only under the frozen tie rule (tests/check_greedy.py), judged by llama-server,
    for at most 1 stream in 8. No stream waits for another to finish.
 3. Prompts with tools have as many tokens as llama-server b13707's own template gives, and a tool
    call makes the round trip in both APIs.
 4. A request that must wait gets its reply after more than 64 silent steps.
 5. A request joins a running group. When its client leaves, its row is free within one step, and
    the others go on.
 6. Bad requests get their status, and `/health` answers after each. The only listener is 127.0.0.1.
 7. 200 short requests leave resident memory flat.
 8. Speed for one stream and for eight, printed and not gated: other work on the GPU moves it.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

import anthropic
import openai

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_parity_v2 import TIE_GAP, free_port, post, start_server, top2  # noqa: E402

SYSTEM = "You are a careful assistant for a small team of programmers. Answer in plain words, and keep to the question. " * 6
ASKS = ["Name three rivers.", "Count from one to thirty in words.", "Count from one to thirty in words.", "Why is the sky blue?",
        "Write a short poem about rain.", "Explain what a hash map is.", "List five animals and one fact about each.", "What is a prime number?"]
N = 64
OK_ORIGIN = "http://ok.test"
WEATHER = {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}

bad = 0


def report(ok, text):
    global bad
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {text}", flush=True)


class Server:
    def __init__(self, model, *extra):
        self.proc = subprocess.Popen(["./llama-blood-server", model, "--port", "0", "--allow-origin", OK_ORIGIN, *extra], stderr=subprocess.PIPE, text=True)
        self.log = []
        for line in self.proc.stderr:
            self.log.append(line)
            m = re.search(r"listening on http://127\.0\.0\.1:(\d+)", line)
            if m:
                self.port = int(m[1])
                break
        else:
            raise RuntimeError(f"server did not start: {''.join(self.log)}")
        threading.Thread(target=lambda: self.log.extend(self.proc.stderr), daemon=True).start()
        self.model = os.path.basename(model).removesuffix(".gguf")
        self.oa = openai.OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1", api_key="none", max_retries=0, timeout=120)
        self.an = anthropic.Anthropic(base_url=f"http://127.0.0.1:{self.port}", api_key="none", max_retries=0, timeout=120)

    def raw(self, method, path, body=None, headers=None, host=None):
        """(status, headers, body) with full control over the headers."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.putrequest(method, path, skip_host=True)
            if host != "":
                c.putheader("Host", host or f"127.0.0.1:{self.port}")
            head = {"Content-Type": "application/json"} if body is not None else {}
            for k, v in (head | (headers or {})).items():
                if v is not None:
                    c.putheader(k, v)
            if body is not None:
                c.putheader("Content-Length", str(len(body)))
            c.endheaders()
            if body is not None:
                try:
                    c.send(body)
                except OSError:
                    pass  # refused before the whole body was read
            r = c.getresponse()
            return r.status, r.headers, r.read()
        finally:
            c.close()

    def health(self):
        s, _, b = self.raw("GET", "/health")
        h = json.loads(b)
        if s != 200 or h["status"] != "ok":
            raise RuntimeError(f"/health: {s} {b}")
        return h

    def until_active(self, n):
        """Waits for `n` running requests, and returns that /health reply."""
        end = time.monotonic() + 20
        while (h := self.health())["active"] != n:
            if time.monotonic() > end:
                raise RuntimeError(f"never saw {n} active requests: {h}")
            time.sleep(0.005)
        return h

    def rss(self):
        return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(self.proc.pid)]))

    def close(self):
        self.proc.send_signal(signal.SIGINT)
        try:
            return self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return "no exit after SIGINT"


def chat(ask, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": ask}]


def oa_stream(srv, msgs, n=N, **kw):
    """Text, finish reason, usage, and the arrival time of each text chunk."""
    text, why, usage, times = "", None, None, []
    for c in srv.oa.chat.completions.create(model="any", messages=msgs, max_tokens=n, temperature=0, stream=True,
                                            stream_options={"include_usage": True}, **kw):
        usage = c.usage or usage
        for ch in c.choices:
            why = ch.finish_reason or why
            if ch.delta.content:
                text += ch.delta.content
                times.append(time.monotonic())
    return text, why, usage, times


def cli(model, ask, system=SYSTEM, n=N, as_json=False):
    r = subprocess.run(["./blood_cpp", "generate", model, "--chat", "--temp", "0", "-n", str(n), "--system", system, "--prompt", ask]
                       + (["--json"] if as_json else []), capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise RuntimeError(r.stderr[-300:])
    return (json.loads(r.stdout.splitlines()[-1]), "") if as_json else (r.stdout[:-1], r.stderr)


def check_text(srv, model):
    ask = ASKS[1]
    want, _ = cli(model, ask)
    oa = srv.oa.chat.completions.create(model="any", messages=chat(ask), max_tokens=N, temperature=0)
    st, why, usage, _ = oa_stream(srv, chat(ask))
    args = dict(model="any", system=SYSTEM, messages=[{"role": "user", "content": ask}], max_tokens=N, extra_body={"temperature": 0})
    an = srv.an.messages.create(**args)
    with srv.an.messages.stream(**args) as s:
        an_text = "".join(s.text_stream)
        final = s.get_final_message()
    got = {"openai": oa.choices[0].message.content, "openai stream": st, "anthropic": an.content[0].text, "anthropic stream": an_text}
    for name, text in got.items():
        report(text == want, f"{name}: greedy text equals the CLI" + ("" if text == want else f": {text!r}, CLI {want!r}"))
    report((oa.choices[0].finish_reason, why, an.stop_reason, final.stop_reason) == ("length", "length", "max_tokens", "max_tokens"), "a cut reply says so")
    count = srv.an.messages.count_tokens(model="any", system=SYSTEM, messages=args["messages"]).input_tokens
    report(count == an.usage.input_tokens == final.usage.input_tokens == oa.usage.prompt_tokens == usage.prompt_tokens and usage.completion_tokens == N,
           f"token counts agree: {count} in, {usage.completion_tokens} out")
    end = srv.oa.chat.completions.create(model="any", messages=chat("Say hi."), temperature=0)
    report(end.choices[0].finish_reason == "stop", "a finished reply says so")
    # "Three, Four" spans several tokens.
    stop = want[len(want) // 2:len(want) // 2 + 12]
    cut = want[:want.index(stop)]
    st, why, _, _ = oa_stream(srv, chat(ask), stop=["never this", stop])
    an = srv.an.messages.create(**args, stop_sequences=[stop])
    report(st == cut and why == "stop", f"openai stops before {stop!r}")
    report(an.content[0].text == cut and an.stop_reason == "stop_sequence" and an.stop_sequence == stop, f"anthropic stops before {stop!r}")
    a, b = (srv.oa.chat.completions.create(model="any", messages=chat(ask), max_tokens=24, seed=5).choices[0].message.content for _ in range(2))
    report(a == b, "sampling with one seed repeats")
    parts = srv.oa.chat.completions.create(model="any", messages=[{"role": "user", "content": [{"type": "text", "text": ask}]}], max_tokens=4)
    report(bool(parts.choices[0].message.content), "content may be a list of text parts")
    report(srv.oa.models.list().data[0].id == srv.model, "/v1/models lists the model")


def judge(model, ask, text):
    """True when `text` leaves the CLI's greedy tokens at a tie."""
    j, _ = cli(model, ask, as_json=True)
    port = free_port()
    ref = start_server(model, port)
    try:
        def words(ids):
            return post(port, "/detokenize", {"tokens": ids})["content"]
        i = next(k for k in range(len(j["tokens"])) if not text.startswith(words(j["tokens"][:k + 1]).rstrip("\ufffd")))
        r = post(port, "/completion", {"prompt": j["prompt_ids"] + j["tokens"][:i], "n_predict": 1, "temperature": 0, "n_probs": 10, "cache_prompt": False})
        best = top2(r["completion_probabilities"][0])
        print(f"    difference at token {i}, server top2 {best}")
        ids = [b[0] for b in best]
        other = [t for t in ids if t != j["tokens"][i]]
        return (len(best) == 2 and len(other) == 1 and best[0][1] - best[1][1] < TIE_GAP
                and text.startswith(words(j["tokens"][:i] + other).rstrip("\ufffd")))
    finally:
        ref.terminate()
        ref.wait()


def together(jobs):
    """Runs the functions at once and returns their results. An error in one is raised here."""
    out, gate = [None] * len(jobs), threading.Barrier(len(jobs))

    def go(i):
        gate.wait()
        try:
            out[i] = jobs[i]()
        except Exception as ex:
            out[i] = ex
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for o in out:
        if isinstance(o, Exception):
            raise o
    return out


def check_batch(srv, model):
    solo = [oa_stream(srv, chat(a))[0] for a in ASKS]
    got = together([lambda a=a: oa_stream(srv, chat(a)) for a in ASKS])
    ties = 0
    for a, want, (text, *_ ) in zip(ASKS, solo, got, strict=True):
        if text != want:
            tie = judge(model, a, text)
            ties += tie
            report(tie, f"batched {a!r} differs from solo" + (" at a tie" if tie else f": {text!r}, solo {want!r}"))
    report(ties <= 1, f"8 streams at once: {len(ASKS) - ties} equal solo, {ties} by tie")
    report(got[1][0] == got[2][0], "two identical prompts in one batch give one text")
    firsts, lasts = [g[3][0] for g in got], [g[3][-1] for g in got]
    report(max(firsts) < min(lasts), f"every stream starts before any ends (first text within {max(firsts) - min(firsts):.2f} s)")
    same = together([lambda: oa_stream(srv, chat(ASKS[0], "Hi."), 24)[0]] * 16)
    report(len(set(same)) == 1 and same[0] != "", "16 identical prompts at once")
    # A second turn resends the first and gets the same reply as on an empty cache.
    turn = chat(ASKS[3]) + [{"role": "assistant", "content": solo[3]}, {"role": "user", "content": "Say that shorter."}]
    warm = oa_stream(srv, turn)[0]
    oa_stream(srv, chat("Hello.", "Other."), 1)
    report(oa_stream(srv, turn)[0] == warm, "a follow-up turn is the same on a warm and on a cold cache")


def check_wait(srv):
    """One long private history runs, and another that shares nothing waits behind it."""
    long = "The river runs past the old mill and the green field. " * 40
    first_out, errs = [], []

    def run_first():
        try:
            first_out.append(oa_stream(srv, chat("Tell a very long story.", "A" + long), 250))
        except Exception as e:
            errs.append(("first", e))

    first = threading.Thread(target=run_first)
    first.start()
    srv.until_active(1)
    before = srv.health()["steps"]
    waited = {}

    def wait(stream):
        try:
            if stream:
                waited[stream] = oa_stream(srv, chat("Name three rivers.", "B" + long), 16)[0]
            else:
                waited[stream] = srv.oa.chat.completions.create(model="any", messages=chat("Name three rivers.", "B" + long), max_tokens=16, temperature=0).choices[0].message.content
        except Exception as e:
            errs.append((f"wait({stream})", e))

    ts = [threading.Thread(target=wait, args=(s,)) for s in (True, False)]
    for t in ts:
        t.start()
    time.sleep(0.2)
    h = srv.health()
    first.join()
    silent = srv.health()["steps"] - before
    for t in ts:
        t.join()
    first_ok = len(first_out) == 1 and bool(first_out[0][0]) and not errs
    report(first_ok and h["queued"] == 2 and silent > 64 and waited.get(True) and waited.get(True) == waited.get(False),
           f"requests queued for {silent} steps still get their reply" + (f" (errors: {errs})" if errs else ""))


def check_leave(srv):
    """Two streams share the system prompt. A third request joins them while they run, then leaves."""
    kept = []
    pair = [threading.Thread(target=lambda a=a: kept.append(oa_stream(srv, chat(a), 400))) for a in ("Count from one to ninety in words.", "Tell a long story about a fox.")]
    for t in pair:
        t.start()
    srv.until_active(2)
    for stream in (True, False):
        body = json.dumps({"messages": chat("Write a very long tale."), "max_tokens": 900, "temperature": 0, "stream": stream}).encode()
        s = socket.create_connection(("127.0.0.1", srv.port))
        s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        a = srv.until_active(3)
        s.close()
        b = srv.health()
        # A step may already run when the client leaves, and each /health call takes a turn of its own.
        report(b["active"] == 2 and b["steps"] - a["steps"] <= 2,
               f"a request joins a running group and leaves ({'stream' if stream else 'no stream'}): {a['active']} -> {b['active']} active in {b['steps'] - a['steps']} steps")
    for t in pair:
        t.join()
    h = srv.health()
    report(len(kept) == 2 and all(k[1] in ("stop", "length") and k[0] for k in kept), f"the other streams went on to their end: {[k[2].completion_tokens for k in kept]} tokens")
    report(h["active"] == h["queued"] == 0, "the engine is idle again")


def check_bad(srv):
    ok = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}).encode()
    image = json.dumps({"max_tokens": 2, "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}).encode()
    long = json.dumps({"max_tokens": 2, "messages": [{"role": "user", "content": "word " * 9000}]}).encode()
    run = json.dumps({"max_tokens": 2, "messages": [{"role": "user", "content": "x" * 900_000}]}).encode()
    deep = b'{"messages":' + b"[" * 200_000
    c, a = "/v1/chat/completions", "/v1/messages"
    cases = [
        ("malformed JSON", "POST", c, b'{"messages": [', {}, None, 400), ("deep JSON", "POST", c, deep, {}, None, 400),
        ("bytes that are no UTF-8", "POST", c, b'{"messages":[{"role":"user","content":"\xff\xfe"}]}', {}, None, 400),
        ("empty body", "POST", a, b"", {}, None, 400), ("17 MiB body", "POST", c, b" " * (17 << 20), {}, None, (413, "closed")),
        ("image content", "POST", a, image, {}, None, 400), ("a prompt that is too long", "POST", a, long, {}, None, 400),
        ("a huge word", "POST", c, run, {}, None, 400),
        ("unknown route", "GET", "/nope", None, {}, None, 404), ("wrong method", "GET", c, None, {}, None, 405),
        ("wrong Host", "GET", "/health", None, {}, "evil.test", 403), ("Host with another port", "POST", c, ok, {}, "127.0.0.1:1", 403),
        ("no Host", "GET", "/health", None, {}, "", (400, 403)),
        ("an Origin", "POST", c, ok, {"Origin": "https://evil.test"}, None, 403), ("Origin null", "GET", "/v1/models", None, {"Origin": "null"}, None, 403),
        ("text/plain", "POST", c, ok, {"Content-Type": "text/plain"}, None, 415), ("no Content-Type", "POST", a, ok, {"Content-Type": None}, None, 415),
        ("localhost as Host", "POST", c, ok, {}, f"localhost:{srv.port}", 200), ("a query string", "POST", a + "?beta=true", ok, {}, None, 200),
        ("the allowed Origin", "POST", c, ok, {"Origin": OK_ORIGIN}, None, 200), ("its preflight", "OPTIONS", c, None, {"Origin": OK_ORIGIN}, None, 204),
        ("a foreign preflight", "OPTIONS", c, None, {"Origin": "https://evil.test"}, None, 403),
    ]
    for name, method, path, body, headers, host, want in cases:
        t0 = time.monotonic()
        try:
            s, h, b = srv.raw(method, path, body, headers, host)
        except OSError as ex:
            # The server may close the connection while a refused body is still on its way.
            s, h, b = ("closed" if path == c and len(body or b"") > 16 << 20 else repr(ex)), {}, b""
        good = s in want if isinstance(want, tuple) else s == want
        if s in (400, 403, 404, 405, 415) and name != "no Host":
            e = json.loads(b)
            good = good and bool(e["error"]["message"]) and (path != a or e["type"] == "error")
        if name == "a prompt that is too long":
            good = good and re.search(r"has \d+ tokens, more than the context size of 8192", b.decode()) is not None
        cors = h.get("Access-Control-Allow-Origin")
        good = good and cors == (OK_ORIGIN if headers.get("Origin") == OK_ORIGIN else None)
        srv.health()
        report(good and time.monotonic() - t0 < 5, f"{name}: {s}, healthy after it" + ("" if good else f", want {want}: {b[:200]}"))
    out = subprocess.run(["lsof", "-a", "-nP", "-p", str(srv.proc.pid), "-iTCP", "-sTCP:LISTEN", "-Fn"], capture_output=True, text=True).stdout
    names = [x[1:] for x in out.splitlines() if x.startswith("n")]
    report(names == [f"127.0.0.1:{srv.port}"], f"listens only on {names}")


def check_memory(srv):
    def one():
        srv.oa.chat.completions.create(model="any", messages=[{"role": "user", "content": "Say hi."}], max_tokens=4, temperature=0)
    for _ in range(20):
        one()
    a = srv.rss()
    for _ in range(180):
        one()
    b = srv.rss()
    report(b - a < 2048, f"resident memory after 20 requests {a} KiB, after 200 {b} KiB")


def tool_chat(city_args):
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps(city_args)}}
    return [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": 'Sunny, "22" C'}]


def check_tool_prompts(srv, model):
    """Prompt sizes against llama-server's own rendering of the model's template."""
    port = free_port()
    ref = start_server(model, port)
    tools = [{"type": "function", "function": WEATHER},
             {"type": "function", "function": {"name": "now", "description": "Größe & <b>\"q\"</b>", "parameters": {"type": "object", "properties": {}}}}]
    try:
        for name, msgs in (("a question", tool_chat({})[:2]), ("a call and its result", tool_chat({"city": "Paris"}))):
            text = post(port, "/apply-template", {"messages": msgs, "tools": tools, "chat_template_kwargs": {"date_string": "26 Jul 2024", "enable_thinking": False}})["prompt"]
            want = len(post(port, "/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"])
            got = srv.oa.chat.completions.create(model="any", messages=msgs, tools=tools, max_tokens=1).usage.prompt_tokens
            report(got == want, f"{srv.model}, tool prompt with {name}: {got} tokens, llama-server {want}" + ("" if got == want else f"\n{text}"))
    finally:
        ref.terminate()
        ref.wait()


def check_tool_calls(srv, answers=True):
    ask = [{"role": "user", "content": "Use the tool to get the weather in Paris."}]
    tools = [{"type": "function", "function": WEATHER}]
    kw = dict(model="any", messages=ask, tools=tools, max_tokens=400, temperature=0)
    r = srv.oa.chat.completions.create(**kw).choices[0]
    call = (r.message.tool_calls or [None])[0]
    good = call is not None and call.function.name == "get_weather" and "paris" in json.loads(call.function.arguments)["city"].lower()
    report(good and r.finish_reason == "tool_calls", f"{srv.model}, openai: a tool call: {r.message.tool_calls or r.message.content!r}")
    text, parts, why = "", {}, None
    for c in srv.oa.chat.completions.create(**kw, stream=True):
        d = c.choices[0].delta
        why = c.choices[0].finish_reason or why
        text += d.content or ""
        for t in d.tool_calls or []:
            p = parts.setdefault(t.index, ["", ""])
            p[0] += t.function.name or ""
            p[1] += t.function.arguments or ""
    report(good and why == "tool_calls" and list(parts.values()) == [[call.function.name, call.function.arguments]] and "tool_call>" not in text,
           f"{srv.model}, openai stream: the same call")
    an_tools = [{"name": WEATHER["name"], "description": WEATHER["description"], "input_schema": WEATHER["parameters"]}]
    akw = dict(model="any", tools=an_tools, max_tokens=400, extra_body={"temperature": 0})
    m = srv.an.messages.create(messages=ask, **akw)
    with srv.an.messages.stream(messages=ask, **akw) as s:
        f = s.get_final_message()
    uses = [[b for b in x.content if b.type == "tool_use"] for x in (m, f)]
    good = good and all(len(u) == 1 and u[0].input == json.loads(call.function.arguments) for u in uses) and m.stop_reason == f.stop_reason == "tool_use"
    report(good, f"{srv.model}, anthropic: the same call, streaming and not")
    if good:
        back = ask + [{"role": "assistant", "content": m.content}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": uses[0][0].id, "content": [{"type": "text", "text": "Sunny, 22 C"}]}]}]
        reply = srv.an.messages.create(messages=back, **akw)
        text = "".join(b.text for b in reply.content if b.type == "text")
        # Llama 3.2 3B calls the tool again here, and so it does in llama-server.
        report("22" in text or (not answers and bool(reply.content)), f"{srv.model}, anthropic: the reply after a tool result: {reply.content}")


def rate(got):
    """Tokens per second over all streams, from the first text to the last."""
    tokens = sum(g[2].completion_tokens - 1 for g in got)
    return tokens / (max(g[3][-1] for g in got) - min(g[3][0] for g in got))


def speed(srv, model):
    ask, n = "Tell a very long story about the sea.", 200
    oa_stream(srv, chat(ask), 8)
    own = max(rate([oa_stream(srv, chat(ask), n)]) for _ in range(2))
    log = [float(re.search(r"([\d.]+) tok/s", cli(model, ask, n=n)[1])[1]) for _ in range(2)]
    asks = [f"Tell a very long story about {x}." for x in ("the sea", "a fox", "a king", "the moon", "a train", "a bear", "an old map", "winter")]
    eight = max(rate(together([lambda a=a: oa_stream(srv, chat(a), n) for a in asks])) for _ in range(2))
    print(f"speed {srv.model} (not gated): one stream {own:.1f} tok/s, CLI {max(log):.1f} tok/s ({own / max(log):.1%}), "
          f"8 streams {eight:.1f} tok/s in total ({eight / own:.2f}x one stream)", flush=True)


def session(model, checks, *extra):
    global bad
    t0 = time.monotonic()
    srv = Server(model, *extra)
    try:
        for f in checks:
            f(srv)
    except Exception as ex:
        import traceback
        traceback.print_exc()
        report(False, f"{os.path.basename(model)}: {ex!r}")
    finally:
        code = srv.close()
        report(code == 0, f"{os.path.basename(model)}: clean exit on Ctrl-C ({code}), {time.monotonic() - t0:.0f} s")
    secret = "careful assistant"
    report(not any(secret in x for x in srv.log), "no prompt text in the log")


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: check_server.py MODEL TOOL_MODEL SPEED_MODEL")
    model, tool_model, speed_model = sys.argv[1:]
    session(model, [lambda s: check_text(s, model), lambda s: check_batch(s, model), check_wait, check_leave, check_bad, check_memory,
                    lambda s: check_tool_prompts(s, model)])
    session(tool_model, [lambda s: check_tool_prompts(s, tool_model), check_tool_calls], "--no-think")
    session(speed_model, [lambda s: check_tool_calls(s, answers=False), lambda s: speed(s, speed_model)])
    print("check_server:", "PASS" if bad == 0 else f"FAIL ({bad})")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
