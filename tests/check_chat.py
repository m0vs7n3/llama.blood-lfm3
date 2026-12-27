"""PR 1 chat template check. Usage (from the repo root): check_chat.py MODEL

MODEL is a Llama 3 file. For each conversation below, our prompt tokens (`gate1_run chat-ids`)
must equal llama-server b13707's `/apply-template` (with `date_string: "26 Jul 2024"`) followed
by `/tokenize` with BOS added. The conversations are system plus user, user only, a three-turn
chat, and text with extra spaces and newlines that the template trims.

ChatML and Gemma markers are not in a Llama vocabulary, so for those two the rendered text is
compared instead: `gate1_run chat-text` against llama-server's built-in `chatml` and `gemma`
templates (`--no-jinja`). Gemma's BOS comes from the tokenizer, so ours has it in front.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

SERVER = "bench/baseline/llama-b13707/llama-server"
DATE = "26 Jul 2024"

CHATS = {
    "system plus user": [("system", "Be brief."), ("user", "Name three rivers.")],
    "user only": [("user", "Hello there!")],
    "three turns": [("system", "You are a helpful assistant."), ("user", "Hi"),
                    ("assistant", "Hello! How can I help?"), ("user", "What is 2+2?")],
    "untrimmed text": [("system", "  Be brief.\n"), ("user", "\n  Name three rivers.  \n\n")],
}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def start_server(model, port, extra):
    srv = subprocess.Popen([SERVER, "-m", model, "-ngl", "99", "-c", "2048", "-np", "1", "--port", str(port)] + extra,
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


def messages(chat):
    return [{"role": r, "content": t} for r, t in chat]


def ours(cmd, model, chat, tmp, template):
    path = os.path.join(tmp, "chat.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump([x for pair in chat for x in pair], f, ensure_ascii=False)
    args = ["./gate1_run", cmd, model, path] + ([template] if template else [])
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} exited {r.returncode}: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def check_llama3(model, tmp):
    bad = 0
    port = free_port()
    srv = start_server(model, port, [])
    try:
        for name, chat in CHATS.items():
            text = post(port, "/apply-template", {"messages": messages(chat), "chat_template_kwargs": {"date_string": DATE}})["prompt"]
            want = post(port, "/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
            got = ours("chat-ids", model, chat, tmp, "")
            if got == want:
                print(f"ok  llama3 {name}: {len(got)} tokens match")
            else:
                i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                print(f"BAD llama3 {name}: first difference at {i}: ours {got[i:i + 6]}, server {want[i:i + 6]}")
                bad += 1
    finally:
        srv.terminate()
        srv.wait()
    return bad


def check_text(model, tmp, template, bos):
    bad = 0
    port = free_port()
    srv = start_server(model, port, ["--no-jinja", "--chat-template", template])
    try:
        for name, chat in CHATS.items():
            want = bos + post(port, "/apply-template", {"messages": messages(chat)})["prompt"]
            got = ours("chat-text", model, chat, tmp, template)
            if got == want:
                print(f"ok  {template} {name}: text matches")
            else:
                print(f"BAD {template} {name}: ours {got!r}, server {want!r}")
                bad += 1
    finally:
        srv.terminate()
        srv.wait()
    return bad


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: check_chat.py MODEL")
    model = sys.argv[1]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            bad = check_llama3(model, tmp)
            bad += check_text(model, tmp, "chatml", "")
            bad += check_text(model, tmp, "gemma", "<|begin_of_text|>")
        ok = bad == 0
    except Exception as ex:
        print(f"FAIL: {ex}")
        ok = False
    print("check_chat:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
