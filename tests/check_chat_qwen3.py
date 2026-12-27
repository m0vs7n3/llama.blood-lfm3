"""Chat prompts of a Qwen3 file, with and without thinking. Usage: check_chat_qwen3.py MODEL

For the conversations of tests/check_chat.py, our prompt tokens (`gate1_run chat-ids`) must equal
llama-server b13707's `/apply-template` followed by `/tokenize`. For the single-question ones, so must
the prompt of `blood_cpp generate --chat --no-think`, with `enable_thinking: false` on the server.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_chat import CHATS, free_port, messages, ours, post, start_server  # noqa: E402


def generate_ids(model, chat):
    args = ["./blood_cpp", "generate", model, "--chat", "--no-think", "--temp", "0", "-n", "1", "--json", "--prompt", chat[-1][1]]
    if chat[0][0] == "system":
        args += ["--system", chat[0][1]]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"generate exited {r.returncode}: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])["prompt_ids"]


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: check_chat_qwen3.py MODEL")
    model, bad, done = sys.argv[1], 0, 0
    port = free_port()
    srv = None
    try:
        srv = start_server(model, port, [])

        def server_ids(chat, think):
            text = post(port, "/apply-template", {"messages": messages(chat), "chat_template_kwargs": {"enable_thinking": think}})["prompt"]
            return post(port, "/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
        with tempfile.TemporaryDirectory() as tmp:
            for name, chat in CHATS.items():
                pairs = [("thinking", ours("chat-ids", model, chat, tmp, ""), server_ids(chat, True))]
                if len(chat) <= 2:
                    pairs.append(("no-think", generate_ids(model, chat), server_ids(chat, False)))
                for mode, got, want in pairs:
                    done += 1
                    bad += got != want
                    print(f"{'ok ' if got == want else 'BAD'} {name}, {mode}: {len(got)} tokens" + ("" if got == want else f", ours {got}, server {want}"))
    except Exception as ex:
        print(f"FAIL: {ex!r}")
        bad += 1
    finally:
        if srv:
            srv.terminate()
            srv.wait()
    ok = bad == 0 and done == 7
    print("check_chat_qwen3:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
