#!/usr/bin/env python3
"""Cross-check our LFM3 chat prompt tokenization against BloodLFM's format_chat_prompt.

Reference (MIT, github.com/shanmukh05/BloodLFM, src/engine/tokenizer.blood):
    format_chat_prompt(tok, system_prompt, user_prompt, enable_thinking) renders
    "<|startoftext|>" + optional "<|im_start|>system\n{sys}<|im_end|>\n" +
    "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n" +
    ("<think>" if enable_thinking else "<think></think>").

Usage (from the repo root, under the shared GPU flock when needed):
    tests/check_lfm3_template_crosscheck.py MODEL BINARY

For user-only and system+user prompts, thinking enabled and disabled, it compares
`bcpp tokenize` of the BloodLFM-rendered string against `bcpp lfm3 --chat --json`
prompt_ids. Exit 0 only on all matches.
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def env_with_libs():
    env = os.environ.copy()
    return env


def bloodlfm_format(system, user, think):
    s = "<|startoftext|>"
    if system:
        s += "<|im_start|>system\n" + system + "<|im_end|>\n"
    s += "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
    s += "<think>" if think else "<think></think>"
    return s


def tokenize(binp, model, text, tmp):
    path = os.path.join(tmp, "prompt.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run([binp, "tokenize", model, path], capture_output=True, text=True,
                       timeout=120, env=env_with_libs())
    if r.returncode != 0:
        raise RuntimeError(f"tokenize failed: {r.stderr.strip()[-300:]}")
    return json.loads([l for l in r.stdout.splitlines() if l.strip()][-1])


def ours(binp, model, system, user, think):
    cmd = [binp, "lfm3", model, "--chat", "--prompt", user, "-n", "1",
           "--ctx", "512", "--json"]
    if system:
        cmd += ["--system", system]
    if not think:
        cmd += ["--no-think"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env_with_libs())
    if r.returncode != 0:
        raise RuntimeError(f"lfm3 failed: {r.stderr.strip()[-300:]}")
    j = json.loads([l for l in r.stdout.splitlines() if l.strip().startswith("{")][-1])
    return j["prompt_ids"]


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: check_lfm3_template_crosscheck.py MODEL BINARY")
    model, binp = sys.argv[1], sys.argv[2]
    cases = [
        ("user_only_think", "", "What is 2+2?", True),
        ("system_user_think", "You are a helpful, concise assistant.", "What is 2+2?", True),
        ("user_only_nothink", "", "What is 2+2?", False),
        ("system_user_nothink", "You are a helpful, concise assistant.", "What is 2+2?", False),
    ]
    bad = 0
    with tempfile.TemporaryDirectory(prefix="lfm3_tmpl_cross_") as tmp:
        for name, system, user, think in cases:
            ref = tokenize(binp, model, bloodlfm_format(system, user, think), tmp)
            got = ours(binp, model, system, user, think)
            if ref == got:
                print(f"ok   {name}: {len(got)} prompt_ids match BloodLFM format")
            else:
                bad += 1
                i = next((k for k in range(min(len(ref), len(got))) if ref[k] != got[k]),
                         min(len(ref), len(got)))
                print(f"FAIL {name}: first diff at {i}: bloodlfm {ref[max(0, i - 3):i + 5]} "
                      f"ours {got[max(0, i - 3):i + 5]}")
    print("TEMPLATE_CROSSCHECK", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
