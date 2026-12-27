"""Token IDs against llama-tokenize b13707, for one or more models. Usage (from the repo root):

    check_tokenizer_v2.py MODEL...

Cases per model: the frozen prompts of tests/prompts/tokenizer.json, the 20 greedy prompts, the texts
in EXTRA, 60 fixed random slices of the language reference, and 60 fixed random strings of mixed
scripts, digits, spaces, and special tokens. Every ID must match, BOS or its absence included.

llama-tokenize runs one at a time: it starts Metal even though it only tokenizes, and parallel copies
have crashed in Metal's shared shader cache. Our tokenizer never opens Metal, so it runs beside it. Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import os
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_tokenizer import CORPUS, last_json_line  # noqa: E402

LLAMA = "bench/baseline/llama-b13707/llama-tokenize"
EXTRA = [
    "2026", "In 2026, 1234567 people paid $1,999.00 (or 12%).", "3.14159 1e10 0x1F ½ ² ٣٤٥ १२३ 一二三",
    "<think>", "<think>\n\n</think>\n\nhi", "a<think>2026</think>b", "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", "<think", "<|im_start|", "[PAD151669] <|endoftext|>",
    "Hello नमस्ते 日本語 العربية Привет 한국어 🙂👩‍💻 done", "é e\u0301 ﬁ ǅ ſ's It'S they'LL we'Re I'M",
    "aaaaaaaaaaaaaaaaaaaaa abababababab ==========-----", " lead", "trail   ", "\n\n\n", " \n \t\r\n  x", "a\u00a0b\u3000c\u200bd",
]
PIECES = ["2026", "7", "42", " ", "  ", "\n", "\t", "the", " cat", "Über", "नमस्ते", "日本", "字", "مرحبا", "Привет", "🙂", "é", "'s", "'RE",
          "<think>", "</think>", "<|im_end|>", "<|eot_id|>", "<tool_call>", "...", "!?", "_x", "=", "½", "\u00a0", "aa", "<", "|>"]


def cases():
    out = [(f"prompt {i}", s) for i, s in enumerate(json.load(open("tests/prompts/tokenizer.json", encoding="utf-8")))]
    greedy = json.load(open("tests/expected/greedy_1b.json", encoding="utf-8"))["entries"]
    out += [(f"greedy {i}", e["prompt"]) for i, e in enumerate(greedy)]
    out += [(f"extra {i}", s) for i, s in enumerate(EXTRA)]
    rng = random.Random(3)
    text = open(CORPUS, encoding="utf-8").read()
    for i in range(60):
        at = rng.randrange(len(text) - 400)
        out.append((f"slice {i}", text[at:at + rng.randint(1, 400)]))
    out += [(f"mix {i}", "".join(rng.choices(PIECES, k=rng.randint(2, 40)))) for i in range(60)]
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: check_tokenizer_v2.py MODEL...")
    bad = total = 0
    all_cases = cases()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(1) as ref_pool:
        for k, (_, s) in enumerate(all_cases):
            with open(os.path.join(tmp, f"{k}.txt"), "wb") as f:
                f.write(s.encode("utf-8"))

        for model in sys.argv[1:]:
            refs = [ref_pool.submit(last_json_line, [LLAMA, "-m", model, "-f", os.path.join(tmp, f"{k}.txt"), "--ids", "--no-escape"])
                    for k in range(len(all_cases))]

            def check(k, model=model, refs=refs):
                name, s = all_cases[k]
                path = os.path.join(tmp, f"{k}.txt")
                try:
                    got = last_json_line(["./blood_cpp", "tokenize", model, path])
                    want = refs[k].result()
                except Exception as ex:
                    return f"FAIL {name} {s[:60]!r}: {ex}"
                if got == want:
                    return None
                at = next((j for j, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
                return f"FAIL {name} {s[:60]!r}: at {at}, want {want[at:at + 6]}, got {got[at:at + 6]}"
            wrong = [m for m in pool.map(check, range(len(all_cases))) if m]
            print("\n".join(wrong + [f"{os.path.basename(model)}: {len(all_cases) - len(wrong)} of {len(all_cases)} texts match"]))
            bad += len(wrong)
            total += len(all_cases)
    print(f"check_tokenizer_v2: {total - bad}/{total}:", "PASS" if bad == 0 and total else "FAIL")
    sys.exit(0 if bad == 0 and total else 1)


if __name__ == "__main__":
    main()
