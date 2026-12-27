"""The prompt cache on the SSD (--kv-cache-dir), end to end. Usage (from the repo root):

    bash tests/py.sh tests/check_kvstore.py MODEL SPEED_MODEL

MODEL is a small Llama 3 file. SPEED_MODEL is the 3B for the time-to-first-token report.

 1. Save, restart, load: the next 64 greedy tokens equal a server without the cache. The K and V
    bytes match bit for bit: a block computed on top of restored blocks equals the same block
    from a cold run into an empty directory, byte for byte. Directories are 0700, files 0600.
 2. One token changed in block 2: block 1 is reused, block 2 is computed again, and the output
    equals a server without the cache.
 3. A truncated file, a flipped byte, a swapped file, a wrong version, a file of another model,
    a copy of the model with one weight byte changed (same header, same length), and a full disk:
    each loads nothing it should not, deletes the bad file, and gives the right output.
 4. Time to first token for the 3,072-token prompt on SPEED_MODEL, cold and restored. Printed and
    not gated: the OS file cache stays warm, since purging it needs root.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import http.client
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

N = 64
TEXT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "shared_3072.txt")).read()
HEADER = 128

bad = 0


def report(ok, text):
    global bad
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {text}", flush=True)


class Server:
    def __init__(self, model, cache=None, env=None):
        args = ["./llama-blood-server", model, "--port", "0"]
        if cache:
            args += ["--kv-cache-dir", cache]
        self.proc = subprocess.Popen(args, stderr=subprocess.PIPE, text=True, env={**os.environ, **(env or {})})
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

    def chat(self, content, max_tokens=N):
        """(reply text, seconds to the first streamed text)."""
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                           "temperature": 0, "stream": True})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        t0 = time.perf_counter()
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}"})
        r = c.getresponse()
        assert r.status == 200, r.read()
        text, first, finish, saw_done = "", None, None, False
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                saw_done = True
                break
            d = json.loads(line[6:])
            if "error" in d:
                c.close()
                raise RuntimeError(f"streamed server error: {d['error']}")
            for ch in d.get("choices", []):
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece and first is None:
                    first = time.perf_counter() - t0
                text += piece
                if ch.get("finish_reason") is not None:
                    finish = ch["finish_reason"]
        c.close()
        if not saw_done or finish is None:
            raise RuntimeError(f"incomplete stream: saw_done={saw_done}, finish_reason={finish!r}")
        return text, first

    def tokens(self, content):
        body = json.dumps({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": content}]})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", "/v1/messages/count_tokens", body, {"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}"})
        n = json.loads(c.getresponse().read())["input_tokens"]
        c.close()
        return n

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=30)
        time.sleep(0.1)
        return "".join(self.log)


def files(d):
    """{key: bytes} of every block file under `d`."""
    out = {}
    for sub in sorted(os.listdir(d)):
        p = os.path.join(d, sub)
        if os.path.isdir(p):
            for f in os.listdir(p):
                if f.endswith(".kv"):
                    out[f[:-3]] = open(os.path.join(p, f), "rb").read()
    return out


def path_of(d, key):
    return os.path.join(d, key[:2], key + ".kv")


def loaded(log):
    """Blocks each load restored, in order."""
    return [int(m[1]) for m in re.finditer(r"kv cache: loaded (\d+) blocks", log)]


def run(model, content, cache=None, env=None):
    s = Server(model, cache, env)
    try:
        text, first = s.chat(content)
    finally:
        log = s.stop()
    return text, first, log


def chain_order(model, d, content):
    """Block keys in prompt order: the order a cold run into the empty `d` saves them."""
    s = Server(model, d)
    seen = []
    try:
        s.chat(content, max_tokens=1)
        log = s.stop()
    except Exception:
        s.stop()
        raise
    # Files appear as blocks are saved; order them by modification time, ties by name.
    keys = files(d)
    seen = sorted(keys, key=lambda k: (os.stat(path_of(d, k)).st_mtime_ns, k))
    return seen, log


def main():
    model, speed_model = sys.argv[1], sys.argv[2]
    work = tempfile.mkdtemp(prefix="lbkv-check-")
    try:
        content = TEXT[:6000]
        cold, _, _ = run(model, content)
        report(len(cold) > 0, f"a server without the cache answers ({len(cold)} chars)")

        # 1. Save, restart, load.
        a = os.path.join(work, "a")
        t1, _, log1 = run(model, content, a)
        saved = files(a)
        report(t1 == cold, "a cold run that saves gives the same reply as no cache")
        report(len(saved) >= 4 and loaded(log1) == [], f"the cold run saved {len(saved)} blocks and loaded none")
        report(stat.S_IMODE(os.stat(a).st_mode) == 0o700, f"the cache directory is {oct(stat.S_IMODE(os.stat(a).st_mode))}")
        modes = {stat.S_IMODE(os.stat(path_of(a, k)).st_mode) for k in saved}
        subs = {stat.S_IMODE(os.stat(os.path.dirname(path_of(a, k))).st_mode) for k in saved}
        report(modes == {0o600} and subs == {0o700}, f"block files are {sorted(map(oct, modes))}, their directories {sorted(map(oct, subs))}")
        sizes = {len(v) for v in saved.values()}
        report(len(sizes) == 1, f"every block file has the same size {sorted(sizes)}")
        t2, _, log2 = run(model, content, a)
        report(loaded(log2) == [len(saved)], f"after a restart all {len(saved)} blocks load: {loaded(log2)}")
        report(t2 == cold, f"the next {N} greedy tokens after a restore equal a run without the cache")
        report(files(a) == saved, "a restore writes nothing new")
        # Bit for bit: blocks on top of restored ones equal a cold run's.
        longer = TEXT[:9000]
        t3, _, log3 = run(model, longer, a)
        b = os.path.join(work, "b")
        t4, _, _ = run(model, longer, b)
        fa, fb = files(a), files(b)
        new = set(fb) - set(saved)
        report(loaded(log3) == [len(saved)] and len(new) >= 2, f"a longer prompt reuses {loaded(log3)} blocks and adds {len(new)}")
        report(new <= set(fa) and all(fa[k] == fb[k] for k in fb), f"all {len(fb)} block files, {len(new)} of them computed after a restore, equal a cold run byte for byte")
        report(t3 == t4, "the longer prompt gives the same reply restored and cold")

        # 2. One token changed in block 2.
        s = Server(model)
        lo, hi = 0, len(content)
        while lo < hi:  # the first character whose prefix reaches 380 tokens
            mid = (lo + hi) // 2
            if s.tokens(content[:mid]) < 380:
                lo = mid + 1
            else:
                hi = mid
        before = s.tokens(content)
        cut = content.index(" ", lo) + 1
        word = re.match(r"\w+", content[cut:])[0]
        changed = content[:cut] + ("zebra" if word != "zebra" else "otter") + content[cut + len(word):]
        after = s.tokens(changed)
        s.stop()
        cold2, _, _ = run(model, changed)
        c = os.path.join(work, "c")
        shutil.copytree(a, c)
        t5, _, log5 = run(model, changed, c)
        report(loaded(log5) == [1], f"with '{word}' at token ~380 changed to one other word, only block 1 loads: {loaded(log5)} ({before} and {after} tokens)")
        report(t5 == cold2, "the changed prompt gives the reply of a server without the cache")
        d = os.path.join(work, "d")
        run(model, changed, d)
        fc, fd = files(c), files(d)
        report(all(fc.get(k) == v for k, v in fd.items()), "its recomputed blocks equal a cold run of it byte for byte")

        # 3. Bad files.
        order, _ = chain_order(model, os.path.join(work, "order"), content)
        report(sorted(order) == sorted(saved), f"block order known for {len(order)} blocks")
        k3, k4 = order[2], order[3]

        def bad_case(name, spoil, why, heal=False):
            e = os.path.join(work, "bad-" + name)
            shutil.copytree(a, e)
            pristine = files(e)
            spoil(e)
            text, _, log = run(model, content, e)
            ok_log = f"block 3 was bad ({why}), deleted it" in log
            report(ok_log and loaded(log) == [2], f"{name}: blocks 1 and 2 load, block 3 is refused for '{why}': {loaded(log)}")
            report(text == cold, f"{name}: the reply equals a run without the cache")
            if heal:
                # Loading stopped at block 3, so block 4 still holds block 3's bytes. The next run
                # refuses it by its key, and saves it right.
                text, _, log = run(model, content, e)
                report("block 4 was bad (wrong key), deleted it" in log and loaded(log) == [3] and text == cold,
                       f"{name}: the next run refuses block 4 too and loads {loaded(log)}")
            report(files(e) == pristine, f"{name}: the bad file is saved again, right, and nothing else changed")

        def truncate(e):
            p = path_of(e, k3)
            data = open(p, "rb").read()
            open(p, "wb").write(data[:-1])

        def flip(e):
            p = path_of(e, k3)
            data = bytearray(open(p, "rb").read())
            data[HEADER + len(data) // 3] ^= 0x10
            open(p, "wb").write(bytes(data))

        def swap(e):
            p3, p4 = path_of(e, k3), path_of(e, k4)
            d3, d4 = open(p3, "rb").read(), open(p4, "rb").read()
            open(p3, "wb").write(d4)
            open(p4, "wb").write(d3)

        def version(e):
            p = path_of(e, k3)
            data = bytearray(open(p, "rb").read())
            data[8] ^= 0x02
            open(p, "wb").write(bytes(data))

        bad_case("truncated", truncate, "wrong length")
        bad_case("flipped byte", flip, "bad digest")
        bad_case("swapped", swap, "wrong key", heal=True)
        bad_case("wrong version", version, "wrong version")

        # A file of another model under this model's name.
        other = os.path.join(work, "other")
        mm = os.path.join(work, "weights.gguf")
        shutil.copyfile(model, mm)
        size = os.path.getsize(mm)
        with open(mm, "r+b") as f:  # one byte deep in the weights: same header, same length
            f.seek(size - 4096)
            byte = f.read(1)
            f.seek(size - 4096)
            f.write(bytes([byte[0] ^ 1]))
        cold_mm, _, _ = run(mm, content)
        t6, _, log6 = run(mm, content, other)
        report(loaded(log6) == [] and t6 == cold_mm, "a copy of the model with one weight byte changed starts cold")
        fo = files(other)
        report(len(fo) == len(saved) and not set(fo) & set(saved), f"its {len(fo)} blocks share no file name with the original's")
        order_mm, _ = chain_order(mm, os.path.join(work, "order-mm"), content)
        for k_mm, k_a in zip(order_mm, order):
            open(path_of(other, k_mm), "wb").write(saved[k_a])
        t7, _, log7 = run(mm, content, other)
        report("block 1 was bad (wrong key), deleted it" in log7 and loaded(log7) == [], "the original's files under its names are refused for 'wrong key'")
        report(t7 == cold_mm, "and its reply equals a run without the cache")

        # A full disk: no save may leave less than the reserve free.
        f = os.path.join(work, "full")
        t8, _, log8 = run(model, content, f, {"LLAMA_BLOOD_KV_RESERVE_GB": "1000000000000"})
        report("no room for block 1" in log8 and files(f) == {} and t8 == cold, "with too little free disk nothing is saved and the reply is right")

        # 4. Time to first token on the 3B.
        hero = TEXT
        sp = os.path.join(work, "speed")
        s = Server(speed_model)
        n_tok = s.tokens(hero)
        s.stop()
        _, ttft_plain, _ = run(speed_model, hero)
        _, ttft_cold, logc = run(speed_model, hero, sp)
        _, ttft_hot, logh = run(speed_model, hero, sp)
        nb = len(files(sp))
        load_ms = re.search(r"loaded \d+ blocks, tokens 0 to \d+, in (\d+) ms", logh)
        hashed = re.search(r"model hashed in (\d+) ms", logh)
        print(f"time to first token, {os.path.basename(speed_model)}, {n_tok} prompt tokens, {nb} blocks of 256 "
              f"({nb * len(next(iter(files(sp).values()))) / 1e6:.0f} MB):", flush=True)
        print(f"  no cache        {ttft_plain:.3f} s", flush=True)
        print(f"  cold, saving    {ttft_cold:.3f} s", flush=True)
        print(f"  restored        {ttft_hot:.3f} s (blocks read in {load_ms[1] if load_ms else '?'} ms, "
              f"OS file cache warm; model hashed at startup in {hashed[1] if hashed else '?'} ms)", flush=True)
        report(loaded(logh) == [nb], f"the 3B restored all {nb} blocks")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("PASS" if bad == 0 else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
