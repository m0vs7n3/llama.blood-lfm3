"""Shared helpers for the LFM3 oracle and parity test scripts."""
import os
import shutil
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def env_with_libs():
    return os.environ.copy()


def find_llama_server(override=None):
    candidates = [override, os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
                  os.path.join(ROOT, "bench/baseline/llama-b13707/llama-server")]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def read_eos_ids(model):
    try:
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import check_lfm3_parity as parity
        return parity.read_gguf_eos_ids(model)
    except Exception:
        return set()


def wait_health(port, srv, timeout_s, sleep_s, exited_msg, timeout_msg):
    deadline = time.time() + timeout_s
    while True:
        if srv.poll() is not None:
            raise RuntimeError(exited_msg.format(rc=srv.returncode))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError(timeout_msg)
        time.sleep(sleep_s)


def wait_ready(port, srv, tries=200):
    for _ in range(tries):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return
        except Exception:
            if srv.poll() is not None:
                break
            time.sleep(0.3)
    srv.terminate()
    raise RuntimeError("llama-server did not start")
