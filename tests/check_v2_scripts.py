#!/usr/bin/env python3
"""Tests for tests/fetch_models_v2.sh and tests/make_models_v2.sh (temp files, symlinks, checksums)."""
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FETCH = ROOT / "tests" / "fetch_models_v2.sh"
MAKE = ROOT / "tests" / "make_models_v2.sh"
FILES = [
    "qwen3-0.6b-q4_k_m.gguf",
    "qwen3-0.6b-q8_0.gguf",
    "qwen3-4b-q4_k_m.gguf",
    "l31-8b-q4_k_m.gguf",
]
MADE = [
    "l32-1b-q4_k_m.gguf",
    "l32-1b-q8_0.gguf",
    "l32-1b-f16.gguf",
    "l32-1b-bf16.gguf",
    "l32-3b-q4_k_m.gguf",
]


def write_exe(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return str(path)


def fake_tools(tmp):
    bindir = tmp / "bin"
    bindir.mkdir()
    write_exe(bindir / "curl", """#!/usr/bin/env bash
set -euo pipefail
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] || exit 2
[ "${FAKE_CURL_FAIL:-0}" != "1" ] || exit 22
printf 'model-payload\\n' > "$out"
""")
    write_exe(bindir / "shasum", """#!/usr/bin/env bash
cat >/dev/null || true
[ "${FAKE_SHASUM_FAIL:-0}" != "1" ]
""")
    quant = write_exe(tmp / "fake-quantize", """#!/usr/bin/env bash
set -euo pipefail
[ "${FAKE_QUANT_FAIL:-0}" != "1" ] || { echo "fake quantize failure" >&2; exit 1; }
[ -s "$2" ] || exit 1
if [ "${FAKE_QUANT_EMPTY:-0}" = "1" ]; then : > "$3"; else printf 'quantized\\n' > "$3"; fi
""")
    return bindir, quant


def env_for(bindir, extra):
    env = dict(os.environ)
    env["PATH"] = f"{bindir}:{env['PATH']}"
    env.update(extra)
    return env


def assert_private_file(path):
    assert path.is_file() and not path.is_symlink()
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode & 0o077 == 0, oct(mode)


def check_fetch_success(tmp, bindir):
    models = tmp / "models"
    res = subprocess.run(["bash", str(FETCH)], env=env_for(bindir, {"MODELS_DIR": str(models)}),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    for name in FILES:
        p = models / name
        assert p.read_text() == "model-payload\n"
        assert_private_file(p)
    leftovers = [p.name for p in models.iterdir() if p.name not in FILES]
    assert leftovers == [], leftovers


def check_fetch_symlink(tmp, bindir):
    models = tmp / "models"
    models.mkdir()
    victim = tmp / "victim.bin"
    victim.write_text("keep-me")
    (models / FILES[0]).symlink_to(victim)
    res = subprocess.run(["bash", str(FETCH)], env=env_for(bindir, {"MODELS_DIR": str(models)}),
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert (models / FILES[0]).is_symlink()
    assert victim.read_text() == "keep-me"
    (models / FILES[0]).unlink()
    symlink_part = tmp / "part-victim.bin"
    symlink_part.write_text("keep-part")
    (models / f"{FILES[0]}.part").symlink_to(symlink_part)
    res = subprocess.run(["bash", str(FETCH)], env=env_for(bindir, {"MODELS_DIR": str(models)}),
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert symlink_part.read_text() == "keep-part"


def check_fetch_checksum_cleanup(tmp, bindir):
    models = tmp / "models"
    env = env_for(bindir, {"MODELS_DIR": str(models), "FAKE_SHASUM_FAIL": "1"})
    res = subprocess.run(["bash", str(FETCH)], env=env, capture_output=True, text=True)
    assert res.returncode != 0
    assert list(models.iterdir()) == [], list(models.iterdir())


def check_fetch_keeps_existing(tmp, bindir):
    models = tmp / "models"
    models.mkdir()
    for name in FILES:
        (models / name).write_text("already-there\n")
    env = env_for(bindir, {"MODELS_DIR": str(models), "FAKE_CURL_FAIL": "1"})
    res = subprocess.run(["bash", str(FETCH)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert all((models / name).read_text() == "already-there\n" for name in FILES)


def check_make_success(tmp, bindir, quant):
    models = tmp / "models"
    models.mkdir()
    for name in ("l32-1b-q4_0.gguf", "l32-3b-q4_0.gguf"):
        (models / name).write_text("input\n")
    env = env_for(bindir, {"MODELS_DIR": str(models), "LLAMA_QUANTIZE": quant})
    res = subprocess.run(["bash", str(MAKE)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    for name in MADE:
        p = models / name
        assert p.read_text() == "quantized\n"
        assert_private_file(p)
    leftovers = [p.name for p in models.iterdir() if p.name.startswith(".")]
    assert leftovers == [], leftovers


def check_make_symlink(tmp, bindir, quant):
    models = tmp / "models"
    models.mkdir()
    for name in ("l32-1b-q4_0.gguf", "l32-3b-q4_0.gguf"):
        (models / name).write_text("input\n")
    victim = tmp / "victim-out.bin"
    victim.write_text("keep-out")
    (models / MADE[0]).symlink_to(victim)
    env = env_for(bindir, {"MODELS_DIR": str(models), "LLAMA_QUANTIZE": quant})
    res = subprocess.run(["bash", str(MAKE)], env=env, capture_output=True, text=True)
    assert res.returncode != 0
    assert (models / MADE[0]).is_symlink()
    assert victim.read_text() == "keep-out"
    (models / MADE[0]).unlink()
    part_victim = tmp / "victim-part.bin"
    part_victim.write_text("keep-part")
    (models / f"{MADE[0]}.part").symlink_to(part_victim)
    res = subprocess.run(["bash", str(MAKE)], env=env, capture_output=True, text=True)
    assert res.returncode != 0
    assert part_victim.read_text() == "keep-part"


def check_make_failure_cleanup(tmp, bindir, quant):
    models = tmp / "models"
    models.mkdir()
    (models / "l32-1b-q4_0.gguf").write_text("input\n")
    env = env_for(bindir, {"MODELS_DIR": str(models), "LLAMA_QUANTIZE": quant, "FAKE_QUANT_FAIL": "1"})
    res = subprocess.run(["bash", str(MAKE)], env=env, capture_output=True, text=True)
    assert res.returncode != 0
    assert not (models / MADE[0]).exists()
    assert list(models.iterdir()) == [models / "l32-1b-q4_0.gguf"]


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        bindir, quant = fake_tools(tmp)
        checks = [
            (check_fetch_success, False),
            (check_fetch_symlink, False),
            (check_fetch_checksum_cleanup, False),
            (check_fetch_keeps_existing, False),
            (check_make_success, True),
            (check_make_symlink, True),
            (check_make_failure_cleanup, True),
        ]
        for i, (fn, uses_quant) in enumerate(checks):
            case = tmp / f"case-{i}"
            case.mkdir()
            if uses_quant:
                fn(case, bindir, quant)
            else:
                fn(case, bindir)
    print("ok: v2 script safety tests")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
