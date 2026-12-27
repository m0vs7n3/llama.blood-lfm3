#!/usr/bin/env bash
# LFM3 CLI smoke test. Run from the repo root:
#   bash tests/check_lfm3_smoke.sh [MODEL]
# BCPP overrides the binary (default ./bcpp). Without MODEL, only selfcheck runs.
# Checks exit codes and token counts; uses only python3 stdlib for JSON parsing.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
BCPP=${BCPP:-./bcpp}

if [ ! -x "$BCPP" ]; then
  echo "FAIL: $BCPP not found or not executable"
  exit 1
fi

if ! "$BCPP" selfcheck; then
  echo "FAIL: $BCPP selfcheck exited nonzero"
  exit 1
fi
echo "ok   selfcheck"

if [ $# -lt 1 ]; then
  echo "skip tokenize/lfm3 (no MODEL argument)"
  echo "LFM3 SMOKE PASS"
  exit 0
fi

MODEL=$1
if [ ! -f "$MODEL" ]; then
  echo "FAIL: model not found: $MODEL"
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'Hello' > "$tmp/prompt.txt"

if ! "$BCPP" tokenize "$MODEL" "$tmp/prompt.txt" >"$tmp/tok.out" 2>"$tmp/tok.err"; then
  echo "FAIL: tokenize exited nonzero: $(cat "$tmp/tok.err")"
  exit 1
fi
if ! python3 - "$tmp/tok.out" <<'PY'
import json, sys
lines = [l for l in open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines() if l.strip()]
if not lines:
    raise SystemExit("tokenize printed nothing")
ids = json.loads(lines[-1])
if not isinstance(ids, list) or not ids or not all(isinstance(t, int) and not isinstance(t, bool) for t in ids):
    raise SystemExit(f"tokenize output is not a non-empty int list: {ids!r}")
print(f"ok   tokenize: {len(ids)} tokens")
PY
then
  echo "FAIL: tokenize output check"
  exit 1
fi

if ! "$BCPP" lfm3 "$MODEL" --prompt Hello -n 4 --json >"$tmp/gen.out" 2>"$tmp/gen.err"; then
  echo "FAIL: lfm3 exited nonzero: $(cat "$tmp/gen.err")"
  exit 1
fi
if ! python3 - "$tmp/gen.out" <<'PY'
import json, sys
lines = [l for l in open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines() if l.strip()]
if not lines:
    raise SystemExit("lfm3 --json printed nothing")
d = json.loads(lines[-1])
toks = d.get("tokens")
if not isinstance(toks, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
    raise SystemExit(f"lfm3 --json invalid tokens: {toks!r}")
if not (1 <= len(toks) <= 4):
    raise SystemExit(f"lfm3 token count {len(toks)}, want 1..4 (n=4)")
if not isinstance(d.get("prompt_tokens"), int) or d["prompt_tokens"] <= 0:
    raise SystemExit(f"lfm3 prompt_tokens invalid: {d.get('prompt_tokens')!r}")
print(f"ok   lfm3: {len(toks)} tokens (prompt_tokens {d['prompt_tokens']})")
PY
then
  echo "FAIL: lfm3 output check"
  exit 1
fi

echo "LFM3 SMOKE PASS"
