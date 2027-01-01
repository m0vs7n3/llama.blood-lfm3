#!/usr/bin/env bash
# CLI help, version, usage-error and offline argument-validation checks for bcpp and
# llama-blood-server. Run from the repo root after building:
#   BCPP=./bcpp SERVER=./llama-blood-server bash tests/check_cli_ux.sh
# No model weights or GPU are needed: help/version and bad arguments must exit before GPU use.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
BCPP=${BCPP:-./bcpp}
SERVER=${SERVER:-./llama-blood-server}
if [ ! -x "$BCPP" ]; then
  echo "FAIL: $BCPP not found or not executable"
  exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
status=0

ok() { printf 'ok   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1" >&2; status=1; }

expect_help() {
  local name=$1 needle=$2; shift 2
  "$@" >"$tmp/out" 2>"$tmp/err"
  local rc=$?
  if [ "$rc" -ne 0 ]; then bad "$name (exit $rc)"; return; fi
  if [ -s "$tmp/err" ]; then bad "$name (stderr not empty)"; return; fi
  if ! grep -q '^usage: ' "$tmp/out"; then bad "$name (stdout lacks usage:)"; return; fi
  if [ -n "$needle" ] && ! grep -q -- "$needle" "$tmp/out"; then bad "$name (stdout lacks '$needle')"; return; fi
  ok "$name"
}

expect_version() {
  local name=$1 prog=$2; shift 2
  "$@" >"$tmp/out" 2>"$tmp/err"
  local rc=$?
  if [ "$rc" -ne 0 ]; then bad "$name (exit $rc)"; return; fi
  if [ -s "$tmp/err" ]; then bad "$name (stderr not empty)"; return; fi
  if [ "$(wc -l <"$tmp/out")" -ne 1 ]; then bad "$name (not one line)"; return; fi
  if ! grep -q "^$prog " "$tmp/out"; then bad "$name (wrong program name)"; return; fi
  ok "$name"
}

expect_error() {
  local name=$1 want=$2 needle=$3; shift 3
  "$@" >"$tmp/out" 2>"$tmp/err"
  local rc=$?
  if [ "$rc" -ne "$want" ]; then bad "$name (exit $rc, want $want)"; return; fi
  if [ -s "$tmp/out" ]; then bad "$name (stdout not empty)"; return; fi
  if ! grep -q '^error: ' "$tmp/err"; then bad "$name (stderr lacks error:)"; return; fi
  if [ -n "$needle" ] && ! grep -q -- "$needle" "$tmp/err"; then bad "$name (stderr lacks '$needle')"; return; fi
  if grep -Eq 'Vulkan|vulkan|GPU|bc_device_open' "$tmp/err"; then bad "$name (touched GPU before argument validation)"; return; fi
  ok "$name"
}

# Top-level help, help command and no arguments go to stdout with exit 0.
expect_help "bcpp --help" "lfm3-agents" "$BCPP" --help
grep -q -- '--kv-q8' "$tmp/out" || bad "top help lacks --kv-q8"
grep -q -- '--tools' "$tmp/out" || bad "top help lacks --tools"
grep -q -- '--version' "$tmp/out" || bad "top help lacks --version"
expect_help "bcpp -h" "usage: " "$BCPP" -h
expect_help "bcpp help" "lfm3-agents" "$BCPP" help
expect_help "bcpp (no args)" "d1 MODEL" "$BCPP"
expect_help "bcpp help lfm3" "lfm3 MODEL" "$BCPP" help lfm3
expect_help "bcpp help d1" "--set-size" "$BCPP" help d1
expect_help "bcpp help lfm3-agents" "--prefix FILE" "$BCPP" help lfm3-agents
expect_help "bcpp help generate" "--chat-template" "$BCPP" help generate
expect_help "bcpp help agents" "--demo" "$BCPP" help agents

# argv[0] basename is used in usage and version text.
ln -s "$(cd "$(dirname "$BCPP")" && pwd)/$(basename "$BCPP")" "$tmp/custom-bcpp"
expect_help "argv0-aware help" "usage: custom-bcpp " "$tmp/custom-bcpp" --help
expect_version "argv0-aware version" "custom-bcpp" "$tmp/custom-bcpp" --version
expect_version "bcpp --version" "bcpp" "$BCPP" --version
expect_version "bcpp -V" "bcpp" "$BCPP" -V

# Per-command help prints usage for the command and touches no GPU.
expect_help "selfcheck --help" "selfcheck" "$BCPP" selfcheck --help
expect_help "info --help" "info MODEL" "$BCPP" info --help
expect_help "tokenize --help" "tokenize MODEL FILE" "$BCPP" tokenize --help
expect_help "generate --help" "--json" "$BCPP" generate --help
expect_help "lfm3 --help" "--kv-q8" "$BCPP" lfm3 --help
expect_help "lfm3 -h" "--tools FILE" "$BCPP" lfm3 -h
expect_help "lfm3 MODEL --help" "--cache-dir DIR" "$BCPP" lfm3 model.gguf --help
expect_help "lfm3-agents --help" "--suffixes FILE" "$BCPP" lfm3-agents --help
expect_help "d1 --help" "--state-file FILE" "$BCPP" d1 --help
expect_help "agents --help" "--demo" "$BCPP" agents --help

# Invalid commands and incomplete argument lists exit 2 with a short stderr line.
expect_error "unknown command" 2 "unknown command" "$BCPP" nope
expect_error "help unknown command" 2 "unknown command" "$BCPP" help nope
expect_error "info missing model" 2 "info needs a MODEL" "$BCPP" info
expect_error "tokenize missing file" 2 "tokenize needs MODEL and FILE" "$BCPP" tokenize model.gguf
expect_error "generate missing model" 2 "generate needs a MODEL" "$BCPP" generate
expect_error "generate missing prompt" 2 "needs --prompt TEXT or --file PROMPT" "$BCPP" generate model.gguf
expect_error "generate missing -n" 2 "generate needs -n N" "$BCPP" generate model.gguf --prompt hi
expect_error "generate bad sampling value" 2 "--temp wants a number" "$BCPP" generate model.gguf --prompt hi -n 2 --temp bad
expect_error "generate unknown option" 2 "unknown option --bogus" "$BCPP" generate model.gguf --prompt hi -n 2 --bogus x
expect_error "agents missing model" 2 "agents needs a MODEL" "$BCPP" agents
expect_error "agents missing prefix" 2 "agents needs --prefix FILE" "$BCPP" agents model.gguf --suffixes s.json -n 1
expect_error "lfm3 missing model" 2 "lfm3 needs a MODEL" "$BCPP" lfm3
expect_error "lfm3 option before model" 2 "MODEL path before options" "$BCPP" lfm3 --bogus
expect_error "lfm3 missing prompt" 2 "needs --prompt TEXT or --file FILE" "$BCPP" lfm3 model.gguf
expect_error "lfm3 missing -n" 2 "lfm3 needs -n N" "$BCPP" lfm3 model.gguf --prompt hi
expect_error "lfm3 n zero" 2 "-n must be 1 or more" "$BCPP" lfm3 model.gguf --prompt hi -n 0
expect_error "lfm3 prompt and file" 2 "only one of --prompt or --file" "$BCPP" lfm3 model.gguf --prompt hi --file p.txt -n 1
expect_error "lfm3 bad -n" 2 "-n wants a number" "$BCPP" lfm3 model.gguf --prompt hi -n abc
expect_error "lfm3 unknown option" 2 "unknown option --bogus" "$BCPP" lfm3 model.gguf --prompt hi -n 2 --bogus x
expect_error "lfm3 bad temp" 2 "--temp wants a number" "$BCPP" lfm3 model.gguf --prompt hi -n 2 --temp x
expect_error "lfm3 ctx zero" 2 "at least 1 token" "$BCPP" lfm3 model.gguf --prompt hi -n 1 --ctx 0
expect_error "lfm3 chat-only flags" 2 "need --chat" "$BCPP" lfm3 model.gguf --prompt hi -n 1 --no-think
expect_error "lfm3-agents missing model" 2 "lfm3-agents needs a MODEL" "$BCPP" lfm3-agents
expect_error "lfm3-agents missing prefix" 2 "lfm3-agents needs --prefix FILE" "$BCPP" lfm3-agents model.gguf --suffixes s.json -n 1
expect_error "lfm3-agents missing suffixes" 2 "lfm3-agents needs --suffixes FILE" "$BCPP" lfm3-agents model.gguf --prefix p.txt -n 1
expect_error "lfm3-agents missing -n" 2 "lfm3-agents needs -n N" "$BCPP" lfm3-agents model.gguf --prefix p.txt --suffixes s.json
expect_error "lfm3-agents n zero" 2 "-n must be 1 or more" "$BCPP" lfm3-agents model.gguf --prefix p.txt --suffixes s.json -n 0
expect_error "lfm3-agents unknown option" 2 "unknown option --bogus" "$BCPP" lfm3-agents model.gguf --prefix p.txt --suffixes s.json -n 1 --bogus x
expect_error "d1 missing model" 2 "d1 needs a MODEL" "$BCPP" d1
expect_error "d1 missing request" 2 "d1 needs --request FILE" "$BCPP" d1 model.gguf
expect_error "d1 state options exclusive" 2 "only one of --state or --state-file" "$BCPP" d1 model.gguf --request r.json --state a --state-file b
expect_error "d1 bad set size" 2 "must be positive" "$BCPP" d1 model.gguf --request r.json --set-size 0
expect_error "d1 unknown option" 2 "unknown option --bogus" "$BCPP" d1 model.gguf --request r.json --bogus x
expect_error "d1 missing request file" 1 "cannot read" "$BCPP" d1 model.gguf --request missing-request.json
expect_error "lfm3 missing prompt file" 1 "cannot read" "$BCPP" lfm3 model.gguf --file missing-prompt.txt -n 1
expect_error "lfm3 missing tools file" 1 "cannot read" "$BCPP" lfm3 model.gguf --chat --prompt hi -n 1 --tools missing-tools.json
expect_error "generate missing prompt file" 1 "cannot read" "$BCPP" generate model.gguf --file missing-prompt.txt -n 1
expect_error "info missing model file" 1 "cannot read" "$BCPP" info missing-model.gguf

# Server binary checks when built.
if [ -x "$SERVER" ]; then
  expect_help "server --help" "generic models only" "$SERVER" --help
  expect_help "server -h" "usage: " "$SERVER" -h
  expect_help "server no args" "--kv-cache-dir" "$SERVER"
  expect_version "server --version" "llama-blood-server" "$SERVER" --version
  expect_error "server option before model" 2 "MODEL must come before options" "$SERVER" --port 1
  expect_error "server unknown option" 2 "unknown option --bogus" "$SERVER" model.gguf --bogus x
  expect_error "server missing value" 2 "needs a value" "$SERVER" model.gguf --ctx
  expect_error "server bad port" 2 "--port wants a whole number" "$SERVER" model.gguf --port nope
  expect_error "server missing model file" 1 "cannot read" "$SERVER" missing-model.gguf
else
  echo "skip server checks ($SERVER not built)"
fi

if [ "$status" -eq 0 ]; then
  echo "CLI UX PASS"
else
  echo "CLI UX FAIL" >&2
fi
exit "$status"
