# Security policy

## Supported versions

| Version | Supported |
|---|:---:|
| `main` (latest commit) | yes |
| latest release tag, if any | yes |

Please reproduce findings on the latest `main` before reporting.

## Reporting a vulnerability

**Do not open a public issue for security problems.** Use GitHub's private
vulnerability reporting:

1. Open the repository's **Security** tab.
2. Click **Report a vulnerability** (GitHub Security Advisories).
3. Include affected commit/version, reproduction steps, impact and any
   suggested fix.

Reports are acknowledged on a best-effort basis; this is a volunteer project
with no bug-bounty program.

## Scope

In scope:

- Blood inference code and C bridges (`src/*.blood`, `src/*_bridge.c`,
  `src/metal_bridge.m`) and Vulkan compute shaders (`src/kernels/vulkan/*.comp`);
- GGUF model header/tensor parsing and memory-mapped weight handling;
- the HTTP server (`server/`): request parsing, Host/Origin/Content-Type
  checks, SSE streaming, path handling and the optional on-disk KV cache;
- build/test scripts and docs that could cause unsafe default behavior.

Usually out of scope:

- model output quality, hallucinations, refusals or prompt content;
- model weights and LiquidAI LFM model licensing (weights are not bundled);
- upstream Metal/CUDA/CPU backends for LFM3/d1 (untested on this fork; see
  README Known limits);
- local denial of service from running multiple model/GPU processes or loading
  untrusted model files on a machine you do not trust.

## Security model (defaults)

- `llama-blood-server` listens on `127.0.0.1` only (default port 8080).
- `Host` must be `127.0.0.1:<port>` or `localhost:<port>`; other `Host` headers
  and non-allowed `Origin` headers are rejected (403). `--allow-origin` adds an
  explicit browser origin.
- `POST` requests must use `Content-Type: application/json` (415 otherwise);
  request bodies are capped at 16 MiB.
- There is no built-in authentication or TLS. Do not expose the server to an
  untrusted network; use a local reverse proxy if remote access is required.
- `--kv-cache-dir` creates cache directories mode 0700 and files mode 0600;
  cached KV values can reveal prompts, so delete the directory to forget them.
- The LFM3 SSD checkpoint cache accepts only its canonical lowercase-hex
  shard and file names, refuses symlinks and non-regular entries on load, save,
  invalidate and eviction, ignores foreign files and directories, and evicts
  only canonical cache files.
- `tests/fetch_models_v2.sh` and `tests/make_models_v2.sh` use a restrictive
  umask, create private temporary files in the destination directory with
  cleanup traps, reject symlink or non-regular target and part paths, and
  publish the final file only after verification and atomic rename.
- CLI inference (`bcpp`) declares no network capability; only the separate
  server binary links the HTTP/TLS packages.
