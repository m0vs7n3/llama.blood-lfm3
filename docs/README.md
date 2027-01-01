# Documentation — llama.blood LFM3 (Vulkan)

## Core docs

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — module layout, backend/model support matrix, data flow, and files above the scanner LOC budget.
- [`LFM3.md`](LFM3.md) — LFM3-1.7B / Cyber architecture, zero-copy memory design, `--kv-q8`, build steps, benchmarks, and server usage.
- [`D1_SPEC.md`](D1_SPEC.md) — d1-2B (LFM3-VL-2B) decision-model backbone, attention/packing semantics, answer readout, calibration, and JSON shapes.
- [`VERIFICATION.md`](VERIFICATION.md) — build, unit test, parity, long-context, memory, benchmark, and server e2e verification evidence.
- [`BULLSHIT_ALLOW.md`](BULLSHIT_ALLOW.md) — reviewed allowlist entries for `tools/bullshit_scan.py` (with reason, owner, and expiry).
- [`../bench/README.md`](../bench/README.md) — current `bench_lfm3.py` commands, committed prompt fixtures, and legacy upstream bench files.

## Data and reference

- [`stats/lfm3_results.json`](stats/lfm3_results.json) — consolidated benchmark, memory, and parity metrics.
- [`stats/ponytail_metrics.json`](stats/ponytail_metrics.json) — code-size, Markdown, and duplication metrics.
- [`FROZEN.sha256`](FROZEN.sha256) — SHA-256 checksums for frozen test/gate files (do not edit).
- [`blood-ref/`](blood-ref/) — Blood language reference notes.

## Archive

Historical build/process reports moved out of the active docs root:

- [`archive/PLAN.md`](archive/PLAN.md)
- [`archive/GATE0.md`](archive/GATE0.md)
- [`archive/PONYTAIL_REPORT.md`](archive/PONYTAIL_REPORT.md)
