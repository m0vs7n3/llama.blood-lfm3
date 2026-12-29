# d1-2B (LiquidAI/d1-2B) — Decision-Model Specification

This document summarizes the model architecture, attention/packing semantics, answer
readout, calibration, and JSON output shapes implemented by `bcpp d1` (`src/d1.blood` and
`src/d1_parse.blood`).

## 1. Backbone and "One Forward Pass"

`d1-2B` is the `LFM3-VL-2B` backbone post-trained with a decision objective. The GGUF
contains the 287 standard LFM3 backbone tensors (no decision-specific tensors):

- 24 layers: 13 short-conv (`0,1,3,5,7,9,11,13,15,17,19,21,23`), 5 sliding-window
  attention (`4,8,12,16,20`, window 256), 6 full-attention (`2,6,10,14,18,22`).
- Hidden size 2048, FFN 7680 (SwiGLU), 16 query heads / 4 KV heads, `head_dim` 128,
  vocabulary 128,000, sandwich RMSNorm (`eps = 1e-5`), tied embeddings
  (`token_embd.weight` reused as the output head; no `output.weight`).
- RoPE: full-attention uses base `1e6` with partial rotary factor `0.5` (zero tail);
  sliding-window uses base `1e4` with full RoPE.

An answer is the next-token distribution (or final normalized hidden state for pointer
reads) at chosen prompt positions — never generated text.

## 2. Attention Modes and Packing (`d1_attention = "set"`)

Each token carries a `scope`: `0` = state/prefix, `1..N` = question index in the packed
set.

### Full-attention layers (2, 6, 10, 14, 18, 22) — bidirectional

For query `q` and key `kv` with state length `s`:

```text
allowed = (q < s) | (kv < s) | (scope[q] == scope[kv])
```

- State tokens (`scope = 0`) attend bidirectionally to all state tokens and all questions.
- Question `k` tokens attend all state tokens and all tokens of question `k`, not other
  questions.

### Sliding-window attention layers (4, 8, 12, 16, 20) — causal only

Scope is ignored; attention is causal with window 256:

```text
allowed(i, j) = (j <= i) && (i - j < 256)
```

### Short-convolution layers (13 layers) — causal over the packed sequence

7-tap causal depthwise convolution over the entire packed sequence (left zero-padded at
position 0). Preserve question order because order is part of the output.

### Packing

Given `prefix` (rendered state up to and including `QUESTION:\n` for the first question)
and per-question suffixes `suffix(q_k)`:

```text
ids   = tokenize(prefix + suffix(q0))
scope = [0]*state_len + [1]*(len(ids) - state_len)
for k = 1..N-1:
    own    = tokenize(("QUESTION:\n" if state is not None else "") + suffix(qk))
    ids   += own
    scope += [k + 1] * len(own)
```

Questions are packed in chunks of `set_size` (default 16, from `d1_set_size`). Because the
short-conv has no per-sequence reset, one packed sequence runs per forward pass.

## 3. Answer Readout and Calibration

### Slot positions

- **Non-typed** (`noul`, single `choice`, `score`): one slot at the last token of the
  question suffix (`</think>`, token id 124902). Logits come from `Hnorm @ token_embd^T`.
- **Typed** (`multiple` choice, `number`/estimate, `box`, `boxes`, `text`, `date`,
  `number` read from state): read at marker colon tokens (or offset 0 for estimate).
  Code slots use LM-head logits; read slots use the final normalized hidden state
  `Hnorm[slot]` as a pointer query.

Typed readouts never apply temperature; their probabilities are calibrated by
piecewise-linear monotone tables stored in GGUF metadata under
`lfm3.decision.calibration.<name>` (`found:text`, `found:number`, `found:date`,
`found:box`, `box`, `estimate`, `multiple`, `found:boxes`, `boxes`).

### Non-typed probabilities

1. Max-pool over each option's token forms (`score(g) = max_{t in g} L[t]`):
   - `noul`: yes `[11683, 12447]`, no `[2243, 4547, 19598]` (true first, false second).
   - `score`: digit tokens `0..9` (`24..33`).
   - `choice`: alias code `c` (`A..Z`, then `AA, AB, ...`) plus `" " + c` if single-token.
2. Apply temperature `T` from `lfm3.decision.temperature.<type>` (default `1.0`).
3. Softmax per question: `p_i = softmax_i(s_i / T)`.

## 4. Quick Reference: Output JSON Shapes

```json
noul:      {"type":"noul","noul":p_yes}
choice:    {"type":"choice","choice":key,"confidence":pmax,"probabilities":{key:p}}
score:     {"type":"score","score":level,"confidence":pmax,"probabilities":{"0":p0,...},"legend":{"0":txt,...}}
multiple:  {"type":"choice","choices":[keys p>=.5],"probabilities":{key:p}}
number:    {"type":"number","number":median,"interval":[p10,p90],"unit":unit}
box:       {"type":"box","box":{"top":..,"bottom":..,"left":..,"right":..} | null,"found":f,"confidence":c}
boxes:     {"type":"boxes","boxes":[{"box":..,"found":..,"confidence":..}],"count":n,"at_least":bool,"presence":[...]}
read:      {"type":t, t:value, "span":[a,b]|null, "found":f, "text":raw? (non-text), "path":...?,"unit":...?}
```

## 5. Verification

Reference request fixtures and expected outputs live under `tests/fixtures/d1/`
(`req1_choice_noul.json`, `req2_score.json`, `req3_number.json`, `req4_date_text.json`).
Pure parser/readout unit tests live in `src/d1_tests.blood` and run without weights via
`blood test src -k d1 --release`.
