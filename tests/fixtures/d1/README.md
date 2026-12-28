# d1-2B request fixtures and expected answers

Each `req*.json` is a weight-free d1-2B decision request. The matching
`req*.expected.json` is the JSON answer returned by `bcpp d1 MODEL --request FILE
--ctx 4096` (d1-2B Q4_K_M, Vulkan, commit b037f29). No model weights are stored
in this directory.

Files cover choice + noul, score, number + estimate, and date + text readouts.
`input_tokens` in each expected file comes from the tokenizer for that request;
answers include calibrated probabilities/confidence and typed text/date/number
spans. Run with the d1 model:

```sh
./bcpp d1 MODEL --request tests/fixtures/d1/req1_choice_noul.json --ctx 4096
```

Compare the printed answer JSON with the corresponding `.expected.json`.
