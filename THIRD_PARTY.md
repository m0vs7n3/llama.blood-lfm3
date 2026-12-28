# Third-party code and credits

This repository is a fork of [`llama.blood`](https://github.com/Heman10x-NGU/llama.blood)
(MIT, Copyright (c) 2026 Hemant). Fork additions — LFM3/d1-2B support, Vulkan
backend extensions, server work and QA scripts — are released under the same
MIT License (see `LICENSE`).

## blood-metal Objective-C shim

`src/metal_bridge.m` follows the design of blood-metal's Objective-C shim (error text kept per
thread, retained handles passed as `uint64_t`). Its license:

MIT License

Copyright (c) 2026 blood-metal contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Acknowledgements and references

- **llama.blood** (https://github.com/Heman10x-NGU/llama.blood, MIT): upstream base
  engine (Blood + Metal, llama.cpp in pure Blood) that this fork extends with LFM3 support and a Vulkan backend.
- **BloodLFM** (https://github.com/shanmukh05/BloodLFM, MIT): independent pure-Blood
  LFM3 CPU engine; used as a reference for chat-template cross-checks in
  `tests/check_lfm3_template_crosscheck.py`. No code is copied from it.
- **Dory2 Vulkan work** in the llama.blood family (by neon): design inspiration for
  zero-copy `VK_EXT_external_memory_host` weight import and the Q8_0 KV cache layout.
  The kernels and bridge code here were written independently for LFM3.
- **Vulkan headers** (`src/vulkan/vulkan.h`): Khronos Vulkan API headers, Apache-2.0;
  see the header for the upstream notice. `package.lock` pins Blood packages (`gguf`,
  `http`, `schedule`, `tls`, `tls.io`) from `anomalyco/blood` v0.0.22.

## LiquidAI LFM3 / d1 model compatibility

The LFM3, LFM3-Cyber, and d1-2B inference code and the d1-2B decision prompt/readout
implementation follow the publicly released LiquidAI model definitions and specification.
LiquidAI's model weights and the d1-2B reference implementation are distributed under the
LFM Open License v1.0; a copy of that license is in `LFM_OPEN_LICENSE.txt`. No model weights
are bundled in this repository; users download the GGUF files from LiquidAI directly.
