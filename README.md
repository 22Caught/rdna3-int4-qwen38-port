# RDNA3 INT4 speed path for Qwen3.8-27B, ported to current llama.cpp

> **This project has moved to [22Caught/llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4)** (branch `qwen38-port`), a GitHub fork of Sachin Mahesh's original repository. It has the same port as ready-to-build source, this patch, the setup guide, and an issue tracker. This repository is archived and kept so existing links keep working.

A patch that brings **Sachin Mahesh's rotated GPTQ INT4 inference path for the AMD Radeon RX 7900 XT** onto a recent llama.cpp (commit [`f8caa5e`](https://github.com/ggml-org/llama.cpp/commit/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d), Nov 19, 2026), together with a step-by-step setup guide for making the model file and running it.

> **Status: experimental and not yet run on a GPU.** The port compiles for gfx1100 in a syntax check and its Python tools pass their tests, but nobody has measured its speed or output on real hardware yet. Treat every number below as the original author's measurement on his own build, not a result of this port. [What was and was not tested](#what-was-tested).

## Why I explored this

Watching the development of powerful LLMs, from things that could only run on a server to the point where they can run locally, has been very interesting. I sought out a way to maximize what I had on hand. I run a single RX 7900 XT, and I wanted Qwen3.8-27B to be fast enough for everyday use on my own hardware.

I plan to use it for reading and researching hundreds of long documents. These documents range from European to Mediterranean to Middle Eastern languages, ancient to modern. That work needs long context and accurate quoting, so this port adds:

- a Q8 cache that keeps the speedups with long documents
- calibration on those languages instead of English only
- settings that favor accuracy over raw speed

I've only been working with local AI models for a few months. Hopefully someone can benefit from this specific speed increase, the long context and the reinforced language variety.

## Credit: the original work

All of the core ideas, kernels and measurements come from **Sachin Mahesh** ([SILVERTHRONE32](https://github.com/SILVERTHRONE32)):

- Fork: [SILVERTHRONE32/llama.cpp-rdna3-int4](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4), branch `rdna3-int4` (this port starts from its commit `5e851d6`, Nov 4, 2026)
- Report: Sachin Mahesh, *Rotated GPTQ-INT4 WMMA Inference on the Radeon RX 7900 XT in Llama.cpp*, November 3, 2026, published in the fork under [`docs/rdna3`](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4/blob/rdna3-int4/docs/rdna3/README.md)

His approach stores the weights Hadamard-rotated and GPTQ-quantized to 4 bits, and multiplies them with RDNA3's native INT4 matrix instructions (`v_wmma_i32_16x16x16_iu4`). Many small decode steps are fused into single kernel launches, and dedicated RDNA3 kernels handle the attention and gated-delta-net layers. On his build he reports about 2,000 tokens/s prompt processing and 48-50 tokens/s generation for Qwen3.8-27B on one RX 7900 XT.

This repository is an independent port. It is **not affiliated with or endorsed by Sachin Mahesh or the llama.cpp project**. Please report problems with this port in the [new repository's issues](https://github.com/22Caught/llama.cpp-rdna3-int4/issues), not to them.

## What this repository contains

| File | What it is |
|---|---|
| [`rdna3-int4-qwen27b.patch`](rdna3-int4-qwen27b.patch) | The port: 37 files, about 5,400 added lines (including the check scripts and calibration tools), for llama.cpp commit `f8caa5e` only |
| [`docs/SETUP.md`](docs/SETUP.md) | Full guide: build, make the rotated INT4 model, benchmark, serve, accuracy settings, troubleshooting |
| [`LICENSE`](LICENSE) | MIT license, the same one llama.cpp and the fork use |

The patch contains:

- **From the fork, carried forward:** the INT4 WMMA kernels, RDNA3 flash-attention and gated-delta-net kernels, the decode fusions, the optional IQ4_XS output-head cache, the launch scripts (`examples/rdna3-int4/`) and the 27B quantization tools (`tools/rdna3-int4-quant/`). The fork's unrelated Ossicle audio work is left out.
- **Added in this port:**
  - Q8_0 KV-cache support in the RDNA3 prefill attention kernel and the decode cache-write fusion, so long contexts keep the speedups
  - multilingual GPTQ calibration (`mix_calib.py`)
  - optional `--act-order` and `--sequential` GPTQ, and long calibration samples kept in system RAM
  - an 8-bit output-layer option (`--embd q8_0`)
  - removal of hard-coded paths
  - launcher settings for cache type, context size, checkpoints and model name

Every change from the fork is listed in the guide's [change table](docs/SETUP.md#what-changed-versus-the-original-fork).

## Quick start

You need Linux, a recent ROCm (clang from LLVM 19 or newer), an RX 7900 XT, about 140 GB of disk and 32 GB of RAM. The full procedure is in [`docs/SETUP.md`](docs/SETUP.md). In outline:

```bash
git clone https://github.com/22Caught/rdna3-int4-qwen38-port ~/rdna3-int4-qwen38-port
git clone https://github.com/ggml-org/llama.cpp llama.cpp-int4 && cd llama.cpp-int4
git checkout f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d
git apply ~/rdna3-int4-qwen38-port/rdna3-int4-qwen27b.patch
# then: build for gfx1100, run test-backend-ops, make the rotated INT4 GGUF, benchmark (SETUP.md steps 2-5)
```

The speedup only works with a specially prepared model file (Hadamard-rotated, GPTQ INT4). The guide's Step 3 makes it from the official Qwen3.8-27B weights. Expect an overnight run with the accuracy settings.

The patch applies only to commit `f8caa5e`. A newer llama.cpp needs the patch re-ported, and a new model generation needs the quantization redone.

## What was tested

The port was prepared without access to an AMD GPU:

- **Done:**
  - Every changed GPU source file type-checks for gfx1100 (host and device side) against stand-in ROCm headers. The check was confirmed to catch deliberately inserted mistakes.
  - The CPU build of ggml, llama and `test-backend-ops` succeeds.
  - The head-cache tool builds.
  - The GPTQ maths tests pass, and with default options the GPTQ script reproduces the original script's output bit for bit.
  - The patch applies cleanly to a fresh `f8caa5e` checkout.
- **A review pass (Dec 3, 2026)** found and fixed three bugs: one in the decode attention combine, one in a gated-delta-net guard, and one in the calibration mixer.
- **Not done:** any GPU run. Speed, output correctness, and whether each fused kernel still fires on upstream's newer model graph are unverified. `test-backend-ops` (SETUP.md step 2) and the benchmark and perplexity checks (step 5) are how to verify them. If you run them, results are welcome as an [issue](https://github.com/22Caught/llama.cpp-rdna3-int4/issues) in the new repository.

SHA-256 of `rdna3-int4-qwen27b.patch`: `be1ab4111d2637b39dc3a27218d77a71eabd2dfb28c0e860aa154a09d3079a20`

## How this was made

This port was produced with **AI assistance**. Claude (Anthropic's AI model) merged the fork's changes onto current llama.cpp, resolved the conflicts, wrote the additions and the guide, and reviewed the result. The repository owner ([22Caught](https://github.com/22Caught)) directed the work. The code has not been reviewed line by line by an experienced human GPU developer. Read it with that in mind.

llama.cpp's contribution rules do not accept AI-written pull requests, so this patch will not be submitted upstream. Please don't submit it there on this project's behalf.

## License

MIT, see [`LICENSE`](LICENSE). The patch modifies llama.cpp (Copyright (c) 2023-2026 The ggml authors) and includes code from Sachin Mahesh's fork, which is distributed under the same MIT license. Qwen3.8-27B is released by the Qwen team under its own license, and no model weights are included here.
