# RDNA3 INT4 speed path for Qwen3.8-27B, ported to current llama.cpp

> **This project has moved to [22Caught/llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4)** (branch `qwen38-port`), a GitHub fork of Sachin Mahesh's original repository. It has the same port as ready-to-build source, this patch, the setup guide, and an issue tracker. This repository is kept so existing links keep working, and its patch and guide are updated together with the fork.

A patch that brings **Sachin Mahesh's rotated GPTQ INT4 inference path for the AMD Radeon RX 7900 XT** onto a recent llama.cpp (commit [`557d166`](https://github.com/ggml-org/llama.cpp/commit/557d16642f31c0de2a1781b6b5a2d9ab403e83c3), Dec 15, 2026), together with a step-by-step setup guide for making the model file and running it. This is the **December 15, 2026 revision**; see [what changed](#revision-of-december-15-2026).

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

## Revision of December 15, 2026

This is a new revision of the port, dated December 15, 2026. The first revision (November 2026) was built on llama.cpp `f8caa5e` (Nov 19, 2026). This one moves to llama.cpp `557d166` (Dec 15, 2026), takes out the parts that llama.cpp now does itself, and keeps only what it still lacks. The patch went from 37 files and about 5,400 added lines to 25 files and about 4,300. The November revision is in this repository's history.

**Taken out, because llama.cpp now does these itself:**

- the one-launch attention q/k norm, RoPE and KV-cache write
- the gated-delta-net convolution fusion
- the gated-delta-net decode kernel, with its q/k norm, gate and state-row folds
- the matvec + residual-add fusion in decode
- batched input uploads (`GGML_CUDA_BATCH_INPUTS`)
- the fork's extra gated-delta-net tests (llama.cpp's own tests now cover the same cases)

**Left out for now:** five smaller decode fusions that were built on fork fusions llama.cpp has since replaced (the convolution inside the qkv matvec, the z projection sharing the qkv launch, the alpha/beta projections inside the gated-delta-net kernel, the q/k/v projections in one launch, and the decode attention combine). Bringing them back needs new kernel work. Estimated cost: 3-4% of decode speed.

**Added or changed:**

- The chunked gated-delta-net prefill kernel now works with llama.cpp's new speculative-decoding replay (used with a draft model or MTP, not with n-gram drafting), steps aside where llama.cpp's own chunked kernel runs, and writes the right place when one batch holds several sequences longer than 1,024 tokens.
- Safeguards for llama.cpp's new features: rotated INT4 weights never receive its new pre-converted activations (they are not rotated, so they would give wrong output), and the INT4 fusions keep their inputs from being overwritten while they still read them.
- The INT4 matvec stops with an error on fusions it cannot do, instead of computing wrong results, and the RDNA3 attention kernel steps aside for llama.cpp's sparse-attention input.
- Fixes from a review of this revision: the launch scripts no longer force the INT4 path on (the model loader turns it on only for rotated INT4 files, so ordinary models run normally through the scripts), no double rotation when `GGML_INT4_INPLACE=0`, a per-thread fusion cache, and the server launcher no longer asks for llama.cpp's automatic fitting (with every layer kept on the GPU it could not act, and only logged a warning).
- Multilingual calibration is now optional. English WikiText is the default calibration text, as in the original fork, so the setup suits English and general use as it stands; the multilingual mix and translation pairs are an extra step for anyone working in other languages.
- `verify.sh --switches` times only the speedups that remain.

**Kept from the November revision:** the INT4 WMMA kernels, the RDNA3 prefill attention kernel with Q8 cache support, the small prefill matmul (now for prefill only), the IQ4_XS head cache, the calibration and GPTQ options, the check scripts, and Qwen3.5-4B and 9B support.

**Gained from the newer llama.cpp:** a Q8 attention kernel tuned for RDNA (faster writing with a Q8 cache at long context), faster model loading on ROCm, leaner checkpoints for long conversations, and the fix for a compiler crash with LLVM 21.

## What this repository contains

| File | What it is |
|---|---|
| [`rdna3-int4-qwen27b.patch`](rdna3-int4-qwen27b.patch) | The port: 25 files, about 4,300 added lines (including the check scripts and calibration tools), for llama.cpp commit `557d166` only |
| [`docs/SETUP.md`](docs/SETUP.md) | Full guide: build, make the rotated INT4 model, benchmark, serve, accuracy settings, troubleshooting |
| [`LICENSE`](LICENSE) | MIT license, the same one llama.cpp and the fork use |

The patch contains:

- **From the fork, carried forward:** the INT4 WMMA kernels, the RDNA3 prefill flash-attention kernel, the chunked gated-delta-net prefill kernel (upstream still doesn't use its own on the RX 7900 XT), the small bf16 matmul for prompt processing, the decode fusions upstream lacks, the optional IQ4_XS output-head cache, the launch scripts (`examples/rdna3-int4/`) and the quantization tools (`tools/rdna3-int4-quant/`). The fork's unrelated Ossicle audio work is left out.
- **Left to upstream llama.cpp,** which now does these itself: the fused attention norm, RoPE and cache write; the gated-delta-net convolution and decode kernel with their folded steps; the residual add in decode; and batched input uploads.
- **Left out for now:** five smaller decode fusions that were built on fork fusions upstream replaced. By estimate they cost 3-4% of decode speed.
- **Added in this port:**
  - Q8_0 KV-cache support in the RDNA3 prefill attention kernel, so long contexts keep the speedups
  - optional multilingual GPTQ calibration (`mix_calib.py`), with translation pairs (`make_pairs.py`) and a bigger English share for translation work; English WikiText stays the default
  - optional `--act-order` and `--sequential` GPTQ, and long calibration samples kept in system RAM
  - an 8-bit output-layer option (`--embd q8_0`)
  - removal of hard-coded paths
  - launcher settings for cache type, context size, checkpoints and model name
  - preflight and verification scripts, for Qwen3.8-27B and the fork's original Qwen3.5-4B and 9B

Every change from the fork is listed in the guide's [change table](docs/SETUP.md#what-changed-versus-the-original-fork).

## Quick start

You need Linux, a recent ROCm (clang from LLVM 19 or newer), an RX 7900 XT, about 140 GB of disk and 32 GB of RAM. The full procedure is in [`docs/SETUP.md`](docs/SETUP.md). In outline:

```bash
git clone https://github.com/22Caught/rdna3-int4-qwen38-port ~/rdna3-int4-qwen38-port
git clone https://github.com/ggml-org/llama.cpp llama.cpp-int4 && cd llama.cpp-int4
git checkout 557d16642f31c0de2a1781b6b5a2d9ab403e83c3
git apply ~/rdna3-int4-qwen38-port/rdna3-int4-qwen27b.patch
examples/rdna3-int4/preflight.sh   # checks your machine and files
# then: build for gfx1100, make the rotated INT4 GGUF, and run examples/rdna3-int4/verify.sh (SETUP.md steps 2-5)
```

The speedup only works with a specially prepared model file (Hadamard-rotated, GPTQ INT4). The guide's Step 3 makes it from the official Qwen3.8-27B weights. Expect an overnight run with the accuracy settings.

The patch applies only to commit `557d166`. A newer llama.cpp needs the patch re-ported, and a new model generation needs the quantization redone.

## What was tested

The port was prepared without access to an AMD GPU:

- **Done:**
  - Every changed GPU source file type-checks for gfx1100 (host and device side) against stand-in ROCm headers. A deliberate mistake planted in each new piece of code was caught, so the check really compiles it.
  - The whole tree builds and links on the CPU, including the server, benchmark, perplexity tool and backend tests, and the model loader recognises a rotated INT4 file.
  - The head-cache tool builds, and the quantization tools work with the newer GGUF Python library.
  - The GPTQ maths tests pass, and with default options the GPTQ script reproduces the original script's output bit for bit.
  - The preflight and verification scripts pass their tests against stand-in tools.
  - The patch applies cleanly to a fresh `557d166` checkout.
- **Not done:** any GPU run. Speed, output correctness, and whether each fused kernel fires on the real model graph are unverified. `test-backend-ops` (SETUP.md step 2) and `verify.sh` (step 5) are how to check them. If you run them, results are welcome as an [issue](https://github.com/22Caught/llama.cpp-rdna3-int4/issues) in the new repository.

SHA-256 of `rdna3-int4-qwen27b.patch`: `8113e0d82645ffcabc3beb46399b0241e1c50d151dc15c5219baac4b6c97b3ca`

## How this was made

This port was produced with **AI assistance**. Claude (Anthropic's AI model) merged the fork's changes onto current llama.cpp, resolved the conflicts, wrote the additions and the guide, and reviewed the result. The repository owner ([22Caught](https://github.com/22Caught)) directed the work. The code has not been reviewed line by line by an experienced human GPU developer. Read it with that in mind.

llama.cpp's contribution rules allow AI-generated code, but the person submitting it must answer for every line and report measured results. This port has not run on a GPU or had a line-by-line human review, so it will not be submitted upstream. Please don't submit it there on this project's behalf.

## License

MIT, see [`LICENSE`](LICENSE). The patch modifies llama.cpp (Copyright (c) 2023-2026 The ggml authors) and includes code from Sachin Mahesh's fork, which is distributed under the same MIT license. Qwen3.8-27B is released by the Qwen team under its own license, and no model weights are included here.
