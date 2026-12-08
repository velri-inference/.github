# Velri Inference

**[Website](https://velri-inference.github.io/)** · **[llms.txt](https://velri-inference.github.io/llms.txt)** · **[llms-full.txt](https://velri-inference.github.io/llms-full.txt)**

**Velri** is an open-source ecosystem for native neural-network and LLM inference, built around three focused repositories: a **pure C23 inference engine**, a standalone **C23 + GLSL 460 / SPIR-V 1.6 compute library** targeting **CPU and Vulkan 1.3**, and **VTQ** (*Velri Trellis Quant*), a hardware-co-designed trellis weight quantization format (`1.5–6.0 bpw`).

> **Stack at a glance:** Pure C23 public API & engine internals · Portable multi-ISA C23 CPU kernels (x86-64 `base` / AVX2 / AVX-512 / BF16 `vdpbf16ps` / VNNI, ARM64, RISC-V 64) · Build-time AOT GLSL 460 → Vulkan 1.3 / SPIR-V 1.6 (`glslc` / `glslangValidator` + `spirv-val`) · Zero Python, PyTorch, CUDA, LLVM, or shader compiler at runtime · `0 B` hot-path allocations.

---

## Repositories

| Repository | Description | Highlights | License |
| :--- | :--- | :--- | :---: |
| **[`velri`](https://github.com/velri-inference/velri)** | Native C23 LLM inference engine designed for VRAM offloading | Public C23 API (`Context`, `Model`, `Program`, `Session`, `BatchEngine`), cascading JSON placement, spec-compliant 4-model C23 tokenizer (`BPE`/`Unigram`/`WordPiece`/`WordLevel`, `0` mismatches vs HF `tokenizers` across 40 tokenizers), `O_DIRECT` disk streaming, UNIX CLI & zero-dep OpenAI HTTP/SSE server (`apps/oai/`), `0 B` hot-path allocations | **MIT** |
| **[`velri-lib`](https://github.com/velri-inference/velri-lib)** | Standalone C23 tensor, execution graph, semantic region, and compute library (`VelriLib::velri`) | 59 portable multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512` + `vdpbf16ps` BF16 + VNNI W8A8), 117 `spirv-val`-verified Vulkan 1.3 GLSL 460 → SPIR-V 1.6 shaders (`CoopMat` + Split-K, FlashAttention-2, Split-KV, fused LayerNorm+Linear), Linux/Windows/Android/macOS cross-compilation | **MIT** *(in `velri`)* / **GPLv3** |
| **[`vtq-research`](https://github.com/velri-inference/vtq-research)** | **VTQ** (*Velri Trellis Quant*, `.vtq` v2) hardware-co-designed `16×256` trellis weight quantization (`1.5–6.0 bpw`) | Tail-biting Ungerboeck TCQ, Outer-DCT rotation for non-power-of-two MoE widths, single-source multi-ISA C23 CPU (`base`/`avx2`/`avx512`, up to `2.99 TFLOPS`) & `0 B` VRAM scratch Vulkan CoopMat F16 tile-dequantization (`36/36` neutral-calibration KLD wins vs EXL3 & GGUF) | **GPLv3** |

---

## Verified Headline Benchmarks

### Stage 10 End-to-End Session Roofline (`velri` `bench_session --roofline`)

Measured against live hardware ceilings calibrated before each run (`STREAM Read/Copy` for decode, per-dtype `GEMM` for prefill; `0 B` hot-path allocations):

| Workload | Hardware / Backend | Decode (`ms/tok`, `%STREAM`) | Prefill (`TFLOPS`, `%PeakGEMM`) |
| :--- | :--- | :---: | :---: |
| **GPT-2-XL 1.5B F32** (`p128–p512`) | NVIDIA RTX 5070 Ti (Vulkan 1.3) | **`8.74–9.21 ms`** (`114 tok/s`, **`90.4%–90.7%`**) | `15.2–19.1 TFLOPS` (`78.5%` at `p512`) |
| **GPT-2-XL 1.5B F32** (`p64–p512`) | AMD Ryzen 9 9950X (16c, CPU) | **`94.4–99.1 ms`** (`66.1–66.5 GB/s`, **`93.2%–99.1%`**) | **`3.65 TFLOPS`** (**`92.4%`** at `p512`) |
| **Large Llama F32 / F16 / BF16** (`ctx 64–2048`) | NVIDIA RTX 5070 Ti (Vulkan 1.3) | **`94.0%–99.6%`** STREAM (`755–790 GB/s`) | **`75.0 TF`** F16 (**`93.6%`**) · **`72.5 TF`** BF16 (**`91.1%`**) |
| **Large Llama F32 / F16 / BF16** (`ctx 64–2048`) | AMD Ryzen 9 9950X (16c, CPU) | **`94.1%–102.7%`** STREAM (`66.0–68.6 GB/s`) | **`4.40–4.71 TFLOPS`** (`102.5%–107.2%`) |
| **Large Llama W8A8** (`ctx 64–2048`) | RTX 5070 Ti / Ryzen 9 9950X | **`977 tok/s`** (`91.7%`) / **`90 tok/s`** (`100.2%`) | **`158.7 TF`** (`110.6k tok/s`) / **`12.8 TF`** |
| **TinyLlama-1.1B W8A8 Decode (64 tokens)** | RTX 5070 Ti / Ryzen 9 9950X | **`563.16 tok/s`** / **`61.07 tok/s`** (`91.57%`) | [EN](https://github.com/velri-inference/velri/blob/main/docs/performance/decode64/README.EN.md) · [RU](https://github.com/velri-inference/velri/blob/main/docs/performance/decode64/README.md) |

### Dense Compute Kernels (`velri-lib`, `bench_cpu` & `bench_vulkan`)

| Benchmark | Hardware / Backend | Measured Result |
| :--- | :--- | :---: |
| **CPU Float GEMM (`1024×4096×4096`)** | AMD Ryzen 9 9950X (16c, C23 multi-ISA) | **`4.36 TFLOPS`** (FP32) · **`4.49 TFLOPS`** (F32×BF16) · **`2.03 TFLOPS`** (FP64) |
| **CPU BF16 GEMM (`1024×4096×4096`)** | AMD Ryzen 9 9950X (16c, AVX-512 `vdpbf16ps`) | **`8.64–8.78 TFLOPS`** (`79.2%` BF16 VNNI peak) |
| **CPU W8A8 GEMM (`1024×4096×4096`, packed)** | AMD Ryzen 9 9950X (16c, AVX-512 VNNI) | **`18.16 TOPS`** (`82.0%` VNNI peak), exact mod $2^{32}$ |
| **Vulkan GEMV (`14336×4096`)** | NVIDIA RTX 5070 Ti (Vulkan 1.3) | **`790–800 GB/s`** (`97.0%–98.2%` of `814 GB/s` Read BW) |
| **Vulkan GEMM (`512×14336×4096`)** | NVIDIA RTX 5070 Ti (Vulkan 1.3) | **`25.14 TF`** (FP32) · **`86.78 TF`** (CoopMat F16, **`90.5%`** sil.) · **`86.35 TF`** (BF16, **`90.3%`**) · **`236.5 TOPS`** (W8A8 `512×4096²`) |
| **VTQ Trellis `16×256` (`4096×4096`, `0 B` scratch)** | Ryzen 9 9950X (C23 AVX-512) / RTX 5070 Ti (Vulkan) | **`2.99 TFLOPS`** (`5.74 ms` at `T=512`) / **`0.27–0.72 ms`** (`0 B` VRAM scratch) |

### Weight Quantization (`vtq-research` — `.vtq` v2 vs `EXL3` vs `GGUF`)

Domain-neutral calibration (`wikitext-2-raw-v1` `train`), evaluated end-to-end across 3 disjoint traces (`nemotron`, `multilingual`, `wikitext2`) and 4 bitrates (`2.5, 3.5, 4.5, 6.0` bpw):

| Model | Architecture | VTQ vs EXL3 KLD | VTQ vs EXL3 Quant Speed | Full Tables |
| :--- | :--- | :---: | :---: | :--- |
| **`Llama-3.1-8B-Instruct`** | Dense 8B GQA | **`−15%..−22%`** lower KLD (`12/12` wins) | **`1.5×–3.3×`** faster (`2.1×` suite) | [EN](https://github.com/velri-inference/vtq-research/blob/main/docs/EN/paper-benchmarks.md) |
| **`gemma-4-26B-A4B-it`** | 128-Expert MoE (`I=704`) | **`−47%..−58%`** lower KLD (`12/12` wins) | **`3.0×–4.2×`** faster at `2.5–4.5` bpw (`2.2×` suite) | [EN](https://github.com/velri-inference/vtq-research/blob/main/docs/EN/paper-benchmarks.md) |
| **`Qwen3.6-35B-A3B`** | 256-Expert Hybrid MoE | **`−16%..−33%`** lower KLD (`12/12` wins) | **`1.3×–5.1×`** faster (`2.8×` suite) | [EN](https://github.com/velri-inference/vtq-research/blob/main/docs/EN/paper-benchmarks.md) |

---

## Note on Naming & History

- **Velri** is implemented in **pure C23 + GLSL 460 / SPIR-V 1.6 AOT** (not Rust/CUDA, and migrated completely off Khronos Slang in December 2026).
- **VTQ** (`.vtq` v2) supersedes the earlier `LTQ` and `.liqk` quantization research prototypes.
- Maintained by **Vemloir** under [velri-inference](https://github.com/velri-inference).
