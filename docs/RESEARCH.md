# Research notes

For material incorporated into Stoker, including the repacked llama.cpp tables, see [third-party notices](../THIRD_PARTY_NOTICES.md). The project summaries below describe the research phase.

State: 2026-12-24. Repositories read as shallow clones in `refs/` (not part of this git repository, nothing from them was executed).
"Reported" means: number of the source, not reproduced here.

## 1. OXIL (github.com/zach0028/oxil, commit 2d8d26e, Apache-2.0)
Rust server with hand-written Metal kernels for a few model families (Qwen4 35B-A3B, Mistral 5 Nano 95B, Glimmer 1.5, Qwen3).
What it really does, sorted by effect according to its own notes (`docs/DIRECT_METAL_ENGINE.md`, README):

| Idea | Reported effect | Depends on unified memory? | Use here |
|---|---|---|---|
| Lossless speculative decoding (DFlash block drafter, MTP head, suffix lookup) with cheap multi-token verification | 61 -> 102 t/s (`L=1` vs DFlash) | no | **main lever**, see 4 |
| Fused, model-specific kernels instead of a general operator graph; few command buffers; no allocation per token | verify step 51.8 -> 34.7 ms | no | yes: static command recording, fused norm+quantise |
| 4-bit KV cache (Walsh-Hadamard rotation + Lloyd-Max), sparse attention beyond 131K | 1M tokens in 43 GB | no | yes, later; matters more with 16 GB |
| KV and state snapshots on SSD, prefix and mid-context reuse | 500K tokens resume in 3.3 s | partly: zero-copy mmap into GPU memory | yes, but every byte crosses PCIe (28.8 GB/s measured) |
| Hot session pool, rewind ring for hybrid models | warm TTFT about 0.1 s | no | yes; state snapshots of the gated delta net are small (about 55 MB for the 9B model) |
| Embedding tables left in mmap ("PLE offload") | -10.7 GB RAM | reads single rows, works anywhere | yes: token embeddings already stay in system RAM |
| Models far larger than GPU memory simply fit | 95B MoE on 48 GB | **yes** | not transferable: 16 GB VRAM plus 32 GB RAM behind PCIe need expert placement and caching |
| CPU and GPU share buffers without copies | - | **yes** | replaced by the resizable BAR (CPU writes VRAM at 22 GB/s) and staging copies |

Caveats: only its author's M1 Max numbers; some comparisons use different prompt lengths and thermal states (disclosed in the README);
speeds depend on predictable code prompts.

## 2. llama.cpp (github.com/ggml-org/llama.cpp, commit b3c4781, MIT)
Vulkan backend with coopmat matmuls (`mul_mm.comp`), integer dot matvec (`mul_mat_vecq.comp`), MTP/DFlash/EAGLE3 speculation, replay-based rollback for recurrent layers.
Structural limits that a specialised engine can avoid:
- weights stay in the GGUF block layout (array of structures); kernels gather scattered fields;
- activations are quantised to 8 bits for the matvec path (numerical noise, see JOURNAL E-005);
- one descriptor/command recording pass per token (about 1 ms per token, measured by reference 3).

## 3. llamacpp-mtp-speculative-rdna3 (github.com/TimGasch/llamacpp-mtp-speculative-rdna3, commit 91487ae, MIT)
Careful study on the same card (llama.cpp b11284 plus patches). Reported and directly relevant:
- plain decoding of a 9B Q4_K_M model 89.6 t/s in llama-bench, about 73 % of the nominal bandwidth;
- MTP drafting with 3 tokens: 1.9x (Qwen3.5 9B) and 2.06x (Gemma 4 E4B), of which most is stock llama.cpp;
- cost of a k-token verification in stock: 11.4 ms (k=1), 18.4 (4), 62 (6), 97 (7), 23.6 (8), about 88 ms from 9 on. After its patches 13.1 (4), 28.4 (8);
- hence longer drafts do not pay in llama.cpp. **This is the opening for this project** (JOURNAL E-007);
- a smaller vocabulary for the draft head gave +21 %.

## 4. Papers and other engines
| Topic | Source | Relevance |
|---|---|---|
| DFlash block-diffusion drafter | arXiv 2602.06036; model card `z-lab/Qwen3.5-9B-DFlash` (Apache-2.0) | reported mean accept length 5.4-5.8 at block 8, 6.8-7.9 at block 16 on code and maths; one drafter pass per block |
| DFlash v2 in SGLang | lmsys.org blog, 2026-06-15 | reported 4.3x at concurrency 1 for a 397B model, features injected as KV |
| Speculative sampling | Leviathan et al. 2023, arXiv 2211.17192 | exact accept/reject rule |
| Lossless ANS compression of quantised weights inside GEMM | arXiv 2606.15789 (ISCA 2026) | entropy of int4 formats is below 4 bit; test with Q4_K data planned (E-010) |
| MoE offloading on local PCs | DALI arXiv 2602.03495, PreScope 2509.23638, expert cache 2512.16473, OSDI'26 2606.10493 | place hot experts in VRAM, compute cold ones on the CPU, stream weights only for prefill |
| KV compression | TurboQuant (as used by OXIL) | later |

Abstracts and cards were read, not every full text. Check details in the papers before building on them.

## 5. Primary documentation used for the kernels
- GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA": only 16x16 tiles; one instruction keeps the unit busy for 32 clocks; 512 FP16 FLOP per clock and CU (IU4 1024);
  A and B must be **replicated** across the 16-lane groups (2x in wave32, 4x in wave64). Confirmed here with `rxprobe coopmap` for the Vulkan view.
  Consequence: expanding weights costs twice as many instructions per weight in wave64, so wave32 is the better choice.
- GLSL_KHR_cooperative_matrix and GLSL_EXT_cooperative_matrix_maintenance1 (GitHub KhronosGroup/GLSL).
- Vulkan Guide, subgroups: the relation between local index and subgroup id holds in practice but is not guaranteed; the kernels only use `gl_SubgroupID` and `gl_SubgroupInvocationID` with required full subgroups.
- The RDNA3 ISA PDF (AMD document 70650) could not be read through the web tool. Statements on instruction hazards in the journal come from measurements and driver disassembly.
