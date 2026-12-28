# Architecture

## Ceilings (calculation)
Let B = 607 GB/s (measured VRAM read), F = 71 TFLOP/s (measured f16 matrix rate).
Model: Qwen3.8 9B Q4_K_M, 5.07 GB read per token (all weights except the embedding table), 9.0 G weights.

| Quantity | Calculation | Ceiling | Best stock value measured here |
|---|---|---|---|
| Plain decode, one user | 607 / 5.07 | **120 t/s** | 82 t/s (Vulkan), 78 t/s (HIP) |
| Prefill, matrix cores only | 71e12 / (2 * 9.0e9) | **3 900 t/s** | 1 830 (Vulkan), 2 050 (HIP) |
| Speculative decode, a accepted tokens per step, verify cost c, draft cost d | 120 * a / (c + d) | a=5.5, c=1.7, d=0.35: 320 t/s (estimate) | 128 t/s (stock MTP) |
| Weights streamed over PCIe | 28.8 / bytes per token | 5 GB: 5.8 t/s | - |
| Weights computed in system RAM | below 96 GB/s nominal, not measured | 5 GB: under 19 t/s | - |

Conclusions
1. Plain decoding can gain at most 1.46x over stock here. More needs several tokens per pass over the weights.
2. Prefill has a factor of about 2 left.
3. Anything that streams dense weights over PCIe is hopeless; for large models only MoE placement makes sense: hot experts in VRAM, cold ones in system RAM. They are read by the GPU over PCIe, not computed by the CPU (see below).

## Decisions
| Question | Options | Choice and reason |
|---|---|---|
| Base | patch llama.cpp / own engine | **Own engine.** The patch route was explored in reference 3 and ended near +16 % over stock speculation. The gains found here come from a different weight layout and fused stages, which do not fit ggml's tensor format. |
| GPU interface | Vulkan / HIP / D3D12 | **Vulkan.** Works with the driver and SDK already present; exposes the matrix cores, wave size control, dot products and the BAR. HIP would add 4-bit WMMA and explicit registers, but needs an SDK download; revisit if a kernel hits a compiler wall. |
| Language | Rust / C++ | **C++20.** Rust would need crates (downloads); MSVC and the Vulkan headers are complete here. No third-party code. |
| Shaders | GLSL / Slang / HLSL | **GLSL**: full KHR cooperative matrix support in the installed `glslc`. |
| Weights | GGUF layout / own | **Own tiles "K4T64" and "K6T64"**, repacked losslessly at load time from GGUF (tests check bit equality). 64 rows interleaved so that one 64-wide subgroup reads 1 KiB contiguous per load and each lane owns a row. |
| Activations | f16 / int8 / fixed point | **16-bit block fixed point** for matvec: two 4x8 dot products instead of one. Error 4e-5 instead of 1e-2 with 8 bits; free for one column because memory is the limit. |
| Layers | operator graph / fixed per family | **Fixed per family**, one recorded command stream, fused stages (residual + norm + quantise). |
| Model file | own / GGUF | **GGUF**, memory mapped; embeddings stay in system RAM. |

## Structure
```
src/vk.*        device, buffers, pipelines, reusable command recordings, copy queue, timestamps, ISA dump
src/gguf.*      file format, reference dequantisation
src/tile.*      lossless repacking into the tile layouts (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS)
src/ops.*       matrix operations shared by the families
src/lm.hpp      interface of a model family
src/model.*     qwen35: gated delta net + attention, dense
src/qwen4.*     qwen4exp: hyper-connections, delta net, sparse attention, 256 experts, n-gram table
src/session.*   text in, text out; prefix snapshots; state files
src/image.*, src/vision.*   picture files and the vision encoder (shaders/vit_*)
src/chat.*      chat formats with tools, parser for reasoning, text and tool calls
src/tokenizer.*, sampler.*, json.*
shaders/        kernels: mv_* matvec for 1-8 columns, mm_* matrix cores, attention, delta net, experts
tools/          stoker (command line, server), rxrun (token ids), rxppl (quality), rxprobe (limits), guarded job scripts
bench/, tests/  comparison suite, needle prompts, question set; correctness tests
```

## Speculation
One command stream per step: the draft block runs on the GPU with its own argmax, then the model checks 2-8 tokens in one pass. Recurrent states are committed lazily: a pass keeps the inputs of the delta net, and the next pass replays only the accepted tokens.
Sampling with temperature draws from the model's distribution and accepts a draft if it is the drawn token, so the distribution does not change.
The draft block of Qwen4 has a moving window of 8192 cells instead of a cache over the whole context.

## Experts larger than VRAM (Qwen4)
- Every expert has one home, VRAM or pinned system RAM. A table of 64-bit GPU addresses tells the kernels where it is, so a cold expert is simply read over PCIe (28.6 GB/s). No per-layer round trip to the CPU.
- Small passes: use counts with a decay of about 140 tokens decide which experts deserve VRAM. New ones are first copied as duplicates into the scratch area; those that stay popular change places with rarely used ones. All copies run on the copy queue beside the model. The policy was chosen by simulation on a recorded trace (`tools/sim_policy.py`).
- Prefill: instances are sorted by expert and computed on the matrix cores. The copy queue brings all cold experts of the next layer into one of two scratch areas while the current layer computes.

## Long contexts
- 4-bit cache: Hadamard rotation of the 256 values of a head, 16 levels, one scale per 64 values; 136 instead of 512 bytes.
- Qwen4 attends to at most 512 blocks of 4 tokens plus the open block. Block scores on the matrix cores, exact top 512 by histograms over the score bits, ties to the lowest block so that runs are reproducible.
- 9B: prefill attention as matrix products over slices of 1024 positions with a running softmax. Subgroups share inputs in local memory, because the L2 cache was the limit.
- Rotation angles from an integer product with a frequency made in double precision; 32-bit floats are off by up to 0.1 rad at one million positions (calculation).
- State files with everything needed to continue; the n-gram table's pages are handed back to Windows regularly.

## Images (Qwen4 35B)
- The mmproj GGUF is run by the engine itself: decode (Windows Imaging Component), resize as Pillow's bicubic does, 16x16 patches, 27 encoder blocks and the merger on the GPU. Weights in F16; one submission per block.
- The result takes the place of the token embeddings of the `<|image_pad|>` cells. Positions are three-dimensional (time, row, column, interleaved over the rotary frequencies as in llama.cpp); behind a picture the position lags the cell, which the rotary shaders get as a few words of their control block. Without a picture all of them are zero.
- The draft block is not fed during picture cells; its window starts anew behind them.
- The snapshots know a picture by the hash of its file, so another picture never counts as the same start.
- Not for them: Flash Next, the dense Qwen models, deepstack projectors, state files and saved sessions of conversations with pictures. There the launcher uses llama.cpp or the engine says so.
- `tests/test_vision.py` compares the encoder with a numpy computation from the same file; `tests/test_image_marks.py` checks that no text of a request becomes picture tokens.

## Not built
Several users at once, state files for the 9B, DFlash drafter, other model families, weights read from NVMe during inference.

## Safety on a shared desktop GPU
Async compute queue instead of graphics; submits of about 10 ms; refuses to load when less than 1.5 GB VRAM would remain; device loss ends the program; every run goes through `coord/pc.py`.
