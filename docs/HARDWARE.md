# Hardware and software inventory

Read-only queries on 2026-12-24. Raw data: `results/hw/`. Nothing was installed or changed.

## GPU
| Item | Value | Source |
|---|---|---|
| Card | AMD Radeon RX 7800 XT (PCI 1002:747E, Navi 32, RDNA3), 60 compute units, 3840 shaders | Windows, AMD spec sheet for the unit counts |
| Memory | 16 GB GDDR6, 256 bit, 19.5 Gbit/s = 624 GB/s nominal, 64 MB Infinity Cache | AMD spec sheet; bandwidth measured below |
| Driver | 32.0.32031.5009 (Adrenalin 26.12.1), Vulkan 1.4.367, AMD proprietary, LLPC compiler | `vulkaninfo.txt` |
| Link | PCIe 4.0 x16 (current = maximum) | Windows PnP properties |
| Resizable BAR | active: the whole 15.98 GiB heap is host visible (memory type 2) | `vulkaninfo.txt` |
| Subgroups | 32 and 64, selectable per pipeline, full subgroups supported | `vulkaninfo.txt` |
| Cooperative matrix | `VK_KHR_cooperative_matrix` rev 2 and `VK_EXT_cooperative_matrix_maintenance1`; only 16x16x16; A/B f16 -> f16 or f32; i8/u8 -> i32/u32, also saturating; no bf16, no 4-bit | `probe_run1.txt` |
| Integer dot product | 4x8 packed, signed and mixed, accelerated | `vulkaninfo.txt` |
| Limits | 2 GiB per buffer/allocation, 32 KiB shared memory, 1024 invocations per workgroup, 32 push descriptors | `vulkaninfo.txt` |
| Queues | 8 graphics+compute, 8 async compute, 1 transfer | `vulkaninfo.txt` |
| In use by the desktop | about 2.8-3.0 GB VRAM | performance counter |

The card also drives the desktop (2560x1440, 165 Hz). With the 1.5 GB reserve about **11.5 GB** remain for a model.

HIP: the runtime (`amdhip64_7.dll`, `amd_comgr_3.dll`) comes with the driver; no HIP SDK and no `hiprtc` DLL are installed.
OpenCL and DirectX 12 runtimes are present. The Vulkan path needs nothing else.

## Rest of the machine
| Item | Value |
|---|---|
| CPU | Ryzen 5 7500F, 6 cores / 12 threads, Zen 4 (AVX-512), 32 MB L3 |
| RAM | 2x16 GB DDR5-6000 (dual channel, 96 GB/s nominal) |
| Board | MSI B650 Gaming Plus WiFi |
| Disks | `<SSD>` Lexar NM790 1 TB NVMe (about 79 GB free), `<HDD>` WD Purple 4 TB **hard disk** (2.9 TB free, page file) |
| OS | Windows 11 Pro 26300, power plan "Balanced" |

Models on `<SSD>` load from NVMe. `<HDD>` is a hard disk: unsuitable for streaming weights during inference.

## Toolchains
Present: MSVC 14.44 (VS 2022 Build Tools) with Windows SDK 26100, Vulkan SDK 1.4.350.0 (glslc, glslang, dxc, slang, validation layers),
Rust (cargo), Python 3.13/3.11/3.14 with numpy and tokenizers, Node, Git.
Missing: CMake, Ninja, clang, HIP SDK. The project therefore builds with a small Python script (`build.py`).

## Inference engines already installed
| Engine | Used as | Version |
|---|---|---|
| Ollama 0.40.19 | ships a complete `llama-server.exe` with Vulkan **and** ROCm 7.1 backends | llama.cpp commit 52f6e0247 |
| LM Studio 0.4.21 | runtime `vulkan-avx2-2.86.0`, also with `llama-server.exe` | llama.cpp commit 59b7165 |

## Models already installed (excerpt, all in `results/hw/gguf_models.txt`)
| Model | Architecture | Quantisation | Size |
|---|---|---|---|
| Qwen3.8 9B | qwen35 (24 gated-delta-net + 8 attention layers, MTP head) | Q4_K_M | 5.78 GB |
| Qwopus3.5 9B Coder | qwen35, MTP head | Q4_K_M | 5.78 GB |
| Qwen3.8 27B | qwen35, MTP head | Q4_K_M | 17.1 GB |
| Ternary Bonsai 2.5 27B | qwen35, MTP head | ternary Q2_0 | 7.9 GB |
| Gemma 4 E4B / 12B / 26B-A4B (QAT) | gemma4 / MoE | Q4_0 | 5.2 / 7.0 / 14.4 GB |
| LFM2.5 2.6B | lfm2 | Q4_K_M | 1.7 GB |
| Qwen4 35B-A3B | qwen4exp (MoE) | IQ4_XS mix | 32.0 GB |
| Inkling 2 Mini | inkling2 (MoE) | IQ3_XXS mix | 11.7 GB |

## Measured limits
All measured beside a CPU training of another project (5 threads), so provisional.
| Quantity | Measured | Nominal | Log |
|---|---|---|---|
| VRAM read, 128-512 MiB working set | **607 GB/s** | 624 | `results/hw/probe.txt` |
| Infinity Cache read, 16-64 MiB | 2040-2270 GB/s | - | `results/hw/probe.txt` |
| Matrix cores f16, 16x16x16 | **70-72 TFLOP/s** | 74.6 at 2.43 GHz | `results/hw/probe.txt` |
| Matrix cores i8 | 67-71 TOP/s | 74.6 | `results/hw/probe.txt` |
| Shader f16 / f32 multiply-add | 36.7 / 28.4 TFLOP/s | 37.3 / 37.3 (dual issue) | `results/hw/probe.txt` |
| 4x8 dot product (wave64) | 63.9 TOP/s | - | `results/hw/probe.txt` |
| PCIe copy to / from VRAM | 28.8 / 26.8 GB/s | 31.5 | `results/hw/pcie.txt` |
| Shader reads system RAM directly | 28.6 GB/s | 31.5 | `results/hw/pcie.txt` |
| CPU writes through the BAR, 1 thread | 22-23 GB/s | - | `results/hw/pcie.txt` |
| Empty submit and wait | 67 us best, 101 us mean | - | `results/hw/probe_run1.txt` |

Not measured yet: system RAM bandwidth, NVMe throughput, power draw.
