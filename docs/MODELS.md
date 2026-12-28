# Models used

| Model file | Source | Licence (model card) | Bytes | Where | Use |
|---|---|---|---|---|---|
| `Qwen3.5-9B-Q4_K_M.gguf` | unsloth/Qwen3.5-9B-GGUF | Apache-2.0 | 5 680 522 464 | user's folder "Fast llama" (read only), working copy in `<SSD_CACHE>` | target model of the 9B comparison |
| `Qwen3.5-9B-MTP-sidecar.gguf` | made in "Fast llama" from unsloth/Qwen3.5-9B-MTP-GGUF | Apache-2.0 | 1 585 203 232 | same | draft block for llama.cpp and this engine |
| `Qwen3.5-9B-MTP-sidecar-rv32k-q4k.gguf` | same, reduced draft vocabulary | Apache-2.0 | 795 773 024 | same | draft block for the user's llama.cpp fork |
| Qwen3.8 9B Q4_K_M | Ollama store, hf.co/empero-ai/Qwen3.8-9B-GGUF | not checked | 5 780 090 176 | Ollama store (read only) | first experiments E-002 to E-016 |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001/2-of-00002.gguf` | unsloth/Qwen4-35B-A3B-GGUF | Apache-2.0 | 20 516 282 464 + 11 520 258 240 | LM Studio folder (read only, NVMe) | main target; contains the MTP block |
| `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` | unsloth/Qwen4-35B-A3B-GGUF, MTP/ | see DFLASH_LICENSE in that repository, not read yet | 240 357 440 | `models/Qwen4-35B-A3B-GGUF`, SHA-256 checked | block drafter, later |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` / `-UD-IQ2_M.gguf` | downloaded by the coordinator, see `TARGET_MOE.md` | Apache-2.0 tag | 15 686 273 120 / 12 251 578 656 | `models/Muse-Glimmer-1.5-30B-GGUF` | llama.cpp tests |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | same | not checked | 1 883 987 232 | same | its drafter |
| `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` | same | Mistral 5 Ecosystem licence | 26 760 020 512 | `models/NemoChonk-Nano-95B-A7B-Preview-GGUF` | comparison E-067 to E-074 |
| `Qwen3.5-4B-Q4_K_M.gguf`, `Qwen3.5-2B-Q4_K_M.gguf` | unsloth/Qwen3.5-4B-GGUF, -2B-GGUF | Apache-2.0 tag | 2 740 937 888, 1 280 835 840 | `<SSD_CACHE>`, SHA-256 checked | qwen35 family |
| `Qwen3.8-27B-UD-IQ3_XXS.gguf` | unsloth/Qwen3.8-27B-GGUF | Apache-2.0 tag | 10 934 860 704 | same | qwen35 family |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF | Apache-2.0 | 15 537 914 144 | `<SSD_CACHE>\q4gsq`, SHA-256 checked; part 2 is a hard link to the unsloth table (read only) | comparison E-085, E-086 |
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | Apache-2.0 | 7 912 178 944 | LM Studio folder (read only) | qwen35 family with a Hadamard transform over 1024 values (`shaders/prism.comp`) and its own MTP head |
| `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` | same | Apache-2.0 | 931 145 856 | same | image input through llama.cpp, not tested |
| Qwen4 35B `mmproj-F32.gguf` | unsloth/Qwen4-35B-A3B-GGUF | Apache-2.0 | 1 786 304 768 | LM Studio folder (read only) | image input |
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | user's own file, SHA-256 equals unsloth/Inkling-2-Mini-GGUF | Apache-2.0 tag | 11 663 310 784 | user's `models` folder (read only) | inkling2_loop family |
| `gemma-4-12b-it-Q4_K_M.gguf` | unsloth/gemma-4-12b-it-GGUF | Apache-2.0 tag | 7.1 GB | `<SSD_CACHE>` | gemma4 family |

The n-gram table (part 2) of UD-IQ4_XS and UD-Q4_K_M has the same SHA-256 (419b9385...), so UD-Q4_K_M would only need its first part (23.7 GB). Not downloaded so far:
the local IQ4_XS file serves both engines, is smaller and leaves more room for experts in VRAM.
