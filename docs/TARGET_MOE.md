# Target: a large, recent MoE with very long context (user's wish, 2026-12-24)

"Try to get big MoEs fast ... use a newer one ... and above all much context length, like the M1 Max with 64 GB that reached 986K context with Qwen4 35B at 99 t/s."
That number is in OXIL's README: 986.4K tokens, 43.2 GB RAM, 98.8 tok/s decode, 498 tok/s prefill, 5/5 needles.

## Choice: Qwen4-35B-A3B (released 2026-12-04, Apache-2.0 according to secondary sources; check the card)
Source `Qwen/Qwen4-35B-A3B`; GGUF `unsloth/Qwen4-35B-A3B-GGUF`: UD-Q4_K_M = 23.66 GB weights + 11.52 GB engram table, `MTP/mtp-...-Q4_K.gguf` 1.58 GB, `MTP/dflash-...-Q4_K_M.gguf` 0.24 GB; smaller: UD-IQ4_XS 20.52 GB, UD-Q3_K_XL 19.36 GB, UD-IQ2_M 15.09 GB (each plus engram).

Why it suits a 16 GB card, from config.json (verify against the code in refs/llama.cpp/src/models/qwen4exp.cpp):
- 40 layers, only 10 with attention, 2 KV heads of 256: 10 240 KV values per token. 986 400 tokens = 20.2 GB in bf16, 5.05 GB at 4 bit. The other 30 layers are gated delta nets with a state of constant size.
- Sparse attention: an indexer (1 KV head of 128, compression 4) selects a budget of 2048 positions, so attention cost hardly grows with context; the indexer scan does.
- 256 experts, 8 active: about 32.2 B of the 35 B weights are experts, only about 1.0 B expert weights are read per token (roughly 0.7 GB at Q4_K_M).
- The engram (n-gram embedding) table is read by rows: system RAM or memory-mapped NVMe, never VRAM.

## Calculation, not measurement (assumptions: 12 GB VRAM usable, 2 GB for non-expert weights and buffers, 60 GB/s from RAM)
| Context, 4-bit KV | KV in VRAM | experts left in RAM | RAM read per token | time for that alone |
|---|---|---|---|---|
| 131 072 | 0.7 GB | about 57 % | about 0.39 GB | about 6.5 ms |
| 524 288 | 2.7 GB | about 66 % | about 0.45 GB | about 7.5 ms |
| 986 400 | 5.05 GB | about 77 % | about 0.53 GB | about 8.8 ms |
So the CPU has to compute the experts that stay in RAM (over PCIe the same bytes take about twice as long), and overlap with the GPU decides the result. Expert use is not uniform: measure it and keep the hot experts in VRAM. Speculation (MTP, DFlash) comes on top.

## Limits of this PC
- 31.6 GB RAM in total: weights left over plus the engram table do not both fit comfortably. Engram from NVMe.
- `<HDD>` is a hard disk. Hot files may be copied to `<SSD_CACHE>` (NVMe) as long as 30 GB stay free on `<SSD>`.
- One million tokens of prefill at 500 t/s take over half an hour. Work in chunks below the job limit, save the state, resume.

## Proof wanted
1. llama.cpp (current, best flags: expert offload to CPU, KV quantisation, its MTP) with the same GGUF at 4K, 32K, 128K, 256K, 512K, and as far as it goes.
2. This engine at the same points and at 986K-1M: decode, prefill, time to first token, VRAM, RAM.
3. Quality: needles at several depths, logits or KL against an unquantised KV cache at a length where that fits. 4-bit KV is a loss of precision, so it is stated beside every number that uses it.

## Later: Mistral 5 Nano 95B-A7B (preview, own licence)
Correction 23:05: smaller files exist (unsloth UD-IQ2_XXS 26.76 GB, UD-Q2_K_XL 38.33 GB), see the next section. The 45.14 GB IQ3_M would have to stream from NVMe.

## Two more models the user asked for (2026-12-24, 23:00): "download in the background and test a bit there too"
Being downloaded by the main session with `tools/fetch_models.py` (resume, SHA-256) into `models/`:
| Model | Files | Notes |
|---|---|---|
| Muse-Glimmer-1.5-30B (Meta, Apache-2.0 tag) | UD-Q4_K_XL 15.69 GB, UD-IQ2_M 12.25 GB, DFlash drafter Q4_K_M 1.88 GB | Dense, not MoE. 52 layers, every 4th with full attention, the others with a 2048 window. Q4 does not fit into the free VRAM completely; IQ2_M nearly does. Every token reads all weights, so RAM layers hurt much more than with a MoE |
| NemoChonk-Nano-95B-A7B-Preview = Mistral 5 Nano (Mistral 5 Ecosystem licence, own testing allowed) | UD-IQ2_XXS 26.76 GB, MTP Q8_0 3.53 GB, UD-Q2_K_XL 38.33 GB | 512 experts, 10 active, sparse attention in few layers. IQ2_XXS fits into VRAM + RAM; Q2_K_XL only barely or with NVMe |
"A bit" means: llama.cpp first, short and long context, with and without the drafter/MTP, answer quality at these low bit widths by a small fixed question set. Support in this engine only after Qwen4 and only if the numbers speak for it.
