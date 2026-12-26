# Queue (decided by the user, 2026-12-25; nothing is published)

> Historical lab notes. Build names and scheduling instructions refer to the original test machine.

0. Finish the NemoChonk comparison (fresh prompts, 3 rounds, 512 to 30K, then 124K; llama.cpp stock and ubatch 2048, quiet machine).
1. qwen35 in all sizes: 2B (hidden 2048, 8 heads, 2 KV), 4B (2560, 16 heads, 4 KV, 32 value heads), 27B (5120, 24 heads, 4 KV, 48 value heads, 64 layers, FFN 17408). Missing 3-bit formats. State which context fits.
2. qwen35moe: dropped by the user; the code exists and is untested.
3. gemma4: 12B, 26B-A4B (128 experts, 8 used), 31B; sliding window. E2B/E4B only if cheap.
4. inkling2_loop, Inkling-2-Mini 26B: 24 layers, 128 experts, 8 used, layers 6-18 looped 3 times, sliding window 1024, short convolution.

Per family: feasibility note, correct output against llama.cpp, quality (PPL/KL, question set, API), speed against llama.cpp's best setting, tests of all earlier families, one report.
Models: original publisher or unsloth, GGUF, not gated, SHA-256 checked, `models/`, 250 GB in total; load from `<SSD>` only with 30 GB left free.
5. Flash Next (Qwen3.8-Flash-Next UD-IQ1_S, qwen4exp, 48 layers, 512 experts, 10 used): third expert level on NVMe, new geometry and formats. llama.cpp first for a reference if RAM allows.
6. DeepSeek-V4.1-Flash (deepseek41, 40 layers, 384 experts, 6 used): feasibility note first; only a correct first answer and an honest speed number. Experts are read from the hard disk.

Downloads of 5 and 6 were started by the coordinator (tmp/fetch_big.log): do not touch. Report if a measurement needs them paused. Timed runs load from `<SSD>` (30 GB stay free; ask before more room is needed).

Order since 2026-12-25 17:40: Inkling comparison, 27B, then ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF IQ3_XXS (15.54 GB, first part only; n-gram table: the existing second part of the unsloth file, given by path, not copied; experts of different sizes per layer need the exchange of experts.cpp; load it when the 27B file is deleted), then Gemma 4 12B and 26B-A4B, the 2B/4B series, the reading speed of Qwen4. For the GSQ file: PPL/KL against llama.cpp with the same file, question set, the speed series of UD-IQ4_XS (short prompts, 512 to 30K, 3 rounds, both engines), one run at 124K.
