# Estimate: what this PC can reach at best

Written 2026-12-25, 03:10, by the engine agent, before the comparison series were finished. **Estimates are calculations, not measurements.** Measured values stand in their own section.

Meaning: tokens per second for one user, tokens really filled into the context, this engine after further work, ordinary mixed text, best speculation. The lower end is what I expect to reach; the upper end needs everything to work.
"Prefill" is the average over reading the whole prompt from empty. n/a = longer than the model was trained for.

## Writing (decode), t/s, ESTIMATE
| Model | 1K | 32K | 128K | 256K | 512K | 1M | Confidence |
|---|---|---|---|---|---|---|---|
| Qwen3.5 9B Q4_K_M | 220-280 | 150-220 | 90-140 | 60-100 | n/a | n/a | high to 32K, medium beyond |
| Qwen4 35B-A3B UD-IQ4_XS | 115-145 | 80-110 | 70-100 | 60-90 | 45-75 | 25-50 | medium |
| Muse-Glimmer 1.5 30B UD-IQ2_M + DFlash | 30-60 | 30-55 | 25-45 | 20-40 | 15-30 | 8-20 | low |
| NemoChonk-Nano 95B-A7B UD-IQ2_XXS + MTP | 40-80 | 35-70 | 30-60 | 25-55 | 10-40 | 5-25 | low |

## Reading (prefill), t/s, ESTIMATE
| Model | 1K | 32K | 128K | 256K | 512K | 1M | Confidence |
|---|---|---|---|---|---|---|---|
| Qwen3.5 9B Q4_K_M | 2500-3100 | 1900-2700 | 1100-1700 | 700-1100 | n/a | n/a | medium |
| Qwen4 35B-A3B UD-IQ4_XS | 1000-1400 | 1450-1900 | 1400-1800 | 1300-1700 | 1100-1500 | 850-1300 | medium |
| Muse-Glimmer 1.5 30B UD-IQ2_M | 500-800 | 450-750 | 350-650 | 250-500 | 170-330 | 100-200 | low |
| NemoChonk-Nano 95B-A7B UD-IQ2_XXS | 600-1200 | 900-1600 | 800-1500 | 700-1400 | 300-1000 | 200-800 | low |

## What limits each model
- **Qwen3.5 9B** (trained for 262 144 tokens): VRAM bandwidth. 5.1 GB of weights per pass at 607 GB/s gives 119 t/s without speculation. At long context the scan of the cache dominates, because every token looks at all earlier ones (32.8 KB per earlier token at 16 bit). Near 256K the cache only fits at 4 bit, which is not built for this model yet.
- **Qwen4** (1 048 576): PCIe. Experts that are not in VRAM are read at 28.6 GB/s instead of 607. Longer contexts take VRAM away from the experts; the attention itself looks at only about 2 050 positions and hardly slows down. At 1M the draft block does not fit into RAM today; its cache would have to be shortened.
- **Muse-Glimmer** (1 048 576): too large for the free VRAM and dense. 11.5 GB of weights are read for every pass, plus 1.9 GB of drafter; about 11.7 GB are free. Every GB that has to stay in system RAM costs 35 ms per pass. Chosen file: UD-IQ2_M. UD-Q4_K_XL (14.9 GB per pass) would leave over 5 GB outside: about 5-20 t/s, but better answers.
- **NemoChonk-Nano** (1 048 576): RAM capacity, then PCIe. 23.3 GB of experts, of which about 6-7 GB fit into VRAM. The rest plus the MTP file (3.5 GB) needs more than the roughly 15.7 GB of RAM the guard allows, so part has to come from the NVMe drive. From about 512K on the cache competes for the same memory.

## Measured so far (anchors)
| Model | Tokens filled | Reading t/s | Writing t/s | Remarks and log |
|---|---|---|---|---|
| 9B | 7-1732 (context setting 4096) | 2320 at 1732 | 87 plain, 207 with MTP 3 | harmonic mean of 10 mixed prompts, 3 rounds, `results/final9b` |
| 9B | 29 885 | 925 | 97.5 with MTP 3 | old attention kernel, `results/final9b/old_attention` |
| 9B | 25 588 | 1337-1351 | 54 plain | new attention, one run, `results/engine/attention_shared.txt` |
| Qwen4 | 7-1732 (context setting 4096) | 940 at 1732 | 80 plain, 106 with MTP 1 | 10 mixed prompts, 3 rounds, `results/q4fair` |
| Qwen4 | 27 228 | 1017-1487 (pass size 512-1536) | 51 plain, 66 with MTP 1 | needle question, so easy text, one run, 4-bit cache |
| Qwen4 | 124 169 | 1084 | 51 with MTP 1 | same, before the placement fix E-032 |
| Qwen4 | 229 943 | 1041 | 60 with MTP 1 | needle question, easy text, 4-bit cache |
| Qwen4 | 452 357 | about 920 | 52 with MTP 1 | needle question, easy text, 4-bit cache |
| Muse-Glimmer, NemoChonk | - | - | - | **nothing measured yet**, also not with llama.cpp. Acceptance of their drafters is unknown |

So the preliminary table with 207 and 106 t/s is for **short prompts** (at most 1732 tokens filled), not for long contexts.

Bandwidths used (measured, `HARDWARE.md`): VRAM 607 GB/s, matrix units 70-72 TFLOP/s, system RAM read by the GPU 28.6 GB/s, copies 28.8 GB/s.

## How the numbers were calculated
- Qwen4, short: a step with one draft takes about 17 ms for 1.85 tokens. Removable: waiting for expert exchanges (about 1.4 ms), merged hyper-connection stages (about 0.8 ms), routing (about 0.4 ms) and some PCIe time. 13.5 ms would give 137 t/s.
- 9B, short: a step with three drafts takes about 14 ms for 2.9 tokens. 11 ms and 3 tokens would give 270 t/s. The DFlash drafter could lead beyond this; not tested.
- 9B prefill: attention runs at about 4.7 TFLOP/s now; with the matrix units 25-40 are assumed.
- Muse: (9.4 GB / 607) + (2.1 GB / 28.6) = 89 ms per step with the drafter in VRAM; an assumed 3-5 accepted tokens per step give 34-56 t/s.
- NemoChonk: about 3.4 GB read per token, 0.46 GB of it experts; assumed 60-70 % expert hits in VRAM and 1.7 tokens per step.

## Remaining time on this machine
From my pace so far: Qwen4 took about 1.5 h to first correct output and 3 h more to today's speed and length. One comparison run takes 2-4 minutes with cooling. The GPU does one job at a time, so steps add up; writing code overlaps with measuring only partly.

| Step | Hours |
|---|---|
| (a) Finish the Qwen4 comparison, quality check, 988K run, context series for both models, long llama.cpp runs, tables | 4-5 |
| (b) Optimise 9B and Qwen4 towards the lower to middle part of the ranges | 6-10 |
| (c) llama.cpp tests of Muse-Glimmer and NemoChonk | 1.5-2.5 |
| (d1) Muse-Glimmer in this engine: architecture, three new weight formats (IQ2_S, IQ3_XXS, IQ3_S), DFlash, weights partly in RAM | 4-8 |
| (d2) NemoChonk in this engine: architecture, more formats (IQ1_S, IQ2_XS, IQ2_S), third memory level on NVMe | 6-10 |
| **Total** | **about 22-35 h** |

(a) and (c) are the most certain, (d2) the least. After (a) there are complete results for the two main models. The upper ends of the ranges are not included in this time.

## What could go wrong
- **988K tokens:** RAM is tight. The run starts only if about 19.6 GB are free; other programs can prevent it. The guard may stop it, then the result is a shorter length.
- **Heat:** graphics memory reached 88 C at 452K tokens, the guard stops at 92 C. Longer pauses cost time.
- **Quality:** the larger-text check for Qwen4 is still open. If it finds an error, speeds have to be measured again.
- **Driver:** one miscompiled kernel was already found (E-017). New formats raise that risk.
- **Drafters:** if few drafted tokens are accepted on ordinary text, Muse and NemoChonk end at the lower end or below.
- **Low bit widths:** Muse at 2-3 bit and NemoChonk at 1-2 bit may answer too poorly to be worth step (d). Step (c) decides that before the work starts.
