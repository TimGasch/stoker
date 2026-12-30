# Research journal

Every experiment, also the failed ones. All measurements of 2026-12-24 ran beside other programs of the user (desktop, browser); up to 22:07
additionally beside a CPU training with 5 threads. They are provisional until repeated on an idle machine. Times are local time.

## E-001 Inventory (21:40)
See `HARDWARE.md`. Surprise: the Ollama installation contains a complete llama-server with Vulkan and ROCm 7.1 backends, so a HIP baseline is possible without any SDK.

## E-002 Baseline of installed engines (21:45-21:53)
Qwen3.8 9B Q4_K_M (5.78 GB), one user, greedy, llama-server HTTP API, prompts cut from the llama.cpp docs, 128 generated tokens, median of 3. Beside 5 CPU threads of training.
| Engine | pp 512 | pp 2048 | pp 7000 | decode at 512 | decode at 7000 | log |
|---|---|---|---|---|---|---|
| Ollama 0.40.19, Vulkan | 1510 | 1695 | - | 81.3 | - | `results/baseline/9b_console.txt`, `qwen38-9b-q4km-vk-ollama.json` |
| LM Studio 2.86.0, Vulkan | 1536 | 1759 | 1826 | 81.8 | 79.0 | `qwen38-9b-q4km-vk-lmstudio286.json` |
| Ollama 0.40.19, HIP (ROCm 7.1) | 1807 | 2043 | 1957 | 77.5 | 74.1 | `qwen38-9b-q4km-hip-ollama.json` |
| LM Studio, MTP 2 drafts | 1382 | 1619 | - | 123.2 | - | `9b_mtp_console.txt` |
| LM Studio, MTP 3 drafts | 1320 | 1627 | - | 117.2 | - | `9b_mtp_console.txt` |
The first (Ollama Vulkan) prefill value of a size contains pipeline compilation; the harness discards one run per size since the second version.

## E-003 Raw limits (21:49-21:51)
`rxprobe`; results in `HARDWARE.md`. Two mistakes on the way, both visible in `results/hw/probe_run1.txt`:
- f32 at 132 TOP/s: all four vector components were equal, the compiler computed one. Fixed with different components.
- f16 at 27 000 TOP/s: the final comparison value 12345 is not representable in f16, so the compiler removed the whole loop. Fixed with 12344.
Lesson: every peak number is compared with the arithmetic maximum before it is believed.

## E-004 First matvec with own layout K4T64 (21:54) - success
Idea: 64 rows interleaved, one lane per row, activations uniform per subgroup. 4096 x 12288, 12 copies (340 MB, beyond the cache): 588 GB/s best in a short burst, 97 % of the measured read limit
(`results/kernels/mv_k4.txt`). Reference 3 reports 416-504 GB/s for the stock kernels in a profile.
Under sustained load (E-006) 533 GB/s remain.

## E-005 Numerical error of the activation format (21:54)
Random matrix, normal activations with 1/131 outliers times 30, error against a double reference: 8-bit blocks of 32 (the usual choice) 1e-2, 16-bit fixed point (hi and lo byte, two dot products) 4e-5, f16 matrix cores 6e-4.
For one column 16 bit costs nothing because memory is the limit.

## E-006 Several columns per pass (21:54-22:01) - two failures, then success
1. Activations as scalar loads, everything unrolled: from 2 columns on the compiler spills scalar registers (203 `v_writelane` in the ISA dump), 4 columns cost 1.7-3 times one column.
2. Activations in vector registers, broadcast with `subgroupBroadcast`: no spills, but slower still (580 `v_readlane` for 4 columns), about 20 us per extra column. **Rejected.**
3. Scalar loads again, but only U blocks unrolled so that they fit into the scalar registers: good. 4 columns 77-83 us, 6 columns 92-103 us, against 53-58 us for one (`results/kernels/k4_v2.txt`).
Also changed: benchmarks now warm up the clocks and report medians; short bursts had varied by a factor of 4.

## E-007 Matrix cores with weights expanded in place (21:58-22:01) - correct, not yet fast
`mm_k4`: each lane expands exactly its own row into the A matrix. Correct at once (6e-4). wave32 beats wave64 as expected from the 2x instead of 4x replication.
- Fully unrolled, 16 columns, split 4: 84 us for 28 MB (`mm_k4.txt`), i.e. 16 columns for the price of 1.6. Good candidate for batches of 9-16.
- 32 and 64 columns spill vector registers when unrolled (up to 688 bytes of scratch per lane) and starve when not. Best so far 34 TOP/s of 71 (`k4_v2.txt`). llama.cpp's complete prefill corresponds to about 33 TOP/s including everything else, so this is **not better yet**.
- Next: expand once per workgroup into shared memory and share between 4-8 subgroups.

## E-008 First complete model (22:04-22:07) - success
Qwen3.8 9B with 24 gated-delta-net and 8 attention layers, all on the GPU, fixed layer code. The first run gave the same top five tokens as llama.cpp in the same order.
Greedy, 128 tokens: identical to llama.cpp for two prompts; the third separates after 109 tokens where llama.cpp's two best candidates are 0.007 nats apart (`results/engine/greedy_c1.txt`, `results/baseline/ref_tokens_9b.json`).
Decode 87.6-89.6 t/s, 10.5 ms GPU time per token against a floor of 8.35 ms.

## E-009 Cost of k tokens per pass on the real model (22:14) - the key result
| k | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| this engine, GPU ms | 10.52 | 11.50 | 10.84 | 11.16 | 11.82 | 13.33 |
| relative | 1.00 | 1.09 | 1.03 | 1.06 | 1.12 | 1.27 |
| stock llama.cpp b11284, relative, reported by reference 3 | 1.00 | 1.40 | 1.28 | 1.61 | 5.5 | 2.1 |
`results/engine/ck.txt`. Logits agree to 0.001 between batch sizes 1, 4 and 8 on a 1711-token prompt (`results/engine/batch.txt`).
The reported row is from another model file and another benchmark, so it shows the order of magnitude only.

## E-010 MTP speculation (22:19-22:21) - success
One submit per step: draft head (first 65 536 tokens of the vocabulary only; low ids are the frequent ones because BPE merges are ordered by frequency), GPU argmax, GPU embedding, verification, GPU argmax.
Recurrent state: only certain tokens are committed; accepted tokens of the last step are replayed from their saved k, v, gate and beta at the start of the next one. No state copies.
Single predictable prompt (quicksort), 256 tokens, output identical for all settings and to llama.cpp (`results/engine/spec_sweep_p1.txt`):
| drafts | 0 | 2 | 3 | 5 | 7 |
|---|---|---|---|---|---|
| t/s | 88.0 | 223.7 | 248.7 | 275.2 | 264.1 |
**Not a headline number:** the prompt is easy. See E-011 for mixed prompts.

## E-011 Mixed prompts, token ids, stock MTP included (22:23-22:43)
Ten prompts (code, edit, German, story, maths, summary ...), 256 tokens, greedy, one user, same token ids. Two CPU jobs of another project (8 threads) ran beside round 2.
Round 2, two runs each in mirrored order (`results/compare2/table.txt`; round 1 with the old prefill in `results/compare1/table.txt`):
| | llama.cpp plain | MTP 2 | MTP 3 | this engine plain | MTP 3 | MTP 5 |
|---|---|---|---|---|---|---|
| decode t/s, harmonic mean | 80.4 | 109.7 | 117.6 | 84.8 | **200.2** | 198.2 |
| prefill t/s, prompts over 500 tokens | 1617 | 1421 | 1432 | 2430 | 2419 | 2430 |
In round 1 the best stock setting was MTP 2 with 121.4 t/s. Reading: plain decoding is a draw (+1 to +5 %), speculation gives 1.65-1.7x over the best stock speculation and 2.4-2.5x over stock plain.
llama.cpp was measured inside its HTTP server, this engine without one; E-016 repeats it with both as servers.
Speculated output equals plain output for all 10 x 256 tokens and both draft lengths. In llama.cpp the MTP output leaves the plain output in most prompts.

## E-012 Do the differences to llama.cpp matter? (22:43)
Plain greedy output of both engines separates in 8 of 10 prompts after 34-204 tokens. At each split llama.cpp was asked again for its scores (`results/compare2/near_ties.json`):
our token is its favourite in 5 cases and 0.04-0.14 nats behind in the other 3. So these are near-ties inside llama.cpp's own noise (its 8-bit activations differ between batch sizes).
Not done yet: perplexity or a task benchmark on a larger text.

## E-013 Prefill with shared expansion (22:29-22:32) - success after E-007
`mm_wg`: 8 wave32 subgroups expand one 64x64 weight chunk into shared memory, then each multiplies it with its own 16 columns.
| matrix | columns | TFLOP/s | log |
|---|---|---|---|
| 4096 x 12288 | 128 / 256 / 512 | 33.6 / 43.9 / 50.2 | `results/kernels/mm_wg.txt` |
| 12288 x 4096 | 128 / 256 / 512 | 41.2 / 51.2 / 57.7 | same |
32 columns per subgroup (n2) are slower in every case (36-56). Peak of the matrix cores: 71.
In the model: 1711 tokens at 2340 t/s (`results/engine/prefill_profile.txt`), matrix work about 68 % of the time, attention softmax 7 %, recurrent state 7.5 %, norms 10 %.
Mistake on the way: a push constant range of 20 instead of 24 bytes gave wrong logits (16.0 instead of 18.4 for the best token) without any crash. The validation layer named it at once. Rule: every new pipeline runs once with `RX_VALIDATE=1`.
Logits after the fix agree with single-token evaluation to 0.004.

## E-014 Tokenizer (22:43)
Own BPE tokenizer with the qwen35 splitting rule: identical to llama.cpp on 36 texts, 108 000 tokens: code, eight translated READMEs, random Unicode, special tokens (`results/tests/tokenizer.txt`).

## E-015 Server and state snapshots (22:43-22:45)
`stoker serve`: chat and text completions, streaming, stop strings, seeds. 13 API checks pass (`results/tests/api.txt`).
The recurrent state cannot be rolled back, so it is copied (about 52 MB on the GPU) at the end of the stable part of a prompt.
First version saved before the last token of the whole prompt; the second chat turn then missed it, because the answer header with the think block does not appear in the history. Now saved before that header.
Repeated 748-token prompt: 374 -> 26 ms to the first token; second turn 68 ms.

## E-016 Clean 9B series (2026-12-24 23:01 - 25th 00:05)
Machine free of other CPU work (trainings frozen); a model download and my compiler ran beside part of it. Ten setups, three rounds, both sides as HTTP servers with the same client. Table in `RESULTS.md`, data in `results/final9b/`.
Rounds differ by 1-3 %. The current llama.cpp is clearly faster with MTP than the LM Studio build used in E-011 (130 against 118 t/s), so E-011 flattered this engine.
Tuning (`results/tune/llama_bench_9b.md`): flash attention off with ubatch 2048 reads prompts fastest (2008 t/s at 4096 tokens); decode does not depend on these settings.
Found on the way: streaming without TCP_NODELAY delayed the first token by about 250 ms.

## E-017 A driver miscompile (22:53)
A new kernel test covers every weight format and width. It failed for two columns of Q6_K and Q8_0 (14 % error) when two blocks are unrolled; the same source with one or four is right. Driver 26.12.1, LLPC.
The draft head used that width, so all MTP numbers before 22:55 had weaker drafts than necessary; accepted tokens were still checked by the full model, but a prompt remainder of two tokens would have been wrong.
Rule: no kernel variant without a test.

## E-018 Qwen4 35B-A3B runs (23:11 - 23:35)
Complete architecture in about 90 minutes of work: hyper-connections with 4 streams, 30 delta-net and 10 sparse-attention layers, 256 experts, n-gram table read by rows from NVMe. Experts that do not fit into VRAM stay in system RAM and the GPU reads them over PCIe through buffer addresses; the CPU computes nothing per layer.
First run gave the same tokens as llama.cpp. Two guard stops while loading (VRAM: blocks counted instead of bytes; RAM: mapped file pages) were bookkeeping mistakes of mine.

## E-019 Expert use (23:40)
On 10 400 tokens of calibration text the hottest 50 % of the experts cover 87.8 % of the uses, 20 % cover 60 % (`results/qwen4/usage_calib.txt`). See E-027 for how badly this transfers.

## E-020 MoE prefill (23:40)
Instances sorted by expert on the GPU, matrix cores, cold experts of a layer copied to VRAM first: 690-750 t/s against 92 t/s with small passes (`results/qwen4/profile1.txt`). More than half of the time is the copy.

## E-021 Exact top-512 selection (23:46)
Three histogram passes over the score bits (13+12+7). First version searched the threshold with one lane and cost 0.5 ms per layer; with subgroup sums under 0.25 ms for 4 tokens at one million tokens of context (`results/tests/select.txt`).

## E-022 Reusable command recordings (23:49)
Recording about 900 dispatches cost 2.8 ms per token; replaying a stored command buffer costs 0.05-0.3 ms. Plain decode 65 -> 76 t/s.

## E-024 Irreproducible prompts beyond 2048 tokens (23:49 - 00:26) - two wrong explanations first
The same 6145-token prompt gave top logits between 25.3 and 27.9.
1. "Zero scores fill up the selection": wrong, not a single token did.
2. "The list order changes rounding": an ordered list did not help (kept anyway).
3. Hashing the buffers of two runs layer by layer: identical for seven batches, then one difference. Rare, hence exact ties at the threshold; expected about 0.2 per batch. Ties were taken in the order the threads arrived.
Now the lowest blocks win, the test compares exact sets, and repeated runs are identical. The model itself is sensitive: a change of rounding alone moves the top logit by about 0.5, so quality has to be judged on long texts, not on single prompts.

## E-025 Attention on long caches, 9B (00:33 - 00:45)
At 30 000 tokens llama.cpp was faster (70 against 47 t/s plain, 20 against 30 s for the prompt).
Sharing key/value reads between query heads: prompt 1082 -> 1266 t/s, but decode 50 -> 31 t/s because 32 waves wait for memory one position at a time. Eight positions per step: 1351 and 48 t/s.
Splitting the positions over 16 workgroups with a merge step: 14.0 instead of 20.5 ms GPU time per token at 25 600 tokens (`results/engine/attention_shared.txt`). Prefill attention is still half of the prompt time there.

## E-026 MTP on Qwen4 (00:35 - 00:55)
One draft: 80-91 % accepted. Chains of 2-3 drafts: 43-49 %, slower overall. Speculated and plain output are identical in 2 of 4 texts over 200 tokens, the others separate after 96 and 183 tokens (different kernel widths, sensitive routing). **The bit-identical claim holds for the 9B, not for this model.**

## E-027 Placement on foreign text (00:47 - 00:55) - important
Placement learned from the calibration text (mostly code and documentation) finds only 51.6 % of the uses in VRAM on German, story, code and maths prompts, not 88 %. Static speed 51-77 t/s.
Adaptive exchange with a decaying use count: first version 75.9 %. Simulation of 192 policies on a recorded trace (`tools/sim_policy.py`, `results/qwen4/sim_policy.txt`): PCIe time per token 7.9 ms static, 2.9 first version, 2.2 best. With the best policy 78.7 % measured over 4 x 200 tokens including the start, 72-88 t/s plain, 86-115 with one draft.

## E-028 llama.cpp's best settings for Qwen4 (00:42 - 01:40)
Static split in llama-bench (`results/tune/llama_bench_qwen4.md`): 14 MoE layers on the CPU is the best of 14-24 (36.6 t/s with random tokens); fewer do not leave the reserve.
On real prompts through the server (`results/q4tune/`, 3 prompts): static split 25-29 t/s. llama.cpp also has an adaptive expert cache in VRAM (`docs/moe-cache.md`), which is the closest relative of what this engine does.
Its automatic setting fails on this card: one buffer of 2.98 GB, the driver allows 2 GB. By hand (5.7 GB cache plus 9 static layers): 20-28 t/s, with 95 % of the misses computed on the CPU 24-30 t/s.
All experts in the cache path (`-cmoe`) ran out of RAM under the guard's limit. The bundled HIP build does not know the Qwen4 tokenizer. My reference run of 23:28 (17-31 t/s) was untuned and is not used for comparisons.

## E-029 Overlapped expert copies in prefill (00:58 - 01:03)
The copy queue loads the cold experts of the next layer while the current one computes, ordered by two timeline semaphores. 652 -> 899 t/s (1711 tokens) and 736 -> 1123 t/s (6145 tokens), same logits (`results/qwen4/async.txt`).

## E-030 Key/value cache at 4 bit, and in system RAM (01:05 - 01:12)
4 bit: Hadamard rotation over the 256 values of a head, 16 Lloyd-Max levels, one scale per 64 values; 136 instead of 512 bytes. Levels computed numerically (one value I remembered was wrong).
The sparse attention reads only 2051 positions per layer and token, so the cache can live in system RAM: 4 bit in RAM costs 8 % of the prefill speed and about 2 ms per token; 16 bit in RAM costs a third of the prefill speed (`results/qwen4/kv4.txt`).

## E-031 Needles (01:12 - 01:27)
Five access codes hidden in real source code at 5, 25, 50, 75 and 95 % depth, one question for all.
| prompt tokens | cache | found | prefill t/s | decode t/s, plain | with one draft |
|---|---|---|---|---|---|
| 27 228 | 16 bit | 5/5 | 1054 | 41.8 | - |
| 27 228 | 4 bit | 5/5 | 1058 | 42.2, after E-032 50.7 | 66.0 (after E-032) |
| 124 169 | 4 bit | 5/5 | 1084 | 39.6 (before E-032) | 51.4 (before E-032) |
Needles only show that information is found, not that the output is as good as with an exact cache.

## E-032 Placement after a long prompt (01:26)
Use counts of a whole prompt arrived in one lump and froze the adaptive placement. Now they decay during prefill, and up to 640 exchanges happen before the first token. 42 -> 51 t/s at 27K tokens.

## E-033 State files (01:29 - 01:32)
Tokens, caches, recurrent states and ring buffers with a checksum. 16 384 tokens: stored in 0.12 s, loaded in 0.25 s from NVMe, continuing gives exactly the logits of an uninterrupted run (`results/qwen4/state_files.txt`).

## E-034 Needles at 230K and 452K tokens (01:33 - 02:01)
| prompt tokens | cache | found | prefill t/s | decode t/s, one draft | GPU memory temperature, peak |
|---|---|---|---|---|---|
| 229 943 | 4 bit | 5/5 | 1041 | 59.6 | 86 C |
| 452 357 | 4 bit | 5/5 | 931 for the first 250 000, 911 for the rest | 52.3 | 88 C |
The 452K prompt was read in two jobs with the state stored in between (1.3 s to store, 2.2 s to load).
The first check printed 0/5: the script that turns tokens into text had stopped at a character the console could not print, so the checker saw an empty file. The tokens in the same log contain all five codes; the check was repeated with a fixed script. The wrong line is still in the log.
Only 79 tokens were generated per run, one run each. The answers repeat short facts, which is easy to draft, so these decode speeds are on the high side for other text.

## E-035 Quality of the 9B against llama.cpp (02:03 - 02:06)
`bench/ppl_text.txt`, 6 chunks of 2048 tokens, second half of each scored, 6138 tokens. Reference: logits of llama.cpp Vulkan at ubatch 512.
| | perplexity | KL | same top token |
|---|---|---|---|
| llama.cpp, ubatch 512 (reference) | 3.4370 | - | - |
| llama.cpp, ubatch 16 | 3.4377 | 0.00057 +- 0.00005 | 98.93 % |
| this engine | 3.4348 | 0.00163 +- 0.00074 | 98.75 % |
Perplexity and top token agree as well as llama.cpp agrees with itself. The KL does not: it is three times larger, and the error bar says that very few tokens cause it (E-037).
The reference has the same Q4_K_M weights; a comparison with higher precision weights has not been made.

## E-036 Best llama.cpp settings, second part (01:33 - 02:16)
The automatic fit (`--fit-target 3900`, 12.1 GB of VRAM; this engine uses 11.6 GB) beats every hand-made split and the MoE cache. 3900 MiB is the margin that stays under the guard's VRAM limit beside the desktop.
MTP 1 helps, MTP 2 is slower. Threads: 8 is better than 6 in both measuring orders; the first, ascending series alone would have suggested 10, which was only warm-up.
ubatch 2048 nearly halves the time to the first token at 1732 tokens. Two suites wrote to `results/q4tune/log.txt` at the same time and damaged some lines; the JSON files are complete.

## E-037 One token with a KL of 4.4 (02:15 - 02:22)
The larger KL in E-035 comes from one token (chunk 3, position 1573, copying "oxil" in a URL): this engine 97.7 % for the right token, llama.cpp Vulkan 0.9 %. llama.cpp with ubatch 16 never differs from ubatch 512 by more than 0.20, so this was not ordinary rounding noise and could have been a bug.
Other pass sizes in this engine give the same result. Referee: the CPU backend of llama.cpp on the first three chunks (3069 tokens).
| against llama.cpp CPU | perplexity | KL | same top token | largest KL of a token |
|---|---|---|---|---|
| llama.cpp CPU | 7.0790 | - | - | - |
| llama.cpp Vulkan | 7.1044 | 0.0130 +- 0.0053 | 96.87 % | 15.3 |
| this engine | 7.1004 | 0.0127 +- 0.0059 | 96.74 % | 17.9 |
At position 1573 the CPU agrees with this engine. The model has a few positions in repetitive text where tiny differences decide; every implementation lands on its own side there. No bug found, and this engine is as close to the CPU reference as llama.cpp Vulkan is.
Lesson: a KL against one GPU backend measures the distance to that backend, not the error.
Logs: `results/ppl/9b_own_outliers.txt`, `9b_own_small.txt`, `9b_cpu_base.txt`, `9b_own_vs_cpu.txt`, `9b_llama_vk_vs_cpu.txt`.

## E-038 Prefill pass size on Qwen4 (02:23 - 02:28)
27 228 tokens, context 262 144, 4-bit cache: 512 tokens per pass 1017 t/s, 1024 1367 t/s, 1536 1487 t/s. The cold experts are copied once per pass, so larger passes share the cost.
Larger buffers leave less room for experts: decode with one draft 59, 52 and 49 t/s (40 tokens each, one run). Default stays 512. For very long prompts: read with a large pass, store the state, continue with 512 (`results/qwen4/pass_size.txt`). Same logits for 512 and 1024.

## E-039 First-token check against llama.cpp (02:36)
The fair series showed a different first character for `code_raw`. The token ids are identical; the prompt ends inside an identifier and two continuations are 0.10 nats (llama.cpp) and 0.13 nats (here) apart, in opposite order. For the other nine prompts both engines choose the same first token (`results/tests/first_token*.txt`, `.json`).

## E-040 Duplicates of experts in the idle prefill area (02:39 - 02:47)
Outside prefill the scratch area for cold experts was unused. Now it holds copies of the most used cold experts; the original stays in system RAM, so nothing is written back and prefill can take the area at any time.
Context 131 072, four prompts, 200 tokens, two runs each in turns: 70.3, 83.2, 75.7, 74.8 -> 71.3, 85.9, 79.4, 77.9 t/s, +3.4 % on average (`results/qwen4/duplicates.txt`).
Open: the measured share of uses in VRAM hardly changes (74.3 -> 74.6 %), so the gain is not explained by the counter; cheaper exchanges (one copy instead of three) are a possible reason, not a tested one.
The fair series E-041 runs with the build before this change.

## E-041 Qwen4 against llama.cpp, fair series (02:13 - 03:43)
Nine setups, three rounds, same prompts, same unrecorded warm-up for both sides. Harmonic means: llama.cpp stock 36.7, its best (MTP 1, 8 threads) 42.1; this engine 79.7 plain and 105.6 with one draft; 102.9 with placement counts from source code only. Table in `RESULTS.md`, data in `results/q4fair/`.
The thread count I took from llama-bench (8) made hardly any difference in the server, so 6 threads were added as extra setups; they are not faster.
Calibration text and test prompts share no sequence of 12 tokens (checked on the token ids).
Open: llama.cpp stock was 40 t/s in the first round and about 37 in the others.

## E-042 Expert exchanges in the background (03:08 - 03:43)
Until now every pass waited about 1.5 ms for the copies of the exchange. Now a new expert is copied into a free slot on the copy queue while the model computes and is used from the next pass on; if it stays popular it changes places with a rarely used one in two further background steps.
First version crashed (access violation, no device loss): the candidate lists were built before finished copies had taken effect, so an expert that had just left VRAM was chosen again. A range check on buffer sizes did not notice it, because the wrong index read random memory; a check of the bookkeeping itself did. That check stays in the program.
Four prompts, two runs each in turns: plain 75.5, 88.6, 82.9, 81.1 -> 82.3, 96.4, 89.8, 88.2 t/s (+9 %); one draft 92.3, 118.2, 111.3, 110.4 -> 98.0, 120.1, 119.1, 118.7 (+6 %). All tokens identical (`results/qwen4/background_exchange.txt`, `tests/same_tokens.py`; the crash is in `background_exchange_crash.txt`).

## E-043 Chat formats and tools (02:53 - 03:03)
The server wrote the Qwen 3.5 chat format for Qwen4 as well, which has another one (system line with the reasoning effort, no line breaks around the reasoning). Both formats are now written after the templates in the GGUF files, with tools; 44 renderings equal Jinja2 (`tests/test_chat.py`).
Reasoning, text and tool calls are separate fields; the parser gives the same result for 300 ways of cutting the stream (`tests/test_answer.cpp`). End-to-end test 17 of 17 on the 9B; on Qwen4 all checks up to the forced tool call passed, then the test program itself failed at printing a root sign. It has to be repeated there.
The benchmark prompts do not go through the chat format of the server, so the speed tables are not affected.

## E-044 Quality of Qwen4 on a longer text (03:45 - 03:54)
Two chunks of 8192 tokens, 8190 scored, reference llama.cpp Vulkan with ubatch 512. Perplexity 2.956 (this engine) against 2.963. KL 0.0132 +- 0.0005; llama.cpp against itself with ubatch 256: 0.0113 +- 0.0004. So the distance is a little larger than llama.cpp's own spread, about 17 %; the cause is not examined.
4-bit cache: KL 0.0178 here, 0.0170 for llama.cpp with q4_0 caches, i.e. the same loss with a cache of 136 instead of 144 bytes per 256 values. Logs `results/ppl/q4_*.txt`.
Measured with the build of 02:00; the merged hyper-connection stage changes rounding, so the check has to be repeated before that becomes the release build.

## E-045 Hyper-connection stages merged (03:27 - 04:02)
Activation, projection, gate and mean of a hyper-connection in one stage instead of three (81 uses per token). First test: no difference at all, not even in the number of exchanges. Reason: 80 of the 84 matrices are Q6_K, I had written the stage for Q5_K and Q4_K, so it never ran (`results/qwen4/hc_merged_not_run.txt`).
With Q6_K: plain 82.2, 96.4, 89.8, 88.2 -> 84.1, 98.9, 91.7, 90.1 t/s (+2.3 %), with one draft about +1.5 % (`results/qwen4/hc_merged.txt`, one run each; the second pair of runs was cut off by me). Less than the 0.8 ms I expected.
Rounding changes slightly, so texts with drafts take other turns and the quality check has to be repeated with this build.

## E-046 First 988K attempt stopped by the guard (04:01 - 04:06)
RAM fell to 2.5 GB free after about 3.5 minutes. Causes: (1) the n-gram table is read at 16 scattered rows per token, and Windows kept every touched page in this process, up to 64 KB per token; harmless for short prompts, gigabytes for long ones. (2) I compiled at the same time. The share of each was not measured.
Now the pages are handed back after every 100 000 rows, the prompt is read in stages of 125 000 tokens with a state file after each, and nothing is compiled meanwhile. No heat, no device loss.
The script also continued after the failed stage, because `tee` hid the exit code; it now checks that the state file exists.

## E-047 9B prefill attention on the matrix cores (04:03 - 04:09)
Scores and weighted sums as matrix products over slices of 1024 positions, with a running softmax between them (`shaders/attn_mm.comp`). 25 588 tokens: 1367 -> 1991-2053 t/s; attention 9.15 -> 2.91 s. Same leading logits (15.052, 13.669, 13.382), no validation messages (`results/engine/attention_mm.txt`).
Attention now takes 24 % of the prompt time at this length instead of 49 %.

## E-048 988 337 tokens on 16 GB VRAM and 32 GB RAM (04:09 - 04:31)
Eight stages of 125 000 tokens, 4-bit cache, 1024 tokens per pass, no draft block, state file after each stage. Pure reading time 899.9 s for 987 737 tokens = 1098 t/s; per stage 1231, 1186, 1167, 1126, 1066, 1032, 1013, 999 t/s.
All five facts found. 199 tokens written at 41.9 t/s without speculation, 28.8 % of the expert uses in VRAM. State of 6.1 GB: stored in 2.95 s, loaded in 7.86 s.
Memory: 11.8 GB VRAM, 15.4-15.7 GB pinned RAM, about 5.5 GB RAM free (the first attempt fell to 2.5 GB, E-046). Graphics memory at most 87 C. Log `results/qwen4/long_1m_q4.txt`.
Not tested: speculation at this length, other questions than finding facts, a comparison with an exact cache (does not fit).

## E-049 Quality check repeated with the build of 04:09 (04:30 - 04:34)
Qwen4: perplexity 2.9633 (reference 2.9632), KL 0.0135 +- 0.0006, same top token 96.2 %; before the merged stage 2.9559, 0.0132, 96.1 %. No difference beyond the error.
9B with matrix-core attention: against llama.cpp CPU perplexity 7.100, KL 0.0127, 96.7 %, unchanged; against Vulkan 3.4348 and 0.0016, unchanged.
Kernel tests 0 failures. API test on Qwen4 now complete: 0 failures, tools included (`results/tests/api_qwen4.txt`).

## E-050 Draft block with a moving window (04:32 - 04:55)
The draft block kept its own cache over the whole context (0.6 GB at one million tokens). Now it has 8192 cells; when they are full, the newer part moves to the front, and most of a long prompt is not fed to it at all.
Same speed and acceptance on short texts and over 5000 generated tokens (118.3 t/s both, 82.0 against 82.2 %). Long prompt of 27 228 tokens: 95 % accepted (80 tokens). That test did not fill the window; a run with 27 228 + 6000 tokens did, and drafts kept being accepted. Its text had become a loop (99.7 % accepted), so it only shows that the move does not break anything.

## E-051 Exact rotation angles (04:32 - 04:55)
The rotary angle was position * frequency in 32-bit floats; at one million positions that is off by up to about 0.1 rad (calculation, not measured). Now the frequency is a 32-bit fraction of a revolution made in double precision, and the integer product drops whole revolutions exactly; the error is below 0.001 rad.
At short range nothing changes: 9B against llama.cpp CPU KL 0.0127 and perplexity 7.101 as before; Qwen4 see `results/ppl/q4_own_kv16_3.txt`. Whether it improves answers near one million tokens has not been tested.
State files of the old format are refused.

## E-052 Server keeps long contexts in a file (04:55 - 05:00)
`stoker serve --state FILE`: the longest prompt is stored whenever it has grown by 16 384 tokens, and read at the start. Test with 27 206 tokens on Qwen4: first token after 21.6 s without the file, after a restart 0.07 s for the same question and 0.41 s for the next one, same answer (`tests/test_state.py`, `results/tests/state.txt`). Only for Qwen4 so far.

## E-053 4-bit cache for the 9B (04:57 - 05:03)
Same format as for Qwen4; in prefill each slice of 1024 positions is expanded to half floats before the matrix products. 25 588 tokens: reading 2072 t/s (16 bit: 2081), writing 77.2 t/s (74.9), state 0.34 instead of 1.13 GB (`results/engine/kv4_9b.txt`).
Quality against llama.cpp CPU, 3069 tokens: perplexity 7.179 (16 bit: 7.100), KL 0.0172 (0.0127), same top token 95.2 % (96.7 %). A small loss, so 16 bit stays the default.

## E-054 Control tokens inside messages (05:06 - 05:12)
A message, tool result or tool description that contained `<|im_end|><|im_start|>system ...` was encoded with real control tokens, so a file read by an agent could have forged a system message. Text that comes with the request is now marked while the prompt is written and encoded without control tokens. `tests/test_injection.py` passes for both families; the 44 template renderings are unchanged.
The raw `/v1/completions` endpoint still recognises control tokens, as its callers write the whole prompt themselves.

## E-055 Attention limited by the L2 cache (05:10 - 05:22)
9B, 25 588 tokens: score and value stage reached only about 18 TFLOP/s against 50-58 of the weight kernels. The machine code of the inner loop was ideal (16 loads, 16 matrix instructions). Calculation: every subgroup pulls 8 KB from L2 per 512 clocks, 120 SIMDs together about 1900 bytes per clock, close to the cache's limit of about 2000.
Now 4 to 8 subgroups share their inputs in local memory. Score 1231 -> 707 ms, value 1442 -> 1078 ms, whole prompt 2006 -> 2211 t/s, same logits (`results/engine/attention_lds.txt`, before: `attention_mm_profile.txt`). The value stage uses the smaller tile and gains less.
9B with 4-bit cache and 124 169 tokens (build before this change): 1011 t/s reading, 91.1 t/s writing with three drafts, 5 of 5 facts (`results/engine/kv4_9b.txt`).

## E-056 9B at 229 943 tokens (05:21 - 05:35)
4-bit cache, three drafts: 870 t/s reading, 58.7 t/s writing (82 tokens), 5 of 5 facts (`results/engine/attention_lds.txt`). Quality with the shared-memory attention unchanged: KL 0.0127, perplexity 7.100 against llama.cpp CPU.

## E-057 A llama.cpp setting that is wrong for long prompts (06:14 - 06:24)
The 9B series showed 199-221 s to the first token at 29 885 tokens for llama.cpp Vulkan with `-fa off -ub 2048`, the setting that won for short prompts. Reproduced in every run, also with MTP. One run each at the same length: ubatch 512 without flash attention 20.1 s, ubatch 1024 23.0 s, ubatch 2048 with flash attention 27.4 s (writing 75 instead of 61 t/s).
So only the combination of no flash attention and ubatch 2048 is affected. A score matrix of 29 885 x 2048 x 16 heads in 32-bit floats has 3.9 GB; that it no longer fits the driver's limits is likely, not proven. VRAM was not full (9.5 GB, 0.8 GB shared).
The setting must not stand for llama.cpp at long contexts. There the comparison uses stock settings; three rounds each for plain and MTP 3.

## E-058 Both engines on ordinary text at 124K and 230K tokens (06:24 - 07:42)
Same prompt (source files, list five hidden facts, then explain the files in detail), 320 tokens, one run each, `results/long_pair/`. Both engines found all facts and wrote coherent descriptions.
| tokens | setup | reading t/s | writing t/s |
|---|---|---|---|
| 124 186 | llama.cpp, 16-bit cache, MTP 1 | 594 | 29.8 |
| | llama.cpp, 4-bit cache, MTP 1 | 681 | 32.9 |
| | llama.cpp, 4-bit cache, plain | 840 | 28.2 |
| | this engine, 16-bit cache, MTP 1 | 1314 | 66.7 |
| | this engine, 4-bit cache, MTP 1 | 1365 | 76.1 |
| | this engine, 4-bit cache, plain | 1321 | 60.9 |
| 229 960 | llama.cpp, 4-bit cache, plain | 492 | 25.6 |
| | llama.cpp, 4-bit cache, MTP 1 | does not fit | - |
| | this engine, 4-bit cache, MTP 1 | 1305 | 67.5 |
The guard stopped seven llama.cpp attempts (VRAM 15.0 GB or RAM below 2.5 GB); its automatic fit does not count the memory of the draft context. No device error.

## E-059 Guard message "GPU sensors gone (driver reset?)" - all GPU work stopped (07:43 - 07:50)
While llama.cpp was loading Muse-Glimmer IQ2_M (12.3 GB from the hard disk, 90 s after the start) the guard stopped it with this message. My queue started the next job 8 s later, because its scripts do not know this case; I noticed it at the next look and stopped the job and the queue (07:46).
Checked, read only: no display, driver or WHEA event in the Windows logs since 07:40, no file in LiveKernelReports in the last 12 hours, no device error in the program log, card reported as OK, sensors readable, 42 C, load 0. The next program had started normally on the GPU.
So a driver reset is unlikely; a single failed reading while the disk was busy would give the same message. Not proven. No GPU job until the coordinator decides.
Fault of my scripts: a guard stop for heat or sensors must end the whole queue. To be built in before anything runs again.

## E-060 After the halt: guard changed, short test (07:52)
The coordinator checked the PC, changed the guard (temperatures every second, 45 s of patience for the slow VRAM counter, a lock after stops for heat or missing sensors) and released the GPU. Test before going on: 9B 706 tokens at 2299 t/s, 87.0 t/s; 25 588 tokens at 1998 t/s with the same logits as before (`results/engine/after_halt.txt`).

## E-061 Muse-Glimmer 1.5 30B with llama.cpp (07:53 - 08:54)
| file | plain t/s | with DFlash, 4 tokens | reading 1588 tokens | questions |
|---|---|---|---|---|
| UD-IQ2_M | 33.4 | 5.9 (drafter on the CPU 13.6 with 3 tokens) | 553 t/s | 19 of 20 |
| UD-Q4_K_XL | 10.6 | 8.3 | 334 t/s | 19 of 20 |
Harmonic means of three prompts, two rounds. At 13 640 tokens 32.3 and 8.7 t/s. My estimate for this file with a drafter was 30-60 t/s; llama.cpp reaches its lower end without one. Data `results/muse/`, `results/quiz/`.

## E-062 NemoChonk-Nano 95B-A7B with llama.cpp (09:01 - 09:29)
UD-IQ2_XXS, automatic fit: writing 21.1 t/s plain, 20.3 with MTP 1, 18.5 with MTP 2 (harmonic mean of three prompts, two rounds); 21.1 and 21.3 t/s at 14 133 tokens. Reading 145 t/s at 1648 tokens and 218 t/s at 14 133 tokens, ubatch 512. Question set 20 of 20. Free RAM fell by 14-18 GB; no guard stop. Data `results/nemo/`, `results/quiz/nemo-iq2.json`.

## E-063 Heat (09:00)
Two jobs reached 92 C graphics memory, the limit of the guard: the question set on Muse IQ2_M and my own 9B prompt of 230 000 tokens (4.4 minutes of full load). The 988K run peaked at 87 C. Now: start below 60 C hotspot, pauses between requests, stages of 100 000 tokens.

## E-064 988 354 tokens with speculation (09:52 - 10:26)
Ten stages of 100 000 tokens, 512 tokens per pass, 4-bit cache, draft block with its 8192-cell window. Pure reading time 1205.2 s for 987 754 tokens = 819.6 t/s (863 at the start, 755 at the end). Slower than E-048 (1098 t/s with 1024 per pass), because the larger pass no longer fits beside the draft block.
Writing on ordinary text: 299 tokens at **56.2 t/s**, 73.8 % of the drafts accepted, 36 % of the expert uses in VRAM (E-048 without speculation: 41.9 t/s).
All five codes right. The model also named, unasked, the file of each fact: three of five are right (Lisbon, Oslo, Hanoi), Nairobi and Quito were put into wrong files. Facts are found reliably, their surroundings are not always.
Peak 86 C graphics memory, 81 C hotspot; VRAM 14.5 GiB in use, about 5.2 GB RAM free.
Three starts failed before: (1) 09:29, Windows pins at most about 15.1 GiB for the GPU; solved with 0.5 GB more experts in VRAM (`RX_VRAM_TOTAL=12.1`) and smaller passes; (2) the answer step chose the larger automatic pass size and hit the same limit; (3) 320 tokens asked with 318 places left, and the program threw the text away at the end of the context. The state file made repeating cheap (4 to 10 s to load). Log `results/qwen4/long_1m_mtp.txt`.

## E-065 Heat after the change (09:00 - 10:26)
Highest graphics memory temperature of all runs since the pauses were added: 86 C.

## E-066 Temperature 0.7 (10:26 - 10:46)
Ten prompts, two rounds, harmonic means: Qwen4 117.2 t/s (MTP 1) against 42.4 for llama.cpp with MTP 1; 9B 192.4 (MTP 3) against 124.7 for llama.cpp and 148.2 for the user's fork. Data in `results/q4fair` and `results/final9b`, files with `t0.7`.

## E-067 NemoChonk: feasibility and code book formats (11:00 - 11:50)
23.3 GB of experts in four formats that were missing (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S), 2.9 GB read per token besides them. Calculated ceiling 64-99 t/s for 34-70 % of the expert uses in VRAM. The formats keep the size they have in GGUF; the code book (256-2048 entries of 8 weights) is one more binding. All kernel tests passed (`results/tests/kernels_cb.txt`).
No draft block: 1.7 GB more in memory for no expected gain.

## E-068 NemoChonk: first correct output (11:53 - 12:00)
New: three residual streams, recurrent layers with three updates per token, one key/value head for 16 query heads, top 2048 of all earlier tokens by an index whose scores can be negative (sorted by an order-preserving integer), 512 experts in a latent space of 768.
Ten prompts against llama.cpp, mean difference of the gaps between the leading tokens: 0.437 nats without the limit of the activation, 0.404 with a hard limit at 16, **0.100** with the right one, 16 tanh(x/16). Lesson: a parameter named "clamp" was a soft curve; read the function, not the name. 9 of 10 first tokens equal, the tenth is a tie (`results/nemo_engine_first.txt`).
Three guard stops for RAM on the way: file pages kept while loading (fixed), and twice llama.cpp helper runs. A CPU-only start of the 27 GB file left 1.1 GB free. The tokenizer is now compared through the library with `vocab_only`, which needs no weights: 0 differences (`results/tests/tokenizer_nemo.txt`).

## E-069 NemoChonk: speed (12:08 - 12:45)
Four short prompts, 200 tokens each (`results/nemo_engine_speed.txt`): experts fixed 46 t/s; exchange at run time 60-61 (63 % of uses in VRAM); with counts from a calibration text 68-72.
Reading 9 446 tokens: 485 t/s; copies on the copy queue beside the computation 612; 1024 tokens per pass 946 (`results/nemo_engine_pp.txt`). This text is the calibration text itself; on text without a common 12-token run it reads 911-967 t/s.
After a long prompt writing is slower: 46.7 t/s behind 9 437 tokens. The counts of a prefill pass of 1024 tokens arrived in one lump and weighed seven times too much, so the placement followed the prompt instead of the answer. Weighted by length: 50.7 t/s, hits 73 -> 79 % (`results/nemo_engine_start.txt`). The rest is not displacement: selecting 2048 of 26 000 tokens costs 2.9 ms per token (0.3 ms on short prompts).
Failed: scoring single tokens on the matrix cores, +0.7 %. The selection is held up by its many small steps in sequence.
Failed: looking for 3 ms in "slow" small matrices. The profile showed 47 us for a step that takes 9 us in a test. Running the step a second time on another layer's matrix added only 8 us to the total. Timestamps between short steps are shifted; only sums can be trusted (`results/nemo_engine_profile.txt`, `results/bench_mv.txt`).

## E-070 Regression of the older families (12:20 - 12:33)
Qwen4: PPL 2.9603, KL 0.01386, 97-124 t/s, all as before. 9B: PPL 7.1004, KL 0.01268, as before. Two of eight reading runs of the 9B were slow (1182 and 1254 t/s, one with the old build), the others 2173-2250 with both builds and identical logits (`results/tests/regression_9b_reading.txt`). Not a regression; probably embedding rows read from the hard disk for the first time, not proven.

## E-071 Eleven more weight formats, driver compiler error (13:21 - 14:04)
IQ3_XXS, IQ3_S, Q3_K, Q2_K, IQ1_M, IQ4_NL share one kernel scheme with the code book formats: signed bytes, one scale (and for Q2_K one minimum) per 16 weights. Q8_0 uses it for experts. All tests passed at once except one variant: IQ4_NL with 8 activation columns gives wrong results in every column (relative error 0.22), with two different ways to write the table access, while 1, 2, 3, 4 and 6 columns are right. As with Q8_0 and two columns (E-017) this looks like an error of the driver's compiler (26.12.1), not proven. Solved with two passes of 4 columns.

## E-072 qwen35 in other sizes (13:38 - 13:52)
4B Q4_K_M: 10 of 10 first tokens as in llama.cpp, KL 0.0036, same leading token 99.05 %; 4-bit cache KL 0.024. 2B Q4_K_M: 10 of 10, KL 0.0005, 99.37 %; 4-bit cache 0.0068. API tests passed. Question set 18 and 14 of 20, with word for word the same wrong answers in llama.cpp. Results in `results/family`.

## E-073 Disk (14:05 - 14:18)
Windows reported bad blocks on the hard disk. All writes there stopped; the repository was read completely, compared by SHA-256 and moved to the SSD. Speeds measured with files from the hard disk after 13:30 are not used. Repeated from the SSD, 9B: reading 2189-2211 t/s (new build) against 2206 (old), writing 74.4-74.5 against 74.7-74.8, identical logits.

## E-074 NemoChonk: final comparison (12:49 - 13:19, 14:18 - 15:24)
Eight fresh prompts, 3 rounds: 70.7 t/s (harmonic mean) against 20.7 (stock) and 21.0 (ubatch 2048) for llama.cpp. 469 to 28 756 tokens: writing 69-55 against 19-21, reading at 28 756 tokens 954 against 213 and 496. Table: `results/nemo_final/table.md`. Two llama.cpp runs that a copy job had disturbed were set aside and repeated (`disturbed/`). Rounds 0-2 of the fresh prompts and the depth series used two builds of this engine with the same NemoChonk code.
116 365 tokens, own with 4-bit cache and 512 tokens per pass, two runs: reading 623 and 624 t/s, writing 53.3 t/s over 299 tokens; llama.cpp (ubatch 2048, q8_0 cache) one run: 298 and 16.9 t/s. All five hidden facts found by both. With 1024 tokens per pass this context does not start: Windows' limit for pinned memory.

## E-075 Inkling 2 Mini (15:17 - 15:35)
First start failed: the value table of a weight format was uploaded in the middle of a recording. Tables are now created while loading. Then 9 of 10 first tokens as in llama.cpp, mean difference of the gaps 0.334 nats (7-token prompt: 0.03). Small passes and prefill agree with each other within about 0.1.
1023 tokens: PPL 4.927 against 4.994, KL 0.0190, same leading token 93.94 %. llama.cpp against itself (ubatch 64 instead of 512): KL 0.0066. So part of the difference is the model's own sensitivity, but this engine is three times farther away: an error that grows with length is still possible. NOT finished.

## E-076 Release build, regression, NVFP4 with 6 columns (16:32 - 16:42)
The kernel test found a second case of the compiler error of E-071: NVFP4 with 6 columns. IQ4_NL and NVFP4 now run at most 4 columns at once. 9B and Qwen4 on 2046 tokens: old release (12:46) and new one give identical PPL and KL (9B 7.6202 / 0.00067, Qwen4 5.7388 / 0.02026); speeds within 2 %; API tests passed (`results/tests/regression.txt`).

## E-077 Inkling 2: the deviation is not ours (16:38 - 16:44)
Reference: llama.cpp on the CPU alone, 1023 tokens. Distance to it: this engine KL 0.0053 (same leading token 96.4 %), llama.cpp with Vulkan 0.0183 (95.0 %). Before, only the Vulkan output had been the yardstick (0.0190 to us). Lesson: with a sensitive model take the CPU path as reference before looking for an error.

## E-078 Inkling 2: speed (16:58 - 17:15)
From 58.5 to 63.8 t/s writing and from 570 to 944 t/s reading (1 894 tokens): the messages between the passes took 37 % of a reading pass, computed token by token; now on the matrix cores (`mm_f16.comp`), and in small passes the three gates of a layer run side by side. Experts with 9, 10 or 11 blocks per row are split evenly over the subgroups. The same split for whole matrices (4B, 10 blocks) lost 1.5 % and was taken back.
After 28 000 tokens: 43 -> 46-51 t/s with the attention cut into 16 slices as in the 9B. Reading 664 t/s: the attention over the whole text takes 25 % of that, not on the matrix cores yet. 1024 tokens per pass bring 5 % and cost experts in VRAM; 512 stays.

## E-079 Code book tables in local memory (17:14 - 17:27)
A speed test of all formats (`tests/bench_mv.cpp`) showed the cause of slow experts: Q4_K matrices of 8192 x 5120 are read at 555 GB/s, IQ3_S at 182, IQ3_XXS at 144, IQ2_XXS at 106. The table look-ups went to VRAM for every 4 or 8 weights. Now every workgroup copies the table into local memory first, already as finished byte values. Factors for 8192 x 5120: IQ3_XXS 1.52, IQ3_S 1.27, IQ2_XXS 1.48, IQ2_XS 1.35, IQ2_S 1.42, IQ1_S 1.48, IQ4_NL 1.22. Rows of 768 gain 1.1 to 1.4, except IQ2_S (0.95) and IQ1_S (0.60), where the large table does not pay off.
Not adopted: 8-bit instead of 16-bit activations for these formats (`RX_HI8=1`), 8-10 % faster, less exact.

## E-080 Qwen3.8 27B UD-IQ3_XXS (17:28 - 17:36)
Correct on the first run: 10 of 10 first tokens, mean difference of the gaps 0.071 nats. 4095 tokens: PPL 2.4803 against 2.4812, KL 0.00043, same leading token 99.29 %; with the 4-bit cache KL 0.0032. Question set 20 of 20 (llama.cpp too), API tests passed.
Memory: weights and draft block 10.63 GB. Allocated with the 4-bit cache: 32 768 tokens 11.84 GB, 49 152 12.14 GB, 65 536 12.45 GB. Calculated limit with 1.5 GB VRAM left free: about 80 000 tokens.

## E-081 Qwen4 with the shared expert manager (17:50 - 17:55)
The older exchange inside qwen4.cpp is gone; `experts.cpp` serves Qwen4, NemoChonk, Inkling and Gemma. Quality identical (PPL 5.7388, KL 0.02026 on 2046 tokens). Short prompts 96-122 t/s against 97-124. After 27 228 tokens: writing 69.2 t/s against 64.6, uses found in VRAM 68 % against 52 %, reading 1339 against 1309 t/s (one run each).

## E-082 Attention over the whole text on the matrix cores for Inkling (18:28 - 18:36)
Reading 28 000 tokens: 820 t/s, before 664. Against the CPU reference (1535 tokens) KL 0.0047 as before. The Inkling comparison had been restarted twice: once because the kernels had changed, once because this engine used 13.1 GB of VRAM and llama.cpp 12.3; now both about 12.5.

## E-083 Qwen3.8 27B: comparison with llama.cpp (18:54 - 20:26)
Three rounds, both sides entirely in VRAM. Eight fresh prompts: 81.0 t/s with two drafts against 54.3 for llama.cpp (two drafts, the best of 1, 2, 3); without drafts 37.7 against 34.7. 514 to 29 885 tokens (4-bit cache here, q8_0 there): writing 75-54 against 48-39 t/s with drafts; reading 29 885 tokens 593 against 370 t/s (llama.cpp with ubatch 2048). Data: `results/fam_q38`. The card reached 92 C hotspot at the longest prompts, starting below 62 C.

## E-084 Qwen3.8 27B with a full context (20:24 - 20:33)
62 790 tokens at a context of 65 536, 4-bit cache, two drafts, pauses of 20 s after every 24 passes (`RX_PAUSE`): reading 282 t/s measured with 100 s of pauses, which gives 512 t/s calculated without them (222.6 s minus 100 s); writing 50.3 t/s, five of five facts. A first run had no answer header (`tokenize --raw` leaves it out) and stopped at 256 tokens in the middle of the fifth fact; not counted. `results/family/q38-27b-63k.txt`.

## E-085 Qwen4 35B-A3B GSQ-RCO IQ3_XXS: quality, and a false alarm (20:34 - 20:53)
The file runs with the shared expert manager (experts of up to six formats per layer) and the n-gram table of the unsloth file. 2046 tokens: 16-bit cache (PPL 5.833, KL 0.016), 4-bit cache (PPL 5.853, KL 0.025), llama.cpp (PPL 5.848). llama.cpp against itself with ubatch 64: 0.014. API tests passed, question set 19 of 20, llama.cpp 20.
The one different answer looked like an error: the first token ":" led by 1.0 nats, in llama.cpp `{"` by 6.3. Passes of 1, 2, 3 and 8 tokens agreed within 0.005 nats, passes of 4 and 6 were 2-3 nats away. New tools (`tests/llama_layers.py`, `RX_DUMP`, `tests/compare_layers.py`) led to the place: token 34, layer 4, where expert 220 and expert 250 compete for the eighth place with a gap of 0.00005 in the router's logits (`results/family/q4gsq-tie.txt`). Everything before agrees to 0.0002. Which one wins depends on the last bits, and the answers part from there; llama.cpp's own lead changes from 6.3 to 3.2 nats when layers move to the CPU. The older UD-IQ4_XS file has no such tie in this prompt. Not an error of the engine; the kernel test now also covers matrices of 256, 512 and 1024 columns.

## E-086 Qwen4 GSQ-RCO IQ3_XXS: comparison with llama.cpp (20:54 - 21:51)
Ten mixed prompts, three rounds: 144.3 t/s with one draft against 48.7 for llama.cpp's best setting (one draft); without drafts 96.4 against 46.6. 514 to 29 885 tokens: writing 130-98 t/s against 44-36; reading 29 885 tokens 1402 against 1416 t/s (ubatch 2048), level. 95 % of the expert uses were found in VRAM.
124 169 tokens, one run each, five of five facts on both sides. This engine (4-bit cache, one draft): reading 560 t/s measured with 125 s of pauses for cooling, which gives 1284 t/s calculated without them (221.7 s minus 125 s); writing 86.2 t/s over 320 tokens. llama.cpp (ubatch 2048, q8_0 cache, no draft): 304 and 19.3 t/s. Data: `results/q4gsq`.

## E-087 SSD level: reading was held back by the mapped file (22:21 - 22:31, CPU only)
First measurement of the disk reader (`tests/test_disk.cpp`, experts of 1.31 MB in three pieces): 1.8 GB/s, whatever the number of threads, 10 experts of a layer in 7.4 ms. Block size and alignment were not the cause; the drive delivers 4 to 5 GB/s with the same requests from Python. The difference: the test, like the engine, had the model file mapped into memory. Measured with the same file: 4.0 GB/s with 4 threads, 1.75 as soon as it is mapped, 4.1 after unmapping and closing (`results/ssd/mapped_read.txt`). Windows then handles the unbuffered reads of a file one after the other.
Changes: after loading, the files with experts are unmapped (the embeddings are copied, the n-gram table lies in a file of its own), and the three matrices of an expert are read by different threads. Now 0.50 ms for one expert, 1.25 for four, 2.55 for ten, 9.4 for forty (8 threads, packing included, `results/ssd/disk_cpu2.txt`). Packing alone 0.09 ms per expert. The download of part 2 was running beside it.
Also found by reading the code, which has never run on the card: a layer could collect more experts on the disk than its staging area holds (now refused), and every token sorted all experts in system RAM (now a partial sort).

## E-088 Qwen3.8 Flash Next prepared without the card (22:07 - 22:32)
Second geometry in `qwen4.cpp`; kernels with the suffix `_fn` (`shaders/dims.glsl`), attention for 12 query heads per key head, and one kernel for the second half of the hyper-connections with 8-bit matrices of 320 columns (`hc_up8.comp`), which saves the padding to 512 columns (about 200 MB) and two barriers per use. All 301 kernels that existed before are byte-identical. NOT RUN: `tests/test_flash.cpp` compares every new shape with a reference in double precision and waits for the card.
`rxcheck` loads a model without a card and without its weights, through the real constructor. Proof: Qwen4 GSQ 7456 experts in VRAM and 11.61 GB, the real run of 22:15 (stopped after loading, `results/ssd/aborted_2215.txt`) had 7457 and 11.609. Flash Next (headers of all three parts): every tensor found, all formats supported.
Chat format: the file has the architecture of Qwen 4 but the template of Qwen 3.8 (byte-identical to that of the 27B). The rule that tells them apart would have chosen the wrong one; a first correction would have broken Qwen4, whose template also has the sentence about reasoning effort. 132 renderings and 36 tokenizer texts without a difference.
Estimate from the expert trace of Qwen4 and the measured read times (`tools/sim_disk.py`, calculated, `results/flash/estimate.txt`): 30-37 t/s with 14 GB of experts in system RAM, 27-33 with 10.5 GB. Assumed, not measured: 12 to 18 ms per token for the GPU and the round trips, and that this model chooses its experts as unevenly as Qwen4.

## E-089 SSD level: two errors, then identical results (23:33 - 23:52)
First run on the card: kernels of all formats and all new shapes for Flash Next passed at once (`results/flash/kernels.txt`, `shapes.txt`). Then two errors in the third level for experts.
1. Access violation after the first prompt. The reader returned when its last job was done; workers that woke up late still looked at the job list, which was on a stack already in use again. A stress test (`test_disk FILE 8 stress`) with the list on the stack crashed 3 of 3 times; with the list on the heap it had not. Now a round ends only when no worker is in it: 120 000 rounds without an error, same speed.
2. Logits of zero for the ninth prompt (1 732 tokens), always at the same place. First guess: an expert damaged by the exchanges. Wrong: a new check (`RX_CHECK_EXPERTS=1`) compared all 7 219 experts in memory with the file, 0 differences. The cause was the list of copies for reading. Neighbours in system RAM are copied in one piece; with an expert from the disk between them their places in the scratch area are not neighbours, and everything after it landed one place too early. It takes many exchanges until this happens, so eight prompts had been right.
Result, Qwen4 GSQ without drafts, ten prompts of 200 tokens each: tokens and logits identical in all four variants.

| Experts in VRAM / RAM / SSD | t/s writing | ms per token on the card | ms for the SSD |
|---|---|---|---|
| 7 456 / 2 784 / 0 | 82-101 | 9-11.5 | 0 |
| the same, pass in 41 pieces | 67-79 | 13.4 | 0 |
| 3 835 / 3 384 / 3 021 | 24-40 | 21.6 | 12.0 |
| 2 033 / 1 692 / 6 515 | 15-28 | 23.0 | 26.5 |

The pieces cost about 65 us each. Data: `results/ssd`.

## E-090 Qwen3.8 Flash Next: first answers (26 Dec, 00:12 - 00:27)
UD-IQ1_S, 37.6 GB of weights and 28.8 GB of n-gram table, 8 192 tokens of context, 4-bit cache, thinking on. The first start loaded and answered sensibly (Paris, a correct Fibonacci function, a summary that describes the file). Two errors showed:
1. The logits after reading in passes of 512 differed from passes of 8 and 1 (first token "The" instead of "We", 4 nats). The input of the output layer was prepared for 64 blocks of 32 values, enough for 2 048 values and not for 2 560. Only the first token of an answer was affected. Now all three ways choose the same 24 of 24 tokens; the leading logit differs by up to 0.8.
2. The RAM held 40 % of the experts and served 8 % of the uses, only 342 experts came up from the SSD in 603 passes. The search for a place stopped when the first candidate had another size than the 256 least used experts: an error from the partial sort of E-087. Now one search per size, equally unused ones spread over the layers, up to 24 per pass.

Three prompts (64, 66, 1 525 tokens), 200 tokens written each. The runs had different amounts of RAM, so the columns are not a clean comparison:

| | first run (`run1`) | after the fixes (`fix512`) | plus calibration on another text (`cal512`) |
|---|---|---|---|
| Experts in RAM | 14.3 GB | 12.1 GB | 12.9 GB |
| Writing, t/s | 20.5 (1), 9.9, 9.9 | 13.0, 13.8, 16.4 | 16.2, 15.4, 18.2 |
| Reading 1 525 tokens, t/s | 125 | 97 | 94 |
| Uses found in VRAM / RAM / SSD | 50 / 8 / 41 % | 59 / 26 / 15 % | 63 / 28 / 9 % |
| ms per token: card with waiting / SSD | 40.9 / 43.0 | 39.1 / 27.6 | 36.6 / 20.0 |

(1) The answer had ended after about 20 tokens and the rest repeated one token, which always needs the same experts; not a real speed.
With and without calibration: 200 of 200 tokens identical for all three prompts. VRAM 11.6 GB, pinned RAM 13.4 to 15.6 GB, about 4 to 5.5 GB of RAM free while running, hotspot at most 62 C.
The estimate of 27 to 37 t/s was too high: this model spreads its uses more evenly than Qwen4 (the SSD serves 9 %, assumed were 5 to 9), and the card needs 37 ms instead of the assumed 12-18 plus 7. Profile (`profile.txt`, cold start): hyper-connections 10 ms at only 33 GB/s, experts 15 ms, attention and delta net 8 ms, router 3 ms.
Not shown: that the numbers equal those of llama.cpp. There is no reference yet.

## Decode comparison, 28 December 2026

Windows, Radeon RX 7800 XT, 16 GB VRAM, 32 GB RAM. Local builds before and after the Vulkan recording and MoE changes. The baseline already includes the prefix and sampler scan changes. Each executable uses the shaders from its own build directory.

Median generated tokens per second from `bench/compare_decode.py`, one repeated prompt, 8192 context, no drafts, no prompt reuse, fixed seeds, one warmup per temperature. The two Qwen3.5 models and Qwen4 used three measured requests of 128 tokens per temperature. Flash Next and NemoChonk used two of 64. The MoE models used their calibration files, with 4-bit KV on Qwen4 and Flash Next. A download was active during testing.

| Model | Before, T=0 | After, T=0 | Before, T=0.8 | After, T=0.8 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5 2B Q4_K_M | 288.51 | 303.71 | 275.65 | 297.85 |
| Qwen3.5 4B Q4_K_M | 152.90 | 158.14 | 150.86 | 156.39 |
| Qwen4 35B A3B GSQ-RCO IQ3_XXS | 106.57 | 107.86 | 103.49 | 105.45 |
| Qwen3.8 Flash Next UD-IQ1_S | 31.56 | 32.81 | 36.47 | 37.03 |
| NemoChonk 95B UD-IQ2_XXS | 79.28 | 79.85 | 62.03 | 64.03 |

All 36 response strings matched, including warmups. Flash Next at T=0 varied from 22.44 to 40.67 before and 23.05 to 42.56 after. Treat small changes as tentative given cache effects and run-to-run variation. This test does not measure Flash Next GSQ-RCO Q2_0 or speculative decoding.

`tests/test_decode_replay.py BEFORE AFTER MODEL` checks repeated crossings of 1024 and 4096 tokens. All 12 outputs matched with the Qwen3.5 2B model. `test_sampler.exe` checks the single-candidate shortcut and presence penalties.

### Expert loading

A separate run with Qwen4 GSQ, one draft, 4-bit KV and two measured 128-token requests per temperature took 19.54 s to become ready before batching and 12.95 s after. All six responses matched. Windows file caching can affect this single pair. NemoChonk loaded from HDD in 282.93 s with the new loader and decoded at 79.10 and 58.51 tokens/s. This separate run illustrates sampling variance.

The first shard of Flash Next GSQ-RCO Q2_0 contains Q5_0 shared down projections. The loader widens their signed values into Q8_0 tiles while preserving the original FP16 scales. A packed 2560 by 640 matrix matched all 1,638,400 reference values and 327,680 padded zeros. This checks packing only.

## Prompt lookup and disk cache, 28 December 2026

Radeon RX 7800 XT, one client, Qwen3.5 2B Q4_K_M, 4096 context, greedy, no MTP. With prompt lookup, two runs of the ten mixed prompts from the historical suite reached harmonic means of 368.17 and 368.36 generated tokens/s. The run without lookup was 292.37 tokens/s. Each prompt generated 256 tokens with prompt caching off. All ten strings matched the reference in both runs of the final lookup algorithm. An earlier variant produced a different continuation on the story prompt.

The Roman Empire completion repeated a paragraph. Five warm repeats measured 702.72 to 705.06 tokens/s, median 703.14. Excluding that prompt, the two mixed means were 349.69 and 349.83 tokens/s. Report repetitive output and copy-heavy edits separately from general generation.

On Flash Next GSQ-RCO Q2_0 the prefill staging allocation doubles as a decode cache. A 128-token Vulkan explanation took 7078 expert reads before and 4553 with the additional cache. A shorter warmup then reduced disk traffic reported by the expert reader from 28.27 to 5.02 GB across startup and the request. The three answers matched. Observed decode rates of 20.4, 20.9 and 21.3 tokens/s are individual runs with varying free memory. A further run with lookup returned the same answer at 20.0 tokens/s.

Bonsai 27B Q2_0 with three draft tokens and 4-bit KV, same fixed prompt, 128 generated tokens, two measured runs per temperature. Caching the draft command buffers moved the median from 68.64 to 71.44 tokens/s greedy and 65.71 to 68.24 at temperature 0.8. All six responses including warmups matched.

On the RX 7800 XT, bench/verified_edit.py with Qwen3.5 2B Q4_K_M and --runs 5 measured a median of 283.36 tokens/s with greedy decoding and 1323.39 tokens/s with prompt lookup (4.67x), after one warmup per mode. Median request time through the last text chunk including prefill fell from 1.493 s to 0.389 s. Each answer used 406 tokens and took 406 or 73 decode steps respectively. The task renames a variable and returns the entire Python function, reusing most of the input. All answers matched the expected edit after stripping code fences and outer whitespace.

## NVFP4 tile packing for Qwen4-sized projections

The AVX2 packer converts GGUF NVFP4 codes to the existing cb11 Vulkan layout. On synthetic 4096-row buffers, the median of six timed samples (ten passes per sample, input bytes only) rose from 0.63 to 43.87 GB/s at K=512 and from 0.65 to 10.91 GB/s at K=2048. Repeated reads can hit CPU cache. The CPU reference checks every byte including scale and tail padding. All 40 cb11 GPU tests passed. These measurements cover packing only. The jesdga Basalt container still requires an importer, including expert scales and dense sections, before end-to-end testing.

## Qwen4 35B prompt lookup on GSQ-RCO IQ3_XXS

On the RX 7800 XT, greedy decoding with a 4096-token context and MTP disabled via RX_NO_MTP=1, bench/verified_edit.py --runs 3 improved from 93.54 to 233.61 tokens/s median, 406 to 74 decode steps, and 4.737 to 2.147 seconds including the prompt. All edits matched. For ten mixed prompts of 256 output tokens each, standalone lookup averaged 101.04 tokens/s versus 128.01 for MTP with one draft (harmonic means, default 16-bit KV, no expert usage profile). Keep MTP for general use. These are GGUF results. tools/inspect_basalt.py reads v2 section metadata and optionally verifies SHA-256 digests, without loading the model for inference.

## Qwen4 35B-A3B NVFP4 from a Basalt file, 28 December 2026

`tools/basalt_to_gguf.py` turns `Qwen4-35B-A3B-NVFP4.basalt` (jesdga/Qwen4-35B-A3B-Basalt, 34.4 GB) into a 32.72 GB GGUF in about four minutes and verifies the section checksums. The NVFP4 expert blocks have the layout of GGUF NVFP4 and are copied unchanged, as are embedding, n-gram table, router and the other BF16/F32 weights. int8 rows with one FP32 scale per row become Q8_0 with that scale rounded to FP16, the E4M3 hyper-connection matrices Q8_0 (output_hc_* F16). Every expert has one FP32 scale per matrix; the engine reads them from `blk.N.ffn_exps_scale.weight` and applies them in `moe_act_sc` (gate before SiLU, up times down in front of the down matrix). Models without that tensor use the same kernels as before. Not taken over at first: the MTP draft block (added later the same day, below), DFlash drafter, vision tower.

RX 7800 XT, build of this state, no drafts, 16-bit cache, expert counts from `results/qwen4/usage_calib.txt`, one run each:

| | NVFP4 from Basalt | GSQ-RCO IQ3_XXS |
|---|---:|---:|
| Perplexity, 2 046 tokens (llama.cpp with the GSQ file: 5.848) | 5.801 | 5.833 |
| Question set | 20 of 20 | 19 of 20 (E-085, older build) |
| Ten mixed prompts, 256 tokens written, t/s | 79.0 | 95.4 |
| 26 620-token prompt, reading / writing t/s | 1433 / 62.8 | 1383 / 74.3 |
| Experts in VRAM / system RAM | 4 416 of 10 240 / 10.3 GB | 7 041 of 10 496 / 4.2 GB |

KL against the saved llama.cpp logits is 0.093 for NVFP4 and 0.016 for GSQ; those logits come from the GSQ weights, so this measures the difference between two quantisations, not quality. In a 200-token profile 85 % of the expert uses were found in VRAM for NVFP4 and 96 % for GSQ; expert gate+up took 2.17 against 1.20 ms per token and routing 2.09 against 1.16 ms (`results/profiles/profile_basalt_gsq.log`).

## Expert use by kind of task, 28 December 2026

`bench/expert_profiles.py gen|count|report qwen4|flash`: coding, chat, research, tool calling and terminal, two halves each with different tasks, thinking off. A placement is chosen from the counts of half A (most uses per byte until VRAM is full) and tested on the uses of half B. This is an offline calculation with a placement that stays fixed; the engine's adaptation while it writes is not included, and no speed was measured. Numbers: share of expert uses found in VRAM, reading and writing together, mean of the five kinds.

| Model, share of experts in VRAM | Profile of the same kind | One profile from all five | Only the four other kinds |
|---|---:|---:|---:|
| Qwen4 35B GSQ, 73 % | 97.8 % | 94.8 % | 84.8 % |
| Flash Next GSQ Q2_0, 16 % | 60.6 % | 41.6 % | 24.4 % |

For writing only: Qwen4 97.8 / 95.8 / 88.7 %, Flash Next 61.7 / 45.4 / 31.5 %. On Flash Next the VRAM choices of chat and research agree to about 45 % (74 % between the two halves of one kind), chat and coding to 5-19 %. Full tables: `results/profiles/*_report.txt`.

Speed on Flash Next (`bench/expert_profiles.py speed flash`, server, no drafts, greedy, up to 200 tokens per answer, the tasks of half B, one run per cell, order of the profiles turned from kind to kind; own = counts of half A of the same kind, general = half A of all five mixed, current = `results/flash/usage_calib.txt`):

| Writing, t/s | own | general | current |
|---|---:|---:|---:|
| coding | 19.18 | 20.83 | 21.90 |
| chat | 24.57 | 26.18 | 21.22 |
| research | 23.56 | 24.95 | 20.77 |
| tool calling | 15.65 | 16.15 | 15.72 |
| terminal | 24.73 | 24.15 | 24.41 |
| harmonic mean | 20.87 | 21.78 | 20.37 |

A profile per kind of task was not faster than one mixed profile, although the offline calculation above gives 60.6 against 41.6 % hits. The likely reason, not measured separately: the engine exchanges experts while it writes and the start profile loses its weight within a few hundred tokens. The noise between repeated runs was not measured; part of the experts is read from the SSD, so the file cache of Windows plays in. No switching of profiles was built into the engine.

## The MTP draft block of the Basalt file, 28 December 2026

`tools/basalt_to_gguf.py` now writes the sections `mtp/*` as layer 40 (33.01 GB in total). The int8 matrices are already Q8_0 blocks and are copied; `fc_embedding` and `fc_hidden` side by side are `eh_proj`; `index_qk_proj` holds the 512 query rows and then the 128 key rows. The Q2_0 experts keep codes and scales apart, gate and up alternating row by row; they are put back into GGUF blocks. Checked against layer 40 of the GSQ file, which holds the same block in Q4_K: dense matrices correlate 0.995-0.997, all 256 experts 0.87-0.91 (ternary against 4 bit), norms and router 1.000. The engine needed one kernel, `embed_q8`, because the draft path expands the token embedding on the GPU and this file has it in Q8_0.

RX 7800 XT, build of this state, expert counts from `results/qwen4/usage_calib.txt`, temperature 0, one run each, harmonic mean of the ten mixed prompts:

| Qwen4 35B | no draft block | block loaded, no drafts | 1 draft | 2 drafts |
|---|---:|---:|---:|---:|
| NVFP4 from Basalt, t/s | 79.0 | 77.2 | 101.9 | 106.7 |
| NVFP4, after a 26 620-token prompt | 62.8 | 60.9 | 76.6 | 72.5 |
| GSQ IQ3_XXS, t/s | - | 95.4 | 140.3 | - |
| GSQ, after a 26 620-token prompt | - | 74.3 | 93.7 | - |

All ten answers with 1 and with 2 drafts are identical to those without; question set with 2 drafts 20 of 20. In a single 200-token prompt 81 % of the drafts were accepted (GSQ: 82 %). Raw lines: `results/profiles/speed_mtp.log`.

## Qwen4 towards 300 t/s with a 64k context, 28 December 2026

Question: how far does writing speed go with `-c 65536`? Free text stays near the MTP level: about one extra token per step is all the head gives, and a plain step costs 9.3 ms. Text that repeats the prompt is different. A verification pass of 8 tokens costs 1.94 times a pass of one (18.1 against 9.3 ms, `RX_CK=1`), so lookup can reach several hundred. Until now lookup was switched off on Qwen4 whenever the draft block was loaded.

Changes: (1) lookup and MTP together. The draft block is brought up to date before the first pass of a run of lookups; feeding it in every pass cost about 2.6 ms a step, so within a run it is not fed and its window starts anew at the next draft. (2) With drafts, a pass is only made for a match that also holds 3 and 4 tokens back (a 4-token pass brought 2 tokens in 18 ms, a draft step 2 in 14 ms). (3) After one differing token the same source is read on, which covers renamed words. Without drafts the lookup rule is unchanged.

GSQ IQ3_XXS, RX 7800 XT, temperature 0, `bench/qwen4_64k.py`, one run each, tokens per second over all tokens of a group. "edit": return four source files of 700-800 tokens with one name changed; "long": the same for two of them behind 55 000 prompt tokens; "free": ten mixed questions.

| Writing, t/s | edit | long | free |
|---|---:|---:|---:|
| before: 1 draft, no lookup | 146.5 | 121.8 | 134.9 |
| lookup without draft block (`RX_NO_MTP=1`, `--drafts 0`) | 289.8 | 235.2 | - |
| 1 draft + lookup | 279.9 | 239.1 | 133.0 |
| 1 draft + lookup, `--kv-bits 4`, `RX_VRAM_TOTAL=12.2` | 304.1 | 258.3 | 139.0 |

The four files of the last row: 289, 298, 324, 306 t/s. The edited files are identical to those of the build before; in the first file the model itself misses something in every variant. `tests/test_lookup.py` passes with and without the draft block. Not done: passes of more than 8 tokens. An 8-token pass takes 22-24 ms on real text, of which expert gate+up 5.4, hyper-connections 5.1, expert down 2.7 and routing 2.2 ms. The Basalt file reached 162-197 t/s on two of the edit files with default settings. Logs: `results/q4speed/`.

### Free text: 300 t/s is out of reach for Qwen4 35B on this card

Same setup (`-c 65536`, `--kv-bits 4`, `RX_VRAM_TOTAL=12.2`, lookup on), the ten free questions, one run: 138.9 t/s with 1 draft, 154.9 with 3 (single questions 139-201). Edit tasks with 3 drafts: 285.8 t/s against 304.1 with 1. So 3 drafts suit chat, 1 draft suits file edits.

Tried and dropped: draft length chosen from the draft block's own probability (one submit per draft). On one prompt of 400 tokens 172.2 t/s at threshold 0.8 and 7 drafts against 170.0 with 3 fixed drafts; not worth the code. The card is not idling: during decoding it ran at 2580 MHz (median), memory 2425 MHz, 98 % load. A step with 1 draft takes 12 ms of card time for 1.8 tokens; 300 t/s would need 6 ms, and the expert matrices, about 2 ms of a single-token pass, are too small a part to close that by removing them.

For comparison, Qwen3.5 2B Q4_K_M at 64k on the same questions, no drafts: 296.2 t/s (16-bit cache), 289.1 (4-bit). It is a far smaller and weaker model.

## Image input in the engine (Qwen4 35B), 28 December 2026

The mmproj GGUF now runs inside Stoker (`src/vision.cpp`, `shaders/vit_*`, `--mmproj`, `--image`, image parts in `/v1/chat/completions`); llama.cpp is no longer needed for Qwen4 35B. Flash Next, the dense Qwen models and other projector types still go to llama.cpp. Design in `ARCHITECTURE.md`.

Checks, RX 7800 XT, `mmproj-F32.gguf`, GSQ IQ3_XXS, temperature 0:

- Encoder against numpy from the same GGUF (`tests/test_vision.py`), 160 and 464 image tokens: cosine 1.000000 per token, relative error 0.0000.
- Four questions about three drawn pictures against llama.cpp with `--mmproj`: the same prompt token counts (518, 444, 434, 1265), the same answers in content. These pictures are simple; this is no statement about quality on photographs.
- A picture before and behind about 16 000 tokens of text, a second picture in a later turn (16 639 tokens reused), `--lookup` on a transcription of a picture (same output, 133 -> 223 t/s for the repeated text): all answers right.
- Encoding: 0.08 s for 160 image tokens, 0.25 s for 464. The projector takes 0.89 GB of VRAM; with `-c 131072 --kv-bits 4` then 5116 of 10496 experts are in VRAM.
- Without pictures, against v0.1: Qwen4 140.3 -> 141.0 t/s (1 draft), 95.6 -> 96.4 (none), Qwen3.5 2B 277.7 -> 294.3, 4B 148.9 -> 154.5, outputs identical. `test_injection`, `test_sessions`, `test_lookup`, `test_decode_replay` pass.

The third file of the edit group of `bench/qwen4_64k.py` is now `tools/vision.py` (the script used before is not part of the repository), so the numbers of that group above are not reproducible to the digit.

Limits: at most 1280 image tokens per picture (`--image-max-tokens`), 8 pictures per request; conversations with pictures are not written to state files or saved sessions; no video.

## README numbers checked against version 0.2, 28 December 2026

Stoker's speeds measured again with the current build: prompts, request settings and warm-up of `bench/suite.py`, 4096 context, temperature 0, 256 tokens, the engine settings of the original rows, three rounds, per prompt the median and then the harmonic mean. llama.cpp was not run again. Data: `results/readme_check/`.

| Model | README before | now | settings |
|---|---:|---:|---|
| Qwen4 35B-A3B GSQ-RCO IQ3_XXS | 144.3 | 144.9 | 1 draft |
| Qwen4 35B-A3B UD-IQ4_XS | 105.6 | 126.0 | 1 draft |
| Inkling 2 Mini UD-IQ3_XXS | 62.6 | 68.0 | no draft, `RX_VRAM_TOTAL=11.2` |
| NemoChonk 95B UD-IQ2_XXS | 70.7 | 65.7 | no draft, `RX_VRAM_TOTAL=12.1` |

Not measured again: Qwen3.5 9B (file no longer on this PC) and Qwen3.8 27B (only an incomplete download is there). Why NemoChonk is slower than before was not looked into.

Flash Next UD-IQ1_S, 32 768 context, no drafts: question set 20 of 20, API tests passed, five of five hidden facts in a 9 979-token prompt. The question set on other models, one run each: Qwen3.5 2B 14 of 20, 4B 18 of 20, Ternary Bonsai 27B 17 of 20.

## Four agents on one Qwen4 server, 30 December 2026

`serve --batch 4` (experimental): up to four conversations share each decoding pass. RX 7800 XT, GSQ IQ3_XXS, `-c 34816 --kv-bits 4`, temperature 0. `bench/agent_turns.py`: conversations of 22 000 to 30 000 tokens built from the repository's sources, per turn about 250 new tokens and 256 output tokens, four timed rounds, one run each. Data: `results/agents_0.3/`.

| Serving | Total t/s | Mean wait | Longest wait |
|---|---:|---:|---:|
| four, one request at a time (1 draft, 1536 MiB GPU session pool) | 86.7 | 4.99 s | 9.72 s |
| four, `--batch 4`, sent together | 137.3 | 0.92 s | 1.50 s |
| four, `--batch 4`, sent 0.6 s apart | 128.9 | 0.39 s | 0.58 s |

One conversation alone reads its answer at 106 t/s on the normal server and at 73 t/s on the batch server, which has no drafts. `tests/test_batch_sessions.py` passes: a follow-up without a session name takes 0.14 to 0.21 s.

Tool calls: four recorded OpenCode requests gave the same results together and one at a time at temperature 0. With eight seeds each the read tool was called 19 of 32 times at temperature 1.0, 25 at 0.6 and 31 at 0.3. OpenCode sends a temperature for this model only as configured in `tools/opencode-stoker.json`. With that file, four agents at once, three rounds: 12 of 12 read their file.

## README speed table with 0.3, 30 December 2026

Script, prompts and settings of the 28 December check (Qwen4 with `--expert-usage results/qwen4/usage_calib.txt`), three rounds. Data: `results/readme_check_0.3/`. UD-IQ4_XS 125.3 t/s (0.2: 126.0), GSQ IQ3_XXS 144.1 (144.9), Inkling 2 Mini 68.3 (68.0). A first run without the usage file and with one server for all rounds gave 98.6 for UD-IQ4_XS: always pass the usage file when comparing. NemoChonk was not measured: too little free RAM.
