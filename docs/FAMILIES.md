# Feasibility notes of the added families

VRAM totals in 1e9 bytes, at most 12.1 for this engine. Ceilings are calculated from measured kernel speeds (480-580 GB/s for weights), not measured.

## 1. qwen35 (2B, 4B, 9B, 27B)
New parts: 4, 6 or 8 query heads per key head, head width independent of the embedding, one matrix for embedding and output (2B, 4B), 1280-wide blocks up to 5120, formats IQ3_XXS, IQ3_S, Q3_K, Q2_K, IQ1_M, token table in Q2_K, chat format of Qwen 3.8.

| | weights read per token | state per token of context (4 bit / 16 bit) | fits |
|---|---|---|---|
| 2B Q4_K_M | 1.3 GB | 3.3 / 12.3 KB | 262144 tokens at 16 bit |
| 4B Q4_K_M | 2.7 GB | 8.7 / 32.8 KB | 262144 tokens at 16 bit |
| 27B UD-IQ3_XXS | 10.3 GB | 17.4 / 65.5 KB | about 1.2 GB are left beside the weights: 32K at 4 bit without the draft block. Exact limit to be measured |

Ceiling of the 27B without drafts: 10.3 GB / 550 GB/s = 19 ms, so about 50 t/s.

## 2. inkling2_loop, 3. gemma4
See JOURNAL E-075 to E-082 and the code; written without a separate note.

## 5. Qwen3.8 Flash Next UD-IQ1_S (qwen4exp with other dimensions), read from the headers on 2026-12-25
48 layers, embedding 2560, 24 query and 2 key/value heads, delta net with 48 value heads, 512 experts per layer, 10 used, expert width 640, hyper-connections of rank 320, n-gram table 160 wide (28.8 GB). No draft block in the file.

| Part | Size | Place |
|---|---|---|
| Read for every token besides experts | 3.8 GB | VRAM |
| Experts, 24 576 pieces of about 1.36 MB (1.45 MB with rows padded to 768) | 33.4 GB, 35.7 GB padded | VRAM about 7 GB, pinned RAM about 14 GB, the rest (about 14 GB, 40 % of the pieces) on the SSD |
| N-gram table | 28.8 GB | SSD, mapped; 16 rows of about 90 bytes per token |

New parts: gate and up matrices of one layer in different formats; rows of 640 and 320 values (padding, or half blocks); hyper-connections with separate down and inject matrices; 10 of 512 experts (router and sort as in NemoChonk, softmax as in Qwen 4); 12 query heads per key head; delta net with 48 value heads; **experts on the SSD**.

**State 25 Dec 22:32 (E-087, E-088):** written, never run on the card. Differences found later: the delta net has gate, alpha and beta as matrices of their own, only layer 18 mixes formats of gate and up. Memory plan from `rxcheck` with a limit of 11.6 GB of VRAM and 32 768 tokens of context (4-bit cache): 3 635 experts in VRAM (5.3 GB) plus 1.45 GB for copies of popular ones; 14.3 GB of experts in RAM if 19.5 GB are free, 10.5 GB with a smaller margin; 11 000 to 13 700 of 24 576 on the SSD. Context of 262 144: 2 420 in VRAM. Read times measured, 0.5 ms for one expert and 2.55 ms for ten of a layer; estimate 27-37 t/s (calculated, `results/flash/estimate.txt`). **Measured on 26 Dec: 15-18 t/s, see E-090.** It replaces the table below where they differ.
Ideas for later: down projections without the padding from 640 to 768 columns (6 % of an expert); skip experts in prefill that the pass does not use; read long prompts layer by layer; start reading experts of the next layer before its router has run.

### Third level for experts
Which experts a layer needs is known only when its router has run on the GPU. Plan: the pass is submitted in 48 pieces, each waiting for a timeline semaphore that the CPU signals. The router writes the ids into host memory; a CPU thread looks them up, reads missing experts from the file (unbuffered, several at once) into a ring of pinned slots, writes their addresses into the table and signals. Exchange between the levels as in `experts.cpp`: often used pieces move up, a copy on the SSD always exists, so nothing is ever written back.

Per token: 480 expert uses. The coordinator measured 4.0 to 5.3 GB/s for 6 MB blocks and 2.7 to 4.9 for 2 MB. A piece of 1.36 MB takes about 0.3 ms.

| Uses that must come from the SSD | Data per token | Time at 4 GB/s | Speed limit from the SSD alone |
|---|---|---|---|
| 2 % | 13 MB | 3 ms | 300 t/s |
| 5 % | 33 MB | 8 ms | 120 t/s |
| 10 % | 65 MB | 16 ms | 60 t/s |
| 20 % | 131 MB | 33 ms | 30 t/s |

Added to that: weights at about 500 GB/s 8 ms, experts from RAM at 25 GB/s about 5 ms for 20 % of the uses, 48 round trips to the CPU at an assumed 50-100 us each 2.5-5 ms. Calculated range 15-40 t/s, depending on how evenly the text uses the experts; not measured. Reading: a pass of 512 tokens needs nearly every expert, so about 14 GB come from the SSD per pass (3.5 s): about 150 t/s at 512, 290 at 1024 tokens per pass, unless many chunks go through one layer before the next (the coordinator's idea of 15:36), which is worth it here.

RAM is the risk: 14 GB pinned plus the page cache of the table, 2.5 GB must stay free. Work: 8 to 12 hours. llama.cpp for a reference answer needs the whole 37.6 GB as mapped file; slow, but possible for a few tokens.
