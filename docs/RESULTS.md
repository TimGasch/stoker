# Results

## Short version (harmonic mean of 10 mixed prompts, 7 to 1732 prompt tokens, 256 generated tokens, greedy, one user)
| Model | llama.cpp stock | llama.cpp, best setting found | this engine, plain | this engine, best | factor best to best |
|---|---|---|---|---|---|
| Qwen3.5 9B Q4_K_M | 87.3 | 129.7 (MTP 3) | 87.1 | 211.4 (MTP 5) | 1.63 |
| Qwen4 35B-A3B UD-IQ4_XS | 36.7 | 42.1 (MTP 1, 8 threads) | 79.7 | 105.6 (MTP 1) | 2.5 |
| Qwen4 35B-A3B GSQ-RCO IQ3_XXS | 46.6 | 48.7 (MTP 1) | 96.4 | 144.3 (MTP 1) | 3.0 |
| NemoChonk 95B-A7B UD-IQ2_XXS (8 fresh prompts, 28 to 1114 tokens) | 20.7 | 21.0 (ubatch 2048) | 70.7 | 70.7 | 3.4 |
| Qwen3.8 27B UD-IQ3_XXS (8 fresh prompts) | 34.7 | 54.3 (MTP 2) | 37.7 | 81.0 (MTP 2) | 1.49 |
| Inkling 2 Mini 26B UD-IQ3_XXS (8 fresh prompts) | 64.4 | 64.4 (stock) | 62.6 | 62.6 | **0.97** |

For the 9B the user's own llama.cpp fork reaches 162.5; against that the factor is 1.30. **Without speculation the 9B is not faster than llama.cpp.**

Speeds are tokens per second for **one user**. Higher is better. These historical runs span multiple builds. The alpha includes selected tables and calibration data. Most raw logs are omitted.

### With temperature 0.7 (top-k 20, top-p 0.95), same 10 prompts, 2 rounds
| Model | llama.cpp with MTP | user's fork, MTP 3 | this engine, plain | this engine with MTP |
|---|---|---|---|---|
| Qwen3.5 9B | 124.7 (MTP 3) | 148.2 | 87.7 | 192.4 (MTP 3) |
| Qwen4 35B-A3B | 42.4 (MTP 1) | - | - | 117.2 (MTP 1) |

The Qwen4 value comes from the current build; the greedy table above (105.6) from the build of 02:00, before the background exchange of experts. The greedy series was not repeated.

### Long prompts
Best value of all llama.cpp settings tested, chosen separately for reading and writing, against this engine. Writing on ordinary text.
| Model, prompt tokens | Reading t/s: llama.cpp | this engine | Writing t/s: llama.cpp | this engine |
|---|---|---|---|---|
| 9B, 3 723 | 2003 (HIP) | 2476 | 121.6 (MTP 3); user's fork 146.4 | 179.3 (MTP 3) |
| 9B, 14 729 | 1818 (HIP) | 2298 | 115.6 (MTP 3); fork 116.0 | 155.7 |
| 9B, 29 885 | 1488 (HIP) | 1995 | 75.4 (without MTP); fork 99.1 | 143.3; **without MTP 72.5, llama.cpp is ahead** |
| Qwen4, 29 885 | 966 (ubatch 2048, without MTP) | 1631 | 37.9 (MTP 1, stock ubatch) | 89.2 (MTP 1) |
| Qwen4, 124 186, 4-bit cache | 840 (without MTP), 681 with | 1365 | 32.9 (MTP 1) | 76.1 (MTP 1) |
| Qwen4, 229 960, 4-bit cache | 492 (without MTP) | 1305 | 25.6 (without MTP) | 67.5 (MTP 1) |

The rows with 124 186 and 229 960 tokens are one run each, 320 generated tokens: the list of five hidden facts (all found by both engines) and then a description of the files. llama.cpp with MTP needed more free VRAM than its automatic fit reserves (`--fit-target 4700` and more instead of 3900). At 229 960 tokens it did not fit with MTP at all: the guard stopped four attempts, first for VRAM, then for RAM.

## How it was measured
- PC: Radeon RX 7800 XT 16 GB (driver 26.12.1, Vulkan 1.4.367), Ryzen 5 7500F, 32 GB DDR5-6000, Windows 11. The card also draws the desktop (about 3 GB VRAM in use before a test).
- Both sides run as HTTP servers and answer the same client (`bench/suite.py`): same model file, same text, same sampling, streaming, no prompt cache. Speed = generated tokens after the first one divided by the client's clock.
- Every setup is started fresh per round; rounds rotate the order; the graphics memory cools below 66 C before each run.
- llama.cpp Vulkan: commit b3c4781 of 2026-12-24, built here with MSVC. llama.cpp HIP: the build inside Ollama 0.40.19 (commit 52f6e0247, ROCm 7.1). "Own fork v3": the user's patched llama.cpp b11284.
- "Stock" = default settings. "Tuned" = best of 8 combinations of flash attention and ubatch in `llama-bench` (`results/tune/llama_bench_9b.md`): `-fa off -ub 2048 -b 2048`.
- MTP n = speculative decoding with the model's own draft block, n drafted tokens per step.
- The trainings of the other project were frozen. A model download and a compiler with 2-3 threads ran beside parts of the 9B series; rounds still agree within 1-3 %.

## Qwen3.5 9B, dense model that fits into VRAM
Settings in the context-length table (context 40 960, 128 generated tokens, 3 rounds unless the row "runs" says otherwise)
- llama.cpp stock: flash attention automatic (on), ubatch 512. **Use this row for long prompts.**
- "tuned for short prompts" is `-fa off -ub 2048`. It reads short prompts fastest, but needs about 200 s for 30 000 tokens, in every run. ubatch 512 or 1024, or flash attention on, avoid it (20-27 s, one run each). The likely reason is the size of one score matrix (3.9 GB); not proven. These cells say nothing about llama.cpp in general.
- HIP: the build inside Ollama, stock settings. Own fork v3: the user's patched llama.cpp.
- This engine: 512 tokens per prefill pass, 16-bit cache, build of 04:53. A later change (E-055) reads 25 588 tokens about 10 % faster and is not included.

<!-- auto 9b -->
### Qwen3.5 9B Q4_K_M, context length, temperature 0, context 40960

Decode in tokens per second, median of the runs; 128 generated tokens.

| prompt | tokens | llama.cpp Vulkan, stock | llama.cpp Vulkan, tuned for short prompts (-fa off -ub 2048) | llama.cpp HIP, stock | llama.cpp Vulkan, MTP 3, tuned for short prompts | own fork v3, MTP 3 | llama.cpp Vulkan, -fa off -ub 1024 | llama.cpp Vulkan, -fa on -ub 2048 | llama.cpp Vulkan, -fa off -ub 512 | llama.cpp Vulkan, MTP 3, stock attention and ubatch | Stoker, plain | Stoker, MTP 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx512 | 514 | 87.6 (87-88) | 86.7 (87-87) | 79.4 (79-79) | 127.9 (127-128) | 130.7 (118-132) | 86.6 (87-87) | 87.8 (88-88) | 86.9 (87-87) | 138.1 (138-139) | 87.5 (87-88) | 200.1 (200-201) |
| ctx2048 | 1953 | 86.2 (86-86) | 84.5 (84-85) | 78.8 (79-79) | 129.9 (130-131) | 144.6 (143-145) | 84.5 (84-84) | 86.3 (86-86) | 84.7 (85-85) | 135.9 (135-141) | 87.2 (87-87) | 192.7 (192-193) |
| ctx4096 | 3723 | 85.2 (85-86) | 82.6 (82-83) | 78.1 (78-78) | 121.6 (121-122) | 146.4 (146-147) | 82.5 (82-82) | 85.3 (85-85) | 82.4 (82-82) | 119.6 (119-120) | 85.9 (86-86) | 179.3 (179-180) |
| ctx8192 | 7055 | 83.6 (84-84) | 78.8 (79-79) | 76.8 (77-77) | 110.7 (111-111) | 112.4 (112-114) | 78.6 (79-79) | 83.5 (83-83) | 78.5 (78-78) | 132.4 (131-132) | 82.9 (83-83) | 172.8 (173-173) |
| ctx16384 | 14729 | 80.7 (80-81) | 71.3 (71-72) | 74.0 (74-74) | 85.3 (85-85) | 116.0 (115-116) | 71.3 (71-71) | 80.3 (80-80) | 71.2 (71-71) | 115.6 (112-116) | 79.1 (79-79) | 155.7 (155-156) |
| ctx32768 | 29885 | 75.4 (75-75) | 60.9 (61-61) | 69.4 (69-70) | 61.7 (61-62) | 99.1 (99-99) | 61.3 (61-61) | 75.3 (75-75) | 61.1 (61-61) | 70.1 (70-71) | 72.5 (72-72) | 143.3 (143-143) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp Vulkan, stock | llama.cpp Vulkan, tuned for short prompts (-fa off -ub 2048) | llama.cpp HIP, stock | llama.cpp Vulkan, MTP 3, tuned for short prompts | own fork v3, MTP 3 | llama.cpp Vulkan, -fa off -ub 1024 | llama.cpp Vulkan, -fa on -ub 2048 | llama.cpp Vulkan, -fa off -ub 512 | llama.cpp Vulkan, MTP 3, stock attention and ubatch | Stoker, plain | Stoker, MTP 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx512 | 514 | 387 (1329) | 363 (1416) | 323 (1592) | 426 (1206) | 461 (1115) | 395 (1300) | 360 (1427) | 396 (1299) | 432 (1191) | 245 (2100) | 249 (2061) |
| ctx2048 | 1953 | 1145 (1706) | 1123 (1739) | 987 (1978) | 1221 (1599) | 1389 (1406) | 1191 (1640) | 1044 (1871) | 1131 (1727) | 1212 (1612) | 789 (2476) | 812 (2406) |
| ctx4096 | 3723 | 2260 (1647) | 2066 (1802) | 1859 (2003) | 2256 (1651) | 2530 (1472) | 1963 (1897) | 2062 (1806) | 2125 (1752) | 2448 (1521) | 1504 (2476) | 1539 (2420) |
| ctx8192 | 7055 | 4519 (1561) | 3973 (1776) | 3540 (1993) | 4412 (1599) | 4736 (1490) | 3913 (1803) | 4084 (1727) | 3916 (1802) | 4905 (1438) | 2889 (2442) | 2970 (2375) |
| ctx16384 | 14729 | 11446 (1287) | 9090 (1620) | 8104 (1818) | 10220 (1441) | 10224 (1441) | 8832 (1668) | 9898 (1488) | 8385 (1757) | 12572 (1172) | 6411 (2298) | 6657 (2212) |
| ctx32768 | 29885 | 32235 (927) | 198106 (151) | 20081 (1488) | 222174 (135) | 22539 (1326) | 22991 (1300) | 27411 (1090) | 20105 (1486) | 35720 (837) | 14982 (1995) | 15649 (1910) |
| **GPU memory GB** | | 6.94 | 9.48 | 7.19 | 11.48 | 7.48 | 9.06 | 7.32 | 8.31 | 8.30 | 7.11 | 7.59 |
| drop of free RAM GB | | 0.6 | 4.6 | 0.6 | 5.1 | 0.8 | 0.9 | 0.9 | 0.6 | 0.8 | 0.0 | 0.4 |
| private bytes GB (Windows counts VRAM allocations too) | | 7.89 | 16.40 | 6.21 | 18.73 | 9.16 | 12.97 | 8.46 | 9.53 | 9.60 | 7.25 | 7.72 |
| runs | | 3 | 3 | 3 | 3 | 3 | 1 | 1 | 1 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp Vulkan, stock before the first difference, of its total: llama.cpp Vulkan, tuned for short prompts (-fa off -ub 2048): 118/419, 508/508, 569/569, 79/502, 252/516, 125/602; llama.cpp HIP, stock: 419/419, 508/508, 24/569, 502/502, 516/516, 125/602; llama.cpp Vulkan, MTP 3, tuned for short prompts: 419/419, 508/508, 29/569, 79/502, 252/516, 165/602; own fork v3, MTP 3: 114/419, 508/508, 24/569, 502/502, 516/516, 417/602; llama.cpp Vulkan, -fa off -ub 1024: 118/419, 508/508, 33/569, 79/502, 252/516, 602/602; llama.cpp Vulkan, -fa on -ub 2048: 419/419, 508/508, 569/569, 502/502, 252/516, 602/602; llama.cpp Vulkan, -fa off -ub 512: 118/419, 508/508, 569/569, 79/502, 252/516, 602/602; llama.cpp Vulkan, MTP 3, stock attention and ubatch: 118/419, 508/508, 569/569, 502/502, 252/516, 11/602; Stoker, plain: 419/419, 45/508, 146/569, 502/502, 516/516, 165/602; Stoker, MTP 3: 419/419, 45/508, 146/569, 502/502, 516/516, 165/602

### Qwen3.5 9B Q4_K_M, mixed prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp Vulkan, stock | llama.cpp Vulkan, tuned for short prompts (-fa off -ub 2048) | llama.cpp HIP, stock | llama.cpp Vulkan, MTP 2, tuned | llama.cpp Vulkan, MTP 3, tuned for short prompts | llama.cpp HIP, MTP 3 | own fork v3, MTP 3 | Stoker, plain | Stoker, MTP 3 | Stoker, MTP 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code_new | 34 | 89.1 (89-89) | 87.0 (87-87) | 80.2 (80-80) | 122.6 (122-123) | 129.0 (129-129) | 105.0 (105-105) | 154.9 (155-157) | 87.8 (88-88) | 195.2 (195-196) | 190.9 (190-191) |
| code_edit | 947 | 87.2 (87-87) | 85.6 (76-86) | 79.6 (79-80) | 139.3 (139-139) | 153.8 (152-154) | 121.5 (118-123) | 168.9 (166-170) | 85.8 (81-86) | 227.8 (228-228) | 262.1 (262-263) |
| code_raw | 1170 | 86.8 (86-87) | 85.0 (85-85) | 79.3 (79-79) | 102.9 (102-104) | 106.6 (99-108) | 121.2 (121-124) | 165.3 (164-166) | 85.5 (84-86) | 226.2 (226-227) | 242.6 (242-243) |
| explain | 23 | 87.2 (87-87) | 86.4 (86-86) | 80.3 (80-80) | 134.6 (134-135) | 139.4 (131-140) | 113.1 (113-114) | 170.8 (145-172) | 88.3 (88-88) | 195.5 (195-196) | 201.7 (201-203) |
| maths | 43 | 87.4 (87-87) | 86.5 (86-87) | 80.4 (80-80) | 141.2 (140-143) | 154.4 (148-156) | 129.2 (129-130) | 191.5 (187-192) | 88.3 (88-88) | 249.0 (247-249) | 280.3 (280-282) |
| german | 29 | 87.2 (87-88) | 86.4 (86-87) | 80.3 (80-81) | 129.4 (129-130) | 134.1 (131-136) | 111.2 (111-111) | 157.0 (154-159) | 88.0 (88-89) | 207.4 (206-207) | 207.4 (207-209) |
| story | 24 | 87.2 (87-87) | 86.3 (86-87) | 80.2 (80-80) | 118.9 (118-120) | 113.9 (112-115) | 102.1 (101-102) | 143.0 (140-144) | 88.1 (88-88) | 189.6 (189-190) | 179.1 (179-180) |
| prose_raw | 7 | 87.3 (87-87) | 86.5 (86-87) | 80.4 (80-81) | 132.3 (129-133) | 111.3 (110-112) | 119.8 (119-123) | 160.8 (158-161) | 88.0 (88-88) | 174.7 (173-175) | 158.5 (158-159) |
| summarise | 1732 | 86.6 (87-87) | 84.4 (84-85) | 79.0 (77-79) | 131.4 (131-133) | 131.1 (130-133) | 112.3 (111-114) | 159.0 (159-160) | 84.0 (84-84) | 201.4 (200-202) | 210.8 (211-211) |
| shell | 30 | 87.5 (87-88) | 86.7 (87-87) | 80.4 (80-80) | 136.8 (134-140) | 142.9 (142-144) | 120.7 (118-121) | 162.3 (161-163) | 87.9 (88-88) | 226.0 (226-226) | 241.3 (241-241) |
| **harmonic mean** | | **87.3** | **86.1** | **80.0** | **127.9** | **129.7** | **115.1** | **162.5** | **87.1** | **207.2** | **211.4** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp Vulkan, stock | llama.cpp Vulkan, tuned for short prompts (-fa off -ub 2048) | llama.cpp HIP, stock | llama.cpp Vulkan, MTP 2, tuned | llama.cpp Vulkan, MTP 3, tuned for short prompts | llama.cpp HIP, MTP 3 | own fork v3, MTP 3 | Stoker, plain | Stoker, MTP 3 | Stoker, MTP 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code_new | 34 | 140 (243) | 182 (187) | 102 (334) | 168 (203) | 156 (218) | 149 (228) | 160 (213) | 79 (429) | 66 (518) | 78 (438) |
| code_edit | 947 | 572 (1656) | 617 (1534) | 533 (1776) | 659 (1437) | 635 (1491) | 590 (1606) | 713 (1327) | 426 (2224) | 417 (2270) | 407 (2329) |
| code_raw | 1170 | 798 (1465) | 762 (1535) | 664 (1762) | 821 (1425) | 765 (1530) | 737 (1587) | 956 (1224) | 525 (2228) | 509 (2299) | 514 (2276) |
| explain | 23 | 144 (160) | 174 (132) | 119 (194) | 162 (142) | 160 (143) | 146 (157) | 168 (137) | 48 (476) | 61 (379) | 66 (349) |
| maths | 43 | 148 (291) | 196 (220) | 87 (494) | 150 (287) | 182 (236) | 150 (287) | 190 (226) | 72 (598) | 78 (549) | 47 (923) |
| german | 29 | 109 (267) | 144 (201) | 96 (303) | 138 (210) | 139 (209) | 126 (231) | 160 (181) | 38 (762) | 63 (458) | 39 (739) |
| story | 24 | 138 (174) | 142 (169) | 110 (218) | 120 (200) | 143 (168) | 109 (221) | 168 (143) | 37 (656) | 64 (375) | 58 (411) |
| prose_raw | 7 | 868 (8) | 866 (8) | 91 (77) | 93 (75) | 84 (84) | 119 (59) | 117 (60) | 38 (185) | 45 (156) | 44 (159) |
| summarise | 1732 | 1083 (1599) | 976 (1775) | 934 (1855) | 1067 (1623) | 1040 (1665) | 1011 (1713) | 1335 (1297) | 757 (2288) | 771 (2247) | 790 (2192) |
| shell | 30 | 149 (201) | 175 (172) | 125 (241) | 159 (188) | 177 (169) | 110 (274) | 207 (145) | 57 (525) | 58 (521) | 66 (457) |
| **GPU memory GB** | | 5.58 | 6.27 | 5.94 | 7.38 | 7.38 | 7.47 | 6.08 | 5.79 | 6.12 | 6.12 |
| drop of free RAM GB | | - | - | - | - | - | - | - | - | - | - |
| private bytes GB (Windows counts VRAM allocations too) | | 7.94 | 8.60 | 7.42 | 10.03 | 10.01 | 8.09 | 9.04 | 5.91 | 6.28 | 6.27 |
| runs | | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp Vulkan, stock before the first difference, of its total: llama.cpp Vulkan, tuned for short prompts (-fa off -ub 2048): 974/1068, 138/895, 190/837, 251/969, 475/797, 960/960, 377/988, 165/1267, 543/963, 137/864; llama.cpp HIP, stock: 321/1068, 895/895, 837/837, 251/969, 475/797, 960/960, 201/988, 42/1267, 305/963, 864/864; llama.cpp Vulkan, MTP 2, tuned: 613/1068, 138/895, 195/837, 969/969, 475/797, 960/960, 377/988, 165/1267, 305/963, 137/864; llama.cpp Vulkan, MTP 3, tuned for short prompts: 321/1068, 138/895, 195/837, 969/969, 475/797, 960/960, 377/988, 1228/1267, 305/963, 137/864; llama.cpp HIP, MTP 3: 613/1068, 138/895, 195/837, 251/969, 475/797, 960/960, 744/988, 42/1267, 543/963, 864/864; own fork v3, MTP 3: 1068/1068, 138/895, 195/837, 251/969, 797/797, 960/960, 694/988, 165/1267, 305/963, 864/864; Stoker, plain: 613/1068, 138/895, 194/837, 452/969, 797/797, 960/960, 436/988, 42/1267, 305/963, 137/864; Stoker, MTP 3: 613/1068, 138/895, 194/837, 452/969, 797/797, 960/960, 436/988, 42/1267, 305/963, 137/864; Stoker, MTP 5: 613/1068, 138/895, 194/837, 452/969, 797/797, 960/960, 436/988, 42/1267, 305/963, 137/864

### Qwen3.5 9B Q4_K_M, mixed prompts, temperature 0.7, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp Vulkan, MTP 3, tuned for short prompts | own fork v3, MTP 3 | Stoker, plain | Stoker, MTP 3 |
|---|---|---|---|---|---|
| code_new | 34 | 96.6 (96-97) | 141.3 (141-141) | 88.1 (88-88) | 187.3 (187-187) |
| code_edit | 947 | 137.9 (138-138) | 168.1 (168-168) | 86.8 (87-87) | 220.9 (221-221) |
| code_raw | 1170 | 140.1 (140-140) | 133.4 (133-134) | 87.0 (87-87) | 193.2 (193-193) |
| explain | 23 | 141.5 (141-142) | 169.3 (169-170) | 88.2 (88-88) | 197.8 (198-198) |
| maths | 43 | 152.9 (152-154) | 179.6 (179-180) | 88.0 (88-88) | 226.5 (226-227) |
| german | 29 | 125.3 (125-126) | 152.3 (152-152) | 88.0 (88-88) | 175.1 (175-175) |
| story | 24 | 127.6 (127-128) | 143.8 (143-144) | 87.9 (88-88) | 182.1 (182-182) |
| prose_raw | 7 | 92.8 (93-93) | 118.4 (118-119) | 88.1 (88-88) | 182.4 (182-183) |
| summarise | 1732 | 130.5 (130-131) | 144.3 (144-144) | 86.7 (87-87) | 194.1 (194-194) |
| shell | 30 | 131.5 (131-132) | 151.8 (152-152) | 88.0 (88-88) | 177.4 (177-178) |
| **harmonic mean** | | **124.7** | **148.2** | **87.7** | **192.4** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp Vulkan, MTP 3, tuned for short prompts | own fork v3, MTP 3 | Stoker, plain | Stoker, MTP 3 |
|---|---|---|---|---|---|
| code_new | 34 | 159 (214) | 175 (194) | 89 (382) | 68 (503) |
| code_edit | 947 | 703 (1347) | 748 (1266) | 406 (2333) | 414 (2286) |
| code_raw | 1170 | 784 (1493) | 951 (1230) | 500 (2338) | 508 (2301) |
| explain | 23 | 154 (149) | 197 (117) | 55 (415) | 62 (374) |
| maths | 43 | 174 (248) | 156 (276) | 67 (645) | 63 (685) |
| german | 29 | 159 (182) | 160 (181) | 63 (458) | 53 (549) |
| story | 24 | 123 (195) | 133 (180) | 57 (421) | 64 (378) |
| prose_raw | 7 | 93 (75) | 102 (69) | 50 (141) | 44 (159) |
| summarise | 1732 | 1023 (1693) | 1249 (1387) | 706 (2452) | 712 (2434) |
| shell | 30 | 140 (214) | 148 (203) | 68 (444) | 63 (478) |
| **GPU memory GB** | | 7.38 | 6.08 | 5.90 | 6.24 |
| drop of free RAM GB | | 3.1 | 2.2 | 0.0 | 0.2 |
| private bytes GB (Windows counts VRAM allocations too) | | 10.00 | 8.95 | 6.03 | 6.36 |
| runs | | 2 | 2 | 2 | 2 |
<!-- end -->

## Qwen4 35B-A3B, larger than VRAM
Setup
- Same file for both: UD-IQ4_XS, 32 GB, of which 11.5 GB are the n-gram table that both read from the NVMe drive.
- llama.cpp: about 20 settings searched first (`results/tune/llama_bench_qwen4.md`, `results/q4tune/`): experts of 10-24 layers on the CPU, automatic fit, its expert cache with 0, 50 and 95 % CPU share, 4-10 threads, ubatch 512 and 2048, MTP 1 and 2. The automatic fit won; the six best variants are in the table.
- Its expert cache works only with settings made by hand here, because one buffer exceeds the driver's 2 GB limit. The HIP build in Ollama does not know Qwen4.
- Video memory: llama.cpp 12.2-12.4 GB, this engine 12.0. More was not allowed by the safety limit beside the desktop.
- Before each series both sides answered the same four unrecorded requests on other topics.
- **Expert placement.** This engine starts with use counts from a calibration text and then adapts to the running text. No sequence of 12 tokens of the calibration text occurs in the test prompts. The last column starts from counts learned from source code only: 3 % slower, also on German and prose.
- llama.cpp stock varies more than the rest (first round 40, later rounds 37 t/s); the cause is not known.
- This engine's build is the one of 02:00; later improvements (E-040, E-042) are not included.

First tokens agree for 9 of 10 prompts, the tenth is a tie (E-039). Greedy texts then separate, as they also do between the llama.cpp variants.

Settings in the context-length table (context 40 960, 128 generated tokens)
- llama.cpp: automatic fit, 16-bit cache; ubatch as named (stock 512), 6 threads.
- This engine: 1024 tokens per prefill pass (automatic from 32 768 tokens of context), 16-bit cache, build of 04:53, which includes the background exchange of experts (E-042).

<!-- auto q4 -->
### Qwen4 35B-A3B UD-IQ4_XS, context length, temperature 0, context 40960

Decode in tokens per second, median of the runs; 128 generated tokens.

| prompt | tokens | llama.cpp, stock (automatic fit) | llama.cpp, MTP 1 | llama.cpp, ubatch 2048 | llama.cpp, MTP 1, ubatch 2048 | Stoker, plain | Stoker, MTP 1 |
|---|---|---|---|---|---|---|---|
| ctx512 | 514 | 34.7 (34-35) | 35.9 (36-36) | 32.3 (32-32) | 33.7 (33-34) | 88.8 (89-89) | 124.3 (123-124) |
| ctx2048 | 1953 | 34.7 (34-35) | 35.4 (35-36) | 31.8 (31-32) | 37.0 (37-37) | 77.0 (70-78) | 102.2 (102-103) |
| ctx4096 | 3723 | 34.0 (34-34) | 36.8 (37-37) | 31.6 (32-32) | 34.5 (34-35) | 70.1 (70-70) | 86.2 (86-86) |
| ctx8192 | 7055 | 34.5 (34-35) | 38.0 (38-38) | 31.5 (31-32) | 33.1 (33-33) | 76.4 (76-76) | 95.2 (94-96) |
| ctx16384 | 14729 | 34.0 (34-34) | 35.0 (35-35) | 31.5 (31-32) | 33.3 (33-34) | 65.5 (65-66) | 83.3 (83-84) |
| ctx32768 | 29885 | 33.9 (34-34) | 37.9 (38-38) | 30.9 (30-31) | 32.4 (32-33) | 69.0 (69-69) | 89.2 (89-89) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, stock (automatic fit) | llama.cpp, MTP 1 | llama.cpp, ubatch 2048 | llama.cpp, MTP 1, ubatch 2048 | Stoker, plain | Stoker, MTP 1 |
|---|---|---|---|---|---|---|---|
| ctx512 | 514 | 2347 (219) | 3020 (170) | 1741 (295) | 2467 (208) | 625 (822) | 620 (829) |
| ctx2048 | 1953 | 5672 (344) | 6415 (304) | 2311 (845) | 2858 (683) | 1354 (1442) | 1372 (1423) |
| ctx4096 | 3723 | 9922 (375) | 11424 (326) | 4244 (877) | 4883 (762) | 2482 (1500) | 2462 (1512) |
| ctx8192 | 7055 | 17721 (398) | 20344 (347) | 8131 (868) | 9270 (761) | 4485 (1573) | 4522 (1560) |
| ctx16384 | 14729 | 36731 (401) | 42100 (350) | 16584 (888) | 18473 (797) | 9584 (1537) | 9592 (1536) |
| ctx32768 | 29885 | 74755 (400) | 83815 (357) | 30943 (966) | 35318 (846) | 18318 (1631) | 18341 (1629) |
| **GPU memory GB** | | 12.30 | 12.41 | 12.38 | 12.60 | 12.03 | 12.03 |
| drop of free RAM GB | | 10.3 | 10.9 | 10.5 | 11.6 | 10.9 | 11.1 |
| private bytes GB (Windows counts VRAM allocations too) | | 14.20 | 15.23 | 14.30 | 15.54 | 23.64 | 23.62 |
| runs | | 2 | 2 | 3 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, stock (automatic fit) before the first difference, of its total: llama.cpp, MTP 1: 157/529, 358/476, 26/937, 40/514, 675/675, 62/587; llama.cpp, ubatch 2048: 16/529, 184/476, 1/937, 1/514, 14/675, 1/587; llama.cpp, MTP 1, ubatch 2048: 157/529, 389/476, 1/937, 1/514, 59/675, 1/587; Stoker, plain: 1/529, 390/476, 1/937, 111/514, 14/675, 1/587; Stoker, MTP 1: 1/529, 390/476, 1/937, 111/514, 14/675, 1/587

### Qwen4 35B-A3B UD-IQ4_XS, mixed prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp, stock (automatic fit) | llama.cpp, ubatch 2048, 8 threads | llama.cpp, MTP 1, 8 threads | llama.cpp, MTP 1, ubatch 2048, 8 threads | llama.cpp, MTP 1 | llama.cpp, MTP 1, ubatch 2048 | Stoker, plain | Stoker, MTP 1 | Stoker, MTP 1, placement learned from code only |
|---|---|---|---|---|---|---|---|---|---|---|
| code_new | 34 | 34.3 (33-35) | 32.1 (32-32) | 41.9 (42-42) | 38.2 (38-38) | 40.9 (41-41) | 37.7 (37-38) | 79.6 (79-80) | 105.8 (105-106) | 101.0 (101-101) |
| code_edit | 947 | 37.5 (37-39) | 33.7 (34-34) | 43.3 (41-43) | 41.6 (41-42) | 42.9 (43-43) | 41.0 (41-41) | 71.0 (71-71) | 94.2 (94-94) | 92.6 (92-93) |
| code_raw | 1170 | 36.9 (30-42) | 33.9 (34-34) | 43.7 (38-44) | 43.7 (43-44) | 43.3 (43-43) | 43.2 (43-43) | 82.8 (83-83) | 120.7 (120-121) | 117.7 (118-118) |
| explain | 23 | 36.8 (32-43) | 33.7 (34-34) | 41.6 (41-42) | 41.3 (41-41) | 41.4 (41-42) | 40.8 (41-41) | 71.5 (71-72) | 88.6 (88-89) | 89.6 (89-90) |
| maths | 43 | 36.8 (37-43) | 33.9 (34-34) | 43.7 (44-44) | 42.1 (42-42) | 43.6 (43-44) | 41.6 (42-42) | 81.0 (81-81) | 110.6 (110-111) | 107.8 (108-108) |
| german | 29 | 37.0 (37-43) | 33.8 (34-34) | 42.2 (42-42) | 41.1 (41-41) | 41.7 (42-42) | 40.7 (41-41) | 84.2 (84-84) | 109.9 (110-110) | 104.0 (104-104) |
| story | 24 | 37.0 (37-41) | 33.9 (34-34) | 40.0 (40-40) | 39.7 (40-40) | 39.6 (39-40) | 39.4 (39-40) | 89.6 (90-90) | 122.3 (122-122) | 114.4 (114-115) |
| prose_raw | 7 | 36.8 (37-41) | 33.9 (34-34) | 40.4 (40-40) | 40.4 (40-41) | 40.0 (40-40) | 39.9 (39-40) | 87.6 (87-88) | 113.5 (113-114) | 106.9 (107-107) |
| summarise | 1732 | 36.6 (37-38) | 33.7 (34-34) | 42.0 (42-42) | 42.0 (42-42) | 41.8 (42-42) | 41.5 (41-42) | 69.9 (70-70) | 89.8 (90-90) | 91.7 (92-92) |
| shell | 30 | 37.0 (35-42) | 34.0 (34-34) | 42.0 (42-42) | 41.5 (41-42) | 41.7 (42-42) | 41.1 (41-41) | 85.9 (86-86) | 114.0 (114-114) | 111.7 (111-112) |
| **harmonic mean** | | **36.7** | **33.6** | **42.1** | **41.1** | **41.6** | **40.7** | **79.7** | **105.6** | **102.9** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, stock (automatic fit) | llama.cpp, ubatch 2048, 8 threads | llama.cpp, MTP 1, 8 threads | llama.cpp, MTP 1, ubatch 2048, 8 threads | llama.cpp, MTP 1 | llama.cpp, MTP 1, ubatch 2048 | Stoker, plain | Stoker, MTP 1 | Stoker, MTP 1, placement learned from code only |
|---|---|---|---|---|---|---|---|---|---|---|
| code_new | 34 | 750 (45) | 939 (36) | 775 (44) | 951 (36) | 813 (42) | 957 (36) | 354 (96) | 368 (92) | 352 (96) |
| code_edit | 947 | 3546 (267) | 2821 (336) | 3927 (241) | 3309 (286) | 3867 (245) | 3234 (293) | 1018 (930) | 1007 (940) | 976 (970) |
| code_raw | 1170 | 3967 (295) | 2020 (579) | 4229 (277) | 2434 (481) | 4183 (280) | 2410 (485) | 1308 (895) | 1322 (885) | 1282 (913) |
| explain | 23 | 375 (61) | 365 (63) | 375 (61) | 366 (63) | 360 (64) | 375 (61) | 316 (73) | 303 (76) | 290 (79) |
| maths | 43 | 853 (50) | 985 (44) | 1261 (34) | 1400 (31) | 1252 (34) | 1360 (32) | 434 (99) | 450 (96) | 431 (100) |
| german | 29 | 278 (104) | 346 (84) | 314 (92) | 388 (75) | 318 (91) | 395 (73) | 293 (99) | 300 (97) | 314 (92) |
| story | 24 | 337 (71) | 314 (76) | 354 (68) | 341 (70) | 349 (69) | 341 (70) | 229 (105) | 232 (103) | 235 (102) |
| prose_raw | 7 | 164 (43) | 176 (40) | 191 (37) | 179 (39) | 187 (37) | 182 (38) | 80 (88) | 80 (87) | 69 (101) |
| summarise | 1732 | 4808 (360) | 2077 (834) | 5291 (327) | 2257 (768) | 5238 (331) | 2257 (767) | 1842 (940) | 1845 (939) | 1860 (931) |
| shell | 30 | 345 (87) | 344 (87) | 399 (75) | 394 (76) | 369 (81) | 395 (76) | 246 (122) | 272 (110) | 239 (126) |
| **GPU memory GB** | | 12.19 | 12.30 | 12.33 | 12.36 | 12.33 | 12.36 | 11.96 | 11.96 | 12.46 |
| drop of free RAM GB | | 10.4 | 10.3 | 11.1 | 11.1 | 11.1 | 11.0 | 10.1 | 10.1 | 10.1 |
| private bytes GB (Windows counts VRAM allocations too) | | 15.58 | 15.46 | 16.77 | 16.47 | 16.66 | 16.45 | 22.54 | 22.51 | 22.97 |
| runs | | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, stock (automatic fit) before the first difference, of its total: llama.cpp, ubatch 2048, 8 threads: 71/977, 800/997, 85/834, 1000/1000, 793/793, 1026/1026, 281/988, 257/1115, 518/911, 422/819; llama.cpp, MTP 1, 8 threads: 213/977, 645/997, 93/834, 691/1000, 155/793, 168/1026, 262/988, 253/1115, 477/911, 422/819; llama.cpp, MTP 1, ubatch 2048, 8 threads: 213/977, 174/997, 23/834, 691/1000, 155/793, 168/1026, 314/988, 253/1115, 518/911, 427/819; llama.cpp, MTP 1: 213/977, 645/997, 93/834, 691/1000, 155/793, 168/1026, 262/988, 253/1115, 477/911, 422/819; llama.cpp, MTP 1, ubatch 2048: 213/977, 174/997, 23/834, 691/1000, 155/793, 168/1026, 314/988, 253/1115, 518/911, 427/819; Stoker, plain: 454/977, 645/997, 0/834, 657/1000, 155/793, 357/1026, 281/988, 257/1115, 223/911, 420/819; Stoker, MTP 1: 454/977, 800/997, 0/834, 657/1000, 155/793, 357/1026, 281/988, 257/1115, 223/911, 420/819; Stoker, MTP 1, placement learned from code only: 454/977, 800/997, 0/834, 657/1000, 155/793, 357/1026, 281/988, 257/1115, 223/911, 420/819

### Qwen4 35B-A3B UD-IQ4_XS, mixed prompts, temperature 0.7, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp, MTP 1, 8 threads | Stoker, MTP 1 |
|---|---|---|---|
| code_new | 34 | 42.2 (42-43) | 119.5 (119-120) |
| code_edit | 947 | 42.8 (43-43) | 110.3 (110-111) |
| code_raw | 1170 | 43.8 (44-44) | 131.4 (131-131) |
| explain | 23 | 42.5 (42-43) | 99.5 (99-100) |
| maths | 43 | 43.5 (43-44) | 121.6 (121-122) |
| german | 29 | 42.6 (43-43) | 123.0 (123-123) |
| story | 24 | 41.1 (41-41) | 134.1 (134-134) |
| prose_raw | 7 | 41.1 (41-41) | 123.8 (124-124) |
| summarise | 1732 | 42.3 (42-42) | 96.7 (97-97) |
| shell | 30 | 42.2 (42-42) | 125.0 (125-125) |
| **harmonic mean** | | **42.4** | **117.2** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, MTP 1, 8 threads | Stoker, MTP 1 |
|---|---|---|---|
| code_new | 34 | 685 (50) | 306 (111) |
| code_edit | 947 | 3840 (247) | 999 (948) |
| code_raw | 1170 | 4038 (290) | 1368 (855) |
| explain | 23 | 349 (66) | 279 (82) |
| maths | 43 | 1250 (34) | 401 (107) |
| german | 29 | 323 (90) | 264 (110) |
| story | 24 | 330 (73) | 199 (121) |
| prose_raw | 7 | 184 (38) | 70 (100) |
| summarise | 1732 | 5128 (338) | 1906 (909) |
| shell | 30 | 377 (80) | 250 (120) |
| **GPU memory GB** | | 12.39 | 11.96 |
| drop of free RAM GB | | 11.2 | 9.9 |
| private bytes GB (Windows counts VRAM allocations too) | | 16.66 | 22.48 |
| runs | | 2 | 2 |
<!-- end -->

## Quality: is the output as good?
Mixed text of documentation, code and four languages (`bench/ppl_text.txt`), the second half of each chunk scored. Lower perplexity is better; KL is the distance to the reference in the first row of each block. "Same top token" = the most likely next token agrees.

| Model, text | Setup | Perplexity | KL | Same top token |
|---|---|---|---|---|
| Qwen4, 2 chunks of 8192, 8190 tokens | llama.cpp Vulkan, ubatch 512 (reference) | 2.963 | - | - |
| | llama.cpp Vulkan, ubatch 256 | 2.960 | 0.0113 +- 0.0004 | 96.5 % |
| | this engine, 16-bit cache | 2.956 | 0.0132 +- 0.0005 | 96.1 % |
| | this engine, 4-bit cache | 2.958 | 0.0178 +- 0.0005 | 95.7 % |
| | llama.cpp, 4-bit cache (q4_0) | 2.972 | 0.0170 +- 0.0006 | 95.6 % |
| Qwen3.5 9B, 3 chunks of 2048, 3069 tokens | llama.cpp on the CPU (reference) | 7.079 | - | - |
| | llama.cpp Vulkan | 7.104 | 0.0130 +- 0.0053 | 96.9 % |
| | this engine | 7.100 | 0.0127 +- 0.0059 | 96.7 % |

Reading: perplexity is level everywhere. On Qwen4 the distance to the reference is slightly larger than llama.cpp's distance to itself with another batch size (0.0132 against 0.0113). A 4-bit cache costs both engines about the same. All setups use the same quantised weights; a comparison with weights of higher precision was not made, and the text is short.

## Very long contexts, this engine only, 4-bit key/value cache
Five facts hidden in real source code, one question for all of them. One run each. The answer repeats short facts and is easy to draft, so ordinary text will be slower.
| prompt tokens | facts found | reading t/s | writing t/s, MTP 1 |
|---|---|---|---|
| 27 228 | 5 of 5 | 1073 | 66.0 |
| 124 169 | 5 of 5 | 1076 | 51.4 (before the placement fix E-032) |
| 229 943 | 5 of 5 | 1041 | 59.6 |
| 452 357 | 5 of 5 | about 920 | 52.3 |
| 988 337 | 5 of 5 | 1098 (pure reading time, 8 stages, 1024 tokens per pass) | 41.9 **without** MTP |
| 988 354 | 5 of 5 | 820 (10 stages, 512 tokens per pass) | **56.2**, ordinary text, 299 tokens |

In the last run the model also named, unasked, the file in which each fact stands: three of five were right. So at this length facts are found reliably, but not always their surroundings.

For comparison, OXIL on an M1 Max with 64 GB reports 986 400 tokens at 98.8 t/s writing and 498 t/s reading (its own report, not checked here; other weights and settings). At this length this engine reads 1.6 to 2.2 times faster and writes at 0.57 times that speed.

## Other models, llama.cpp only
This engine does not support these two models. Same llama.cpp build, automatic fit with the 3900 MiB margin, 6 threads. Question set: 20 short questions with answers a program can check (`bench/quiz.py`), at most 600 tokens per answer; it only finds badly damaged models.

### Muse-Glimmer 1.5 30B (dense)
Reading and writing are steady up to 13 640 tokens. The DFlash drafter makes it slower on this card in every variant tried: in VRAM it pushes layers of the model into system RAM, on the CPU it is too slow, although 30-61 % of its drafts are accepted.
Question set: UD-IQ2_M 19 of 20, UD-Q4_K_XL 19 of 20. Both miss the same task (a prime test function): the model still reasoned when the test cut it off at 600 tokens, so this is the limit of the test, not a wrong answer.

<!-- auto muse -->
### Muse-Glimmer 1.5 30B UD-IQ2_M, context length, temperature 0, context 20480

Decode in tokens per second, median of the runs; 96 generated tokens.

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, DFlash drafter, 4 tokens |
|---|---|---|---|
| ctx512 | 458 | 33.3 (33-33) | 5.0 (5-5) |
| ctx2048 | 1779 | 32.7 (33-33) | 6.6 (7-7) |
| ctx4096 | 3442 | 32.7 (33-33) | 5.8 (6-6) |
| ctx8192 | 6576 | 32.6 (33-33) | 4.3 (4-4) |
| ctx16384 | 13640 | 32.3 (32-32) | 4.6 (5-5) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, DFlash drafter, 4 tokens |
|---|---|---|---|
| ctx512 | 458 | 933 (491) | 1657 (276) |
| ctx2048 | 1779 | 3038 (586) | 5010 (355) |
| ctx4096 | 3442 | 5813 (592) | 8957 (384) |
| ctx8192 | 6576 | 11349 (579) | 16901 (389) |
| ctx16384 | 13640 | 24780 (550) | 35402 (385) |
| **GPU memory GB** | | 12.23 | 12.38 |
| drop of free RAM GB | | 0.7 | 3.1 |
| private bytes GB (Windows counts VRAM allocations too) | | 13.01 | 13.64 |
| runs | | 1 | 1 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: llama.cpp, DFlash drafter, 4 tokens: 456/456, 342/342, 8/436, 79/376, 337/337

### Muse-Glimmer 1.5 30B UD-IQ2_M, three prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 192 generated tokens.

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, DFlash drafter, 4 tokens | llama.cpp, DFlash drafter, 8 tokens | llama.cpp, DFlash 3, drafter on the CPU | llama.cpp, DFlash 5, drafter on the CPU |
|---|---|---|---|---|---|---|
| code_new | 47 | 33.7 (34-34) | 5.5 (6-6) | 5.1 (5-5) | 13.3 (13-13) | 12.3 (12-12) |
| german | 43 | 33.7 (34-34) | 5.7 (6-6) | 5.9 (6-6) | 13.3 (13-13) | 12.3 (12-12) |
| summarise | 1588 | 32.9 (33-33) | 6.7 (7-7) | 6.8 (7-7) | 14.3 (14-14) | 14.3 (14-14) |
| **harmonic mean** | | **33.4** | **5.9** | **5.9** | **13.6** | **12.9** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, DFlash drafter, 4 tokens | llama.cpp, DFlash drafter, 8 tokens | llama.cpp, DFlash 3, drafter on the CPU | llama.cpp, DFlash 5, drafter on the CPU |
|---|---|---|---|---|---|---|
| code_new | 47 | 276 (170) | 854 (55) | 845 (56) | 408 (115) | 403 (116) |
| german | 43 | 259 (166) | 864 (50) | 833 (52) | 404 (106) | 411 (105) |
| summarise | 1588 | 2871 (553) | 4545 (349) | 4526 (351) | 3228 (492) | 3233 (491) |
| **GPU memory GB** | | 11.98 | 12.40 | 12.42 | 12.46 | 12.45 |
| drop of free RAM GB | | 0.5 | 2.6 | 2.8 | 2.6 | 2.4 |
| private bytes GB (Windows counts VRAM allocations too) | | 12.76 | 13.52 | 13.64 | 13.61 | 13.64 |
| runs | | 2 | 2 | 2 | 2 | 2 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: llama.cpp, DFlash drafter, 4 tokens: 431/861, 843/884, 323/853; llama.cpp, DFlash drafter, 8 tokens: 338/861, 388/884, 573/853; llama.cpp, DFlash 3, drafter on the CPU: 431/861, 843/884, 749/853; llama.cpp, DFlash 5, drafter on the CPU: 431/861, 145/884, 749/853

### Muse-Glimmer 1.5 30B UD-Q4_K_XL, context length, temperature 0, context 20480

Decode in tokens per second, median of the runs; 96 generated tokens.

| prompt | tokens | llama.cpp, automatic fit |
|---|---|---|
| ctx512 | 458 | 10.0 (10-10) |
| ctx2048 | 1779 | 9.6 (10-10) |
| ctx4096 | 3442 | 9.4 (9-9) |
| ctx8192 | 6576 | 9.2 (9-9) |
| ctx16384 | 13640 | 8.7 (9-9) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit |
|---|---|---|
| ctx512 | 458 | 1506 (304) |
| ctx2048 | 1779 | 5271 (338) |
| ctx4096 | 3442 | 9853 (349) |
| ctx8192 | 6576 | 18945 (347) |
| ctx16384 | 13640 | 40432 (337) |
| **GPU memory GB** | | 12.16 |
| drop of free RAM GB | | 4.0 |
| private bytes GB (Windows counts VRAM allocations too) | | 13.03 |
| runs | | 1 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: 

### Muse-Glimmer 1.5 30B UD-Q4_K_XL, three prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 192 generated tokens.

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, DFlash drafter, 4 tokens |
|---|---|---|---|
| code_new | 47 | 10.7 (11-11) | 8.0 (8-8) |
| german | 43 | 10.8 (11-11) | 7.8 (8-8) |
| summarise | 1588 | 10.3 (10-10) | 9.2 (9-9) |
| **harmonic mean** | | **10.6** | **8.3** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, DFlash drafter, 4 tokens |
|---|---|---|---|
| code_new | 47 | 655 (72) | 898 (52) |
| german | 43 | 677 (64) | 892 (48) |
| summarise | 1588 | 4751 (334) | 5793 (274) |
| **GPU memory GB** | | 12.22 | 12.45 |
| drop of free RAM GB | | 3.7 | 6.0 |
| private bytes GB (Windows counts VRAM allocations too) | | 13.04 | 13.69 |
| runs | | 2 | 2 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: llama.cpp, DFlash drafter, 4 tokens: 132/800, 156/883, 112/865
<!-- end -->

### NemoChonk-Nano 95B-A7B Preview UD-IQ2_XXS (mixture of experts, 26.8 GB)
Three rounds, model on the NVMe drive. Expert counts for the placement come from a calibration text that shares no run of 12 tokens with the fresh prompts (2 runs with the two longest texts). Quality on 4095 tokens: PPL 2.578 against 2.572 for llama.cpp, KL 0.0014, same leading token 98.8 %. Question set 20 of 20. Both engines ran without the draft block.
116 365 tokens (one text with five hidden facts, all found by both): this engine with a 4-bit cache reads 623 and 624 t/s (two runs) and writes 53.3 t/s; llama.cpp with ubatch 2048 and a q8_0 cache 298 and 16.9 t/s (one run). Logs: `results/nemo_final/long124-*`.

<!-- auto nemo -->
### NemoChonk-Nano 95B-A7B Preview UD-IQ2_XXS, context length, temperature 0, context 40960

Decode in tokens per second, median of the runs; 128 generated tokens.

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| ctx512 | 469 | 19.7 (19-20) | 19.4 (19-20) | 69.4 (69-70) |
| ctx2048 | 1855 | 21.4 (21-22) | 21.1 (21-21) | 63.4 (63-65) |
| ctx4096 | 3585 | 20.3 (20-21) | 20.4 (19-20) | 59.1 (59-59) |
| ctx8192 | 6862 | 20.7 (20-21) | 20.7 (21-21) | 61.6 (61-62) |
| ctx16384 | 14133 | 20.6 (20-21) | 20.5 (20-21) | 55.1 (55-55) |
| ctx32768 | 28756 | 20.2 (20-21) | 20.2 (20-20) | 55.4 (55-58) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| ctx512 | 469 | 7827 (60) | 8478 (55) | 1059 (443) |
| ctx2048 | 1855 | 10800 (172) | 6279 (295) | 2114 (877) |
| ctx4096 | 3585 | 16803 (213) | 9117 (393) | 4154 (863) |
| ctx8192 | 6862 | 32837 (209) | 16291 (421) | 7312 (938) |
| ctx16384 | 14133 | 65225 (217) | 28814 (490) | 14765 (957) |
| ctx32768 | 28756 | 135097 (213) | 57982 (496) | 30130 (954) |
| **GPU memory GB** | | 12.66 | 12.15 | 12.47 |
| drop of free RAM GB | | 15.6 | 16.4 | 14.7 |
| private bytes GB (Windows counts VRAM allocations too) | | 14.02 | 13.74 | 28.67 |
| runs | | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: llama.cpp, automatic fit, ubatch 2048: 505/505, 29/508, 568/568, 488/488, 7/646, 7/612; Stoker: 505/505, 508/508, 568/568, 488/488, 646/646, 3/612

### NemoChonk-Nano 95B-A7B Preview UD-IQ2_XXS, fresh prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| recipe | 37 | 19.4 (19-20) | 20.1 (19-20) | 72.0 (72-72) |
| sql | 57 | 19.3 (19-20) | 19.7 (19-20) | 72.2 (72-72) |
| history | 29 | 21.0 (21-22) | 21.5 (20-22) | 71.5 (71-72) |
| rust | 35 | 20.0 (19-20) | 20.2 (19-20) | 68.3 (68-68) |
| franzoesisch | 29 | 21.5 (21-22) | 21.7 (22-22) | 70.6 (71-71) |
| physics | 52 | 21.2 (20-22) | 21.4 (21-22) | 73.1 (73-73) |
| review | 1114 | 21.6 (21-22) | 21.6 (21-22) | 65.8 (66-66) |
| manual | 1032 | 21.8 (20-22) | 22.0 (21-22) | 72.7 (73-73) |
| **harmonic mean** | | **20.7** | **21.0** | **70.7** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| recipe | 37 | 1816 (20) | 2500 (15) | 292 (127) |
| sql | 57 | 2630 (22) | 2677 (21) | 760 (75) |
| history | 29 | 765 (38) | 849 (34) | 248 (117) |
| rust | 35 | 1040 (34) | 1028 (34) | 240 (146) |
| franzoesisch | 29 | 730 (40) | 703 (41) | 231 (125) |
| physics | 52 | 1515 (34) | 1505 (35) | 761 (68) |
| review | 1114 | 6806 (164) | 4119 (270) | 1874 (594) |
| manual | 1032 | 5200 (198) | 3472 (297) | 1304 (791) |
| **GPU memory GB** | | 12.19 | 12.43 | 12.46 |
| drop of free RAM GB | | 15.8 | 15.7 | 14.2 |
| private bytes GB (Windows counts VRAM allocations too) | | 14.38 | 14.57 | 28.16 |
| runs | | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: llama.cpp, automatic fit, ubatch 2048: 871/871, 901/901, 1205/1205, 991/991, 1277/1277, 867/867, 0/1233, 7/1029; Stoker: 871/871, 901/901, 312/1205, 991/991, 449/1277, 9/867, 0/1233, 7/1029
<!-- end -->

### Inkling 2 Mini 26B UD-IQ3_XXS (looped core, mixture of experts, 11.7 GB)
Quality against llama.cpp on the CPU (1535 tokens): PPL 3.794 against 3.788, KL 0.0047; llama.cpp's own Vulkan path 0.0150. Question set 20 of 20, API tests passed.
About 90 % of the experts fit into VRAM here, so there is little to gain from placing them well. **On short prompts stock llama.cpp writes slightly faster (64.4 against 62.6 t/s). At reading llama.cpp with ubatch 2048 is ahead** (892 against 782 t/s for 35 698 tokens), but this setting writes at only 26-31 t/s. From 512 tokens of context on, this engine writes faster (45-50 against 36-46). Both sides had about 12.5 GB of VRAM. Stock llama.cpp switched between two speeds (38 and 46 t/s) from round to round, depending on how many experts its automatic fit put into VRAM; the table shows the median.

<!-- auto inkling -->
### Inkling 2 Mini 26B UD-IQ3_XXS, context length, temperature 0, context 40960

Decode in tokens per second, median of the runs; 128 generated tokens.

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| ctx512 | 555 | 38.1 (38-47) | 30.7 (31-31) | 50.0 (50-50) |
| ctx2048 | 2123 | 39.5 (38-46) | 28.8 (29-29) | 49.6 (50-50) |
| ctx4096 | 4138 | 45.6 (38-46) | 28.5 (28-29) | 48.5 (48-49) |
| ctx8192 | 8065 | 43.7 (38-45) | 28.2 (28-28) | 50.0 (50-50) |
| ctx16384 | 16721 | 36.7 (36-44) | 27.4 (27-28) | 46.2 (46-46) |
| ctx32768 | 35698 | 36.2 (35-37) | 26.3 (26-26) | 45.2 (45-45) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| ctx512 | 555 | 1090 (509) | 952 (583) | 886 (626) |
| ctx2048 | 2123 | 3013 (705) | 2488 (853) | 2660 (798) |
| ctx4096 | 4138 | 5490 (754) | 4117 (1005) | 4942 (837) |
| ctx8192 | 8065 | 10580 (762) | 7387 (1092) | 9342 (863) |
| ctx16384 | 16721 | 22862 (731) | 16593 (1008) | 19933 (839) |
| ctx32768 | 35698 | 54197 (659) | 40038 (892) | 45656 (782) |
| **GPU memory GB** | | 12.64 | 12.63 | 11.96 |
| drop of free RAM GB | | 2.8 | 4.1 | 3.4 |
| private bytes GB (Windows counts VRAM allocations too) | | 14.70 | 15.19 | 15.60 |
| runs | | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: llama.cpp, automatic fit, ubatch 2048: 460/460, 14/471, 329/329, 487/498, 71/501, 24/423; Stoker: 25/460, 1/471, 36/329, 56/498, 71/501, 38/423

### Inkling 2 Mini 26B UD-IQ3_XXS, fresh prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| recipe | 46 | 66.0 (66-66) | 57.7 (57-58) | 67.0 (67-67) |
| sql | 69 | 65.8 (66-66) | 57.6 (56-58) | 60.7 (61-61) |
| history | 37 | 65.9 (66-66) | 57.8 (58-60) | 66.9 (67-67) |
| rust | 44 | 65.9 (66-66) | 57.5 (58-58) | 57.1 (57-57) |
| franzoesisch | 39 | 65.9 (66-66) | 57.8 (57-58) | 66.5 (66-67) |
| physics | 63 | 65.8 (66-66) | 57.7 (57-58) | 62.1 (62-62) |
| review | 1538 | 60.4 (60-61) | 55.8 (56-56) | 61.4 (61-61) |
| manual | 1174 | 60.4 (60-61) | 55.6 (55-56) | 60.6 (61-61) |
| **harmonic mean** | | **64.4** | **57.2** | **62.6** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, automatic fit | llama.cpp, automatic fit, ubatch 2048 | Stoker |
|---|---|---|---|---|
| recipe | 46 | 289 (159) | 379 (121) | 248 (186) |
| sql | 69 | 305 (226) | 443 (156) | 261 (264) |
| history | 37 | 252 (147) | 348 (106) | 221 (168) |
| rust | 44 | 246 (179) | 320 (137) | 235 (187) |
| franzoesisch | 39 | 252 (155) | 309 (126) | 211 (185) |
| physics | 63 | 261 (242) | 338 (187) | 241 (262) |
| review | 1538 | 1604 (959) | 1313 (1171) | 1688 (911) |
| manual | 1174 | 1369 (857) | 1106 (1061) | 1360 (863) |
| **GPU memory GB** | | 12.28 | 12.52 | 12.49 |
| drop of free RAM GB | | 2.2 | 2.7 | 2.3 |
| private bytes GB (Windows counts VRAM allocations too) | | 15.20 | 15.30 | 14.77 |
| runs | | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, automatic fit before the first difference, of its total: llama.cpp, automatic fit, ubatch 2048: 878/878, 736/736, 238/1020, 309/756, 1016/1016, 526/526, 62/1069, 2/968; Stoker: 49/878, 636/736, 86/1020, 0/756, 20/1016, 8/526, 62/1069, 2/968
<!-- end -->

### Qwen4 35B-A3B GSQ-RCO IQ3_XXS (15.5 GB, published by ISTA-DASLab)
The same prompts as for UD-IQ4_XS above, three rounds, about 12.1-12.5 GB of VRAM on each side. The n-gram table is the one of the unsloth file (IQ4_NL). Quality on 2046 tokens against llama.cpp with the same file: 16-bit cache (PPL 5.833, KL 0.016), 4-bit cache (PPL 5.853, KL 0.025), llama.cpp (PPL 5.848). llama.cpp against itself with another pass size 0.014. Question set 19 of 20, llama.cpp 20; the one difference comes from a tie between two experts (JOURNAL E-085). On this text the file itself has a slightly higher perplexity than UD-IQ4_XS (5.85 against 5.76 in llama.cpp).
**Reading is level with llama.cpp** (1402 against 1416 t/s at 29 885 tokens, ubatch 2048): with 95 % of the expert uses in VRAM the better placement no longer helps there. Writing is 2.5 to 3 times as fast.
124 169 tokens with a 4-bit cache, one run: writing 86.2 t/s; reading 560 t/s as measured, with 125 s of pauses for cooling in it, calculated without them 1284 t/s. llama.cpp (ubatch 2048, q8_0 cache, no draft): 304 t/s reading, 19.3 t/s writing. Both found all five hidden facts.

<!-- auto gsq -->
### Qwen4 35B-A3B GSQ-RCO IQ3_XXS, context length, temperature 0, context 40960

Decode in tokens per second, median of the runs; 128 generated tokens.

| prompt | tokens | llama.cpp, ubatch 2048, 8 threads | llama.cpp, MTP 1, 8 threads | Stoker, plain | Stoker, MTP 1 |
|---|---|---|---|---|---|
| ctx512 | 514 | 37.9 (38-38) | 36.0 (36-36) | 96.6 (97-97) | 130.2 (130-131) |
| ctx2048 | 1953 | 37.2 (37-37) | 44.1 (44-44) | 81.9 (81-82) | 124.3 (100-125) |
| ctx4096 | 3723 | 37.0 (37-37) | 37.3 (37-37) | 78.1 (78-78) | 97.5 (97-98) |
| ctx8192 | 7055 | 36.9 (37-37) | 38.1 (37-38) | 77.5 (77-78) | 106.7 (106-107) |
| ctx16384 | 14729 | 36.8 (37-37) | 40.5 (40-41) | 74.0 (71-74) | 107.8 (108-108) |
| ctx32768 | 29885 | 36.5 (36-37) | 40.4 (40-40) | 72.1 (72-73) | 101.6 (102-102) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, ubatch 2048, 8 threads | llama.cpp, MTP 1, 8 threads | Stoker, plain | Stoker, MTP 1 |
|---|---|---|---|---|---|
| ctx512 | 514 | 936 (549) | 1071 (480) | 602 (854) | 599 (858) |
| ctx2048 | 1953 | 1480 (1320) | 3456 (565) | 1558 (1253) | 1567 (1246) |
| ctx4096 | 3723 | 2764 (1347) | 6609 (563) | 2789 (1335) | 2786 (1336) |
| ctx8192 | 7055 | 5335 (1322) | 11991 (588) | 5147 (1371) | 5135 (1374) |
| ctx16384 | 14729 | 10905 (1351) | 25112 (587) | 10958 (1344) | 10902 (1351) |
| ctx32768 | 29885 | 21100 (1416) | 51569 (580) | 21323 (1402) | 21322 (1402) |
| **GPU memory GB** | | 12.41 | 12.49 | 12.09 | 12.09 |
| drop of free RAM GB | | 5.2 | 5.9 | 6.5 | 5.3 |
| private bytes GB (Windows counts VRAM allocations too) | | 14.45 | 15.28 | 17.65 | 17.68 |
| runs | | 3 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, ubatch 2048, 8 threads before the first difference, of its total: llama.cpp, MTP 1, 8 threads: 14/517, 64/542, 12/575, 1/476, 24/487, 306/471; Stoker, plain: 79/517, 84/542, 26/575, 1/476, 37/487, 166/471; Stoker, MTP 1: 79/517, 84/542, 26/575, 1/476, 37/487, 166/471

### Qwen4 35B-A3B GSQ-RCO IQ3_XXS, mixed prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp, stock (automatic fit) | llama.cpp, ubatch 2048, 8 threads | llama.cpp, MTP 1, 8 threads | Stoker, plain | Stoker, MTP 1 |
|---|---|---|---|---|---|---|
| code_new | 34 | 46.4 (46-47) | 41.1 (41-41) | 51.5 (51-52) | 100.1 (100-100) | 145.7 (143-146) |
| code_edit | 947 | 46.7 (47-47) | 40.9 (41-41) | 49.9 (50-50) | 90.6 (91-91) | 138.9 (138-139) |
| code_raw | 1170 | 46.6 (46-47) | 40.9 (41-41) | 49.6 (49-50) | 90.2 (90-90) | 141.9 (141-142) |
| explain | 23 | 46.7 (47-47) | 41.1 (41-41) | 48.9 (48-49) | 98.0 (98-98) | 146.5 (144-147) |
| maths | 43 | 46.7 (47-47) | 41.2 (41-42) | 50.7 (51-51) | 99.6 (99-100) | 156.8 (155-157) |
| german | 29 | 46.7 (47-47) | 41.2 (41-41) | 49.2 (49-49) | 100.0 (100-100) | 148.7 (146-149) |
| story | 24 | 46.7 (47-47) | 41.0 (41-41) | 46.3 (46-46) | 101.4 (101-101) | 143.2 (141-143) |
| prose_raw | 7 | 46.8 (47-47) | 41.0 (41-41) | 45.5 (45-46) | 101.5 (102-102) | 145.5 (142-146) |
| summarise | 1732 | 46.2 (46-46) | 40.7 (40-41) | 48.3 (48-48) | 85.0 (85-85) | 129.8 (129-130) |
| shell | 30 | 46.6 (46-47) | 40.9 (41-41) | 47.5 (47-48) | 101.2 (101-101) | 149.5 (147-150) |
| **harmonic mean** | | **46.6** | **41.0** | **48.7** | **96.4** | **144.3** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, stock (automatic fit) | llama.cpp, ubatch 2048, 8 threads | llama.cpp, MTP 1, 8 threads | Stoker, plain | Stoker, MTP 1 |
|---|---|---|---|---|---|---|
| code_new | 34 | 325 (105) | 501 (68) | 344 (99) | 152 (224) | 167 (203) |
| code_edit | 947 | 1290 (734) | 952 (995) | 1569 (603) | 844 (1122) | 831 (1140) |
| code_raw | 1170 | 1725 (678) | 970 (1207) | 2120 (552) | 976 (1199) | 984 (1188) |
| explain | 23 | 289 (79) | 303 (76) | 331 (69) | 135 (170) | 141 (163) |
| maths | 43 | 545 (79) | 599 (72) | 887 (48) | 205 (209) | 230 (187) |
| german | 29 | 244 (119) | 306 (95) | 267 (108) | 138 (210) | 142 (205) |
| story | 24 | 283 (85) | 311 (77) | 315 (76) | 127 (190) | 120 (201) |
| prose_raw | 7 | 136 (52) | 121 (58) | 138 (51) | 58 (121) | 41 (172) |
| summarise | 1732 | 2289 (757) | 1196 (1448) | 2850 (608) | 1498 (1157) | 1493 (1160) |
| shell | 30 | 305 (98) | 312 (96) | 335 (90) | 133 (225) | 148 (203) |
| **GPU memory GB** | | 12.32 | 12.24 | 12.39 | 12.11 | 12.11 |
| drop of free RAM GB | | 5.0 | 5.1 | 5.9 | 4.1 | 4.2 |
| private bytes GB (Windows counts VRAM allocations too) | | 15.74 | 15.41 | 16.77 | 16.49 | 16.49 |
| runs | | 3 | 3 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, stock (automatic fit) before the first difference, of its total: llama.cpp, ubatch 2048, 8 threads: 986/986, 862/862, 84/770, 350/1016, 789/789, 618/965, 966/966, 743/1170, 56/907, 302/845; llama.cpp, MTP 1, 8 threads: 381/986, 170/862, 110/770, 291/1016, 203/789, 344/965, 472/966, 185/1170, 907/907, 422/845; Stoker, plain: 381/986, 197/862, 0/770, 205/1016, 789/789, 167/965, 436/966, 45/1170, 630/907, 302/845; Stoker, MTP 1: 381/986, 197/862, 0/770, 205/1016, 789/789, 167/965, 436/966, 45/1170, 630/907, 302/845
<!-- end -->

### Qwen3.8 27B UD-IQ3_XXS (dense, 10.9 GB)
Quality against llama.cpp (4095 tokens): PPL 2.480 against 2.481, KL 0.0004, same leading token 99.3 %; with the 4-bit cache KL 0.0032. Question set 20 of 20 on both sides, API tests passed. The model lies entirely in VRAM on both sides.
Largest context tested: 65 536 tokens with the 4-bit cache and the draft block (12.45 GB allocated). With 62 790 tokens in it: reading 282 t/s as measured, with 100 s of pauses for cooling in it; calculated without them 512 t/s; writing 50.3 t/s, all five hidden facts found; one run, not compared with llama.cpp, whose q8_0 cache would need more VRAM than is allowed here.

<!-- auto q38 -->
### Qwen3.8 27B UD-IQ3_XXS, context length, temperature 0, context 40960

Decode in tokens per second, median of the runs; 128 generated tokens.

| prompt | tokens | llama.cpp, q8_0 cache, ubatch 2048 | llama.cpp, q8_0 cache, MTP 2 | Stoker, 4-bit cache | Stoker, 4-bit cache, MTP 2 |
|---|---|---|---|---|---|
| ctx512 | 514 | 34.2 (34-34) | 47.8 (48-48) | 36.8 (37-37) | 75.1 (75-75) |
| ctx2048 | 1953 | 33.8 (34-34) | 51.3 (51-52) | 36.4 (35-37) | 77.7 (77-78) |
| ctx4096 | 3723 | 33.7 (34-34) | 54.6 (54-55) | 35.7 (36-36) | 80.6 (81-81) |
| ctx8192 | 7055 | 33.2 (33-33) | 52.2 (52-53) | 35.0 (35-35) | 72.2 (72-72) |
| ctx16384 | 14729 | 32.1 (32-32) | 45.4 (45-46) | 33.5 (33-34) | 61.9 (62-62) |
| ctx32768 | 29885 | 30.4 (30-30) | 39.4 (39-39) | 30.8 (31-31) | 54.2 (54-54) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp, q8_0 cache, ubatch 2048 | llama.cpp, q8_0 cache, MTP 2 | Stoker, 4-bit cache | Stoker, 4-bit cache, MTP 2 |
|---|---|---|---|---|---|
| ctx512 | 514 | 971 (529) | 1019 (505) | 817 (629) | 822 (625) |
| ctx2048 | 1953 | 3179 (614) | 3475 (562) | 2897 (674) | 2895 (675) |
| ctx4096 | 3723 | 6160 (604) | 6717 (554) | 5575 (668) | 5559 (670) |
| ctx8192 | 7055 | 12212 (578) | 13491 (523) | 10596 (666) | 10585 (666) |
| ctx16384 | 14729 | 29537 (499) | 33436 (441) | 23059 (639) | 22965 (641) |
| ctx32768 | 29885 | 80802 (370) | 90731 (329) | 50594 (591) | 50408 (593) |
| **GPU memory GB** | | 12.81 | 13.05 | 12.72 | 12.72 |
| drop of free RAM GB | | 2.4 | 2.4 | 0.1 | 0.1 |
| private bytes GB (Windows counts VRAM allocations too) | | 15.92 | 16.95 | 12.90 | 12.84 |
| runs | | 3 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp, q8_0 cache, ubatch 2048 before the first difference, of its total: llama.cpp, q8_0 cache, MTP 2: 504/504, 481/481, 509/541, 531/531, 634/634, 588/588; Stoker, 4-bit cache: 111/504, 481/481, 99/541, 220/531, 5/634, 139/588; Stoker, 4-bit cache, MTP 2: 111/504, 481/481, 99/541, 223/531, 5/634, 139/588

### Qwen3.8 27B UD-IQ3_XXS, fresh prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp | llama.cpp, MTP 2 | Stoker | Stoker, MTP 2 |
|---|---|---|---|---|---|
| recipe | 27 | 35.0 (35-35) | 49.4 (49-49) | 37.8 (38-38) | 74.1 (74-74) |
| sql | 47 | 34.9 (35-35) | 57.8 (57-58) | 37.8 (38-38) | 86.1 (86-86) |
| history | 19 | 34.9 (35-35) | 51.1 (51-51) | 37.8 (38-38) | 76.9 (77-77) |
| rust | 25 | 34.9 (35-35) | 54.1 (54-54) | 37.8 (38-38) | 82.0 (82-82) |
| franzoesisch | 19 | 34.8 (35-35) | 54.5 (54-55) | 37.8 (38-38) | 81.2 (81-81) |
| physics | 43 | 34.8 (35-35) | 58.3 (58-59) | 37.8 (38-38) | 90.5 (90-91) |
| review | 1208 | 34.1 (34-34) | 55.0 (55-55) | 37.2 (37-37) | 79.4 (79-79) |
| manual | 1087 | 34.2 (34-34) | 55.2 (55-55) | 37.3 (37-37) | 80.2 (80-80) |
| **harmonic mean** | | **34.7** | **54.3** | **37.7** | **81.0** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp | llama.cpp, MTP 2 | Stoker | Stoker, MTP 2 |
|---|---|---|---|---|---|
| recipe | 27 | 260 (104) | 258 (104) | 167 (161) | 157 (172) |
| sql | 47 | 306 (154) | 321 (146) | 189 (249) | 194 (242) |
| history | 19 | 250 (76) | 271 (70) | 162 (117) | 159 (119) |
| rust | 25 | 248 (101) | 270 (93) | 160 (156) | 155 (161) |
| franzoesisch | 19 | 242 (78) | 254 (75) | 158 (121) | 165 (115) |
| physics | 43 | 307 (140) | 359 (120) | 193 (222) | 191 (226) |
| review | 1208 | 2230 (542) | 2303 (525) | 1845 (655) | 1836 (658) |
| manual | 1087 | 2041 (532) | 2124 (512) | 1674 (649) | 1672 (650) |
| **GPU memory GB** | | 10.99 | 11.45 | 12.25 | 12.25 |
| drop of free RAM GB | | 4.6 | 5.0 | 0.1 | 0.1 |
| private bytes GB (Windows counts VRAM allocations too) | | 16.58 | 18.03 | 12.36 | 12.36 |
| runs | | 3 | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp before the first difference, of its total: llama.cpp, MTP 2: 1057/1057, 461/1036, 736/1177, 991/991, 654/1098, 210/802, 33/1133, 608/953; Stoker: 1057/1057, 1036/1036, 736/1177, 991/991, 654/1098, 802/802, 0/1133, 608/953; Stoker, MTP 2: 1057/1057, 1036/1036, 736/1177, 991/991, 654/1098, 802/802, 0/1133, 608/953
<!-- end -->

### Qwen3.5 2B and 4B Q4_K_M
Quality against llama.cpp (4095 tokens): KL 0.0005 (2B), 0.0036 (4B). The same answers in the question set, wrong ones included.

<!-- auto q35small -->
### Qwen3.5 2B Q4_K_M, context length, temperature 0, context 40960

Decode in tokens per second, median of the runs; 128 generated tokens.

| prompt | tokens | Stoker, plain |
|---|---|---|
| ctx512 | 514 | 274.0 (274-274) |
| ctx2048 | 1953 | 275.3 (275-275) |
| ctx4096 | 3723 | 264.1 (264-264) |
| ctx8192 | 7055 | 259.4 (259-259) |
| ctx16384 | 14729 | 248.3 (248-248) |
| ctx32768 | 29885 | 228.9 (229-229) |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | Stoker, plain |
|---|---|---|
| ctx512 | 514 | 110 (4687) |
| ctx2048 | 1953 | 230 (8494) |
| ctx4096 | 3723 | 472 (7886) |
| ctx8192 | 7055 | 914 (7722) |
| ctx16384 | 14729 | 1915 (7692) |
| ctx32768 | 29885 | 4369 (6840) |
| **GPU memory GB** | | 2.15 |
| drop of free RAM GB | | 0.2 |
| private bytes GB (Windows counts VRAM allocations too) | | 2.23 |
| runs | | 1 |

Greedy text: characters equal to Stoker, plain before the first difference, of its total: 

### Qwen3.5 2B Q4_K_M, fresh prompts, temperature 0, context 4096

Decode in tokens per second, median of the runs (lowest to highest run); 256 generated tokens.

| prompt | tokens | llama.cpp HIP, stock | llama.cpp Vulkan, -fa on -ub 2048 | Stoker, plain |
|---|---|---|---|---|
| recipe | 27 | 201.4 (200-202) | 240.4 (232-243) | 283.8 (281-285) |
| sql | 47 | 202.4 (200-203) | 242.0 (238-244) | 283.8 (283-284) |
| history | 19 | 203.8 (203-204) | 240.5 (239-242) | 282.7 (280-284) |
| rust | 25 | 204.1 (204-204) | 239.3 (237-242) | 283.6 (283-284) |
| franzoesisch | 19 | 204.1 (204-205) | 243.5 (241-246) | 283.9 (284-285) |
| physics | 43 | 204.3 (203-205) | 243.0 (240-244) | 283.9 (282-284) |
| review | 1208 | 199.1 (199-200) | 240.4 (240-244) | 278.0 (277-279) |
| manual | 1087 | 199.3 (198-201) | 243.6 (243-245) | 278.8 (277-279) |
| **harmonic mean** | | **202.3** | **241.6** | **282.3** |

Time to first token in ms (prompt tokens per second in brackets).

| prompt | tokens | llama.cpp HIP, stock | llama.cpp Vulkan, -fa on -ub 2048 | Stoker, plain |
|---|---|---|---|---|
| recipe | 27 | 66 (411) | 85 (316) | 15 (1821) |
| sql | 47 | 65 (720) | 78 (604) | 35 (1326) |
| history | 19 | 59 (325) | 84 (226) | 30 (629) |
| rust | 25 | 69 (362) | 80 (311) | 32 (776) |
| franzoesisch | 19 | 56 (341) | 55 (347) | 29 (650) |
| physics | 43 | 69 (627) | 83 (520) | 34 (1278) |
| review | 1208 | 224 (5384) | 229 (5275) | 172 (7018) |
| manual | 1087 | 230 (4734) | 228 (4758) | 157 (6927) |
| **GPU memory GB** | | 1.82 | 1.76 | 1.69 |
| drop of free RAM GB | | 0.9 | 0.9 | 0.1 |
| private bytes GB (Windows counts VRAM allocations too) | | 1.25 | 2.97 | 1.82 |
| runs | | 3 | 3 | 3 |

Greedy text: characters equal to llama.cpp HIP, stock before the first difference, of its total: llama.cpp Vulkan, -fa on -ub 2048: 728/831, 492/978, 191/1236, 623/1010, 517/1118, 904/904, 181/979, 751/751; Stoker, plain: 38/831, 160/978, 191/1236, 623/1010, 517/1118, 904/904, 181/979, 751/751
<!-- end -->
