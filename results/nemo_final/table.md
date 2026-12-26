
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
