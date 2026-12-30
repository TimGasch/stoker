## Two clients sharing one Qwen4 model (30 December 2026)

Local development build, Windows, RX 7800 XT, 16 GB VRAM and 32 GB RAM. Qwen4 35B-A3B IQ3_XXS, 8,192 context, 4-bit KV, one draft, greedy, no thinking. One server per configuration, one copy of the weights. Named text sessions A and B have different prompts and project numbers. The server completes one request at a time.

    python bench/multi_agent.py qwen4
    python bench/multi_agent.py qwen4 --server-args --session-vram-mb 256

Each case primes both clients and measures four requests per client, reusing 1,073 prompt tokens on named follow-ups. A requests Python code, B requests fiction. The clients repeat their own prompts to isolate switching, so expert locality is unusually high. Cases run in table order with a shared expert cache. In the equal concurrent case the clients start 15 ms apart and alternate the leader. In the unequal case A always starts first. All 80 measured completions contained their own reference number in the first 30 characters. These are exploratory runs without confidence intervals.

| Case | Baseline total tok/s | GPU slots total tok/s | Baseline first content A / B (ms) | GPU slots first content A / B (ms) |
| --- | ---: | ---: | ---: | ---: |
| Grouped AAAABBBB, 64 each | 114.9 | 123.7 | 75.9 / 70.4 | 42.4 / 33.1 |
| Alternating ABAB, 64 each | 103.9 | 126.8 | 150.0 / 146.9 | 43.2 / 32.2 |
| Concurrent, 64 each | 112.2 | 129.5 | 364.9 / 357.3 | 271.7 / 273.5 |
| Concurrent, A 256 then B 32 | 123.9 | 136.5 | 148.4 / 2064.2 | 36.0 / 1851.7 |
| Alternating without session names, 64 each | 46.3 | 45.2 | 879.5 / 884.4 | 914.2 / 895.7 |

Throughput divides all output tokens by wall time from the first request to the last completion. First content is the average client-side delay including queueing. With alternating named requests, mean session selection fell from 108.26 to 5.62 ms. The two 128 MiB checkpoint slots reduced the initial VRAM expert count from 7,068 to 6,829 of 10,496. Both runs reported 11.65 GB allocated at load.

In the equal concurrent case, small-pass VRAM misses for A/B were 1/32 without GPU slots and 14/52 with slots, out of 100,576 accesses per client in each run. In the unequal case the corresponding miss rates were 1.01% / 1.81% and 1.27% / 2.36%. These counters include speculative passes of up to eight tokens. They do not measure large prefill transfers. A GPU session slot holds conversation state, not a private expert cache.

The four-slot LRU reproduction in the script gives 64/64 and 256/256 misses with sharing, then 1/64 and 256/256 with a 1+3 split. Stoker scores decayed usage and calibration counts. The LRU result does not predict Stoker's miss rate. Test scheduling and unrelated changing prompts before introducing expert quotas.

The separate tests/test_gpu_sessions.py regression compares growing conversations against uninterrupted references and exercises disk fallback with four names and zero host cache budget.

## Three and four clients with growing text contexts

Run from the repository root with the registered qwen4 IQ3_XXS model using the following command.

    python bench/multi_context.py --out build/multi-context.json

One RX 7800 XT, one Stoker process, one copy of the model, 67,584 tokens of configured context, 4-bit KV, one speculative draft and a 256 MiB pool split into two GPU slots. The model reported 11.63 GB allocated at load. Each client has a different number, repeated padding word and task. Requests arrive 15 ms apart and overlap at the client. The server processes them serially. Each client leads once per size. The first three sessions extend together, then the fourth primes separately before the four-client rounds. Extension time is excluded from warm throughput.

| Prompt tokens | Clients | Total tok/s | Mean first content (ms) | Max first content (ms) | Mean selection (ms) | Number in first 30 characters |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8193 | 3 | 88.82 | 832 | 1673 | 57.3 | 6/9 |
| 8193 | 4 | 88.85 | 1148 | 2308 | 68.98 | 12/16 |
| 16368 | 3 | 74.8 | 1045 | 2047 | 172.33 | 9/9 |
| 16368 | 4 | 76.87 | 1435 | 2811 | 173.38 | 16/16 |
| 32735 | 3 | 68.17 | 1221 | 2259 | 247.37 | 9/9 |
| 32735 | 4 | 70.52 | 1626 | 3080 | 235.18 | 16/16 |
| 65486 | 3 | 59.7 | 1484 | 2676 | 367.58 | 9/9 |
| 65486 | 4 | 59.43 | 2021 | 3707 | 368.4 | 16/16 |

All 100 timed requests generated 64 tokens and reused all but the last five prompt tokens. No session state files appeared in the isolated cache directory. At 16k and above the text state exceeds the 128 MiB slot size, so those checkpoints use host RAM. Using 32k as a prefix, extending A, B and C to 64k took 66.78 seconds in total including 16 output tokens each. The 64k row is not a cold-start measurement.

### Per-client warm results

| Prompt tokens | Clients | Agent | Mean first content (ms) | Mean selection (ms) | Small-pass miss rate |
| ---: | ---: | --- | ---: | ---: | ---: |
| 8193 | 3 | A | 826 | 77.9 | 4.70% |
| 8193 | 3 | B | 785 | 29.2 | 5.11% |
| 8193 | 3 | C | 885 | 64.8 | 1.99% |
| 8193 | 4 | A | 1178 | 75.4 | 2.97% |
| 8193 | 4 | B | 1077 | 22.8 | 4.79% |
| 8193 | 4 | C | 1137 | 62.6 | 4.06% |
| 8193 | 4 | D | 1199 | 115.1 | 4.06% |
| 16368 | 3 | A | 1003 | 172.1 | 3.92% |
| 16368 | 3 | B | 1029 | 179.3 | 4.87% |
| 16368 | 3 | C | 1102 | 165.6 | 2.29% |
| 16368 | 4 | A | 1383 | 171.6 | 2.97% |
| 16368 | 4 | B | 1403 | 178.8 | 4.92% |
| 16368 | 4 | C | 1477 | 166.7 | 4.03% |
| 16368 | 4 | D | 1476 | 176.3 | 4.37% |
| 32735 | 3 | A | 1196 | 246.6 | 3.61% |
| 32735 | 3 | B | 1217 | 253.0 | 4.55% |
| 32735 | 3 | C | 1250 | 242.5 | 2.45% |
| 32735 | 4 | A | 1587 | 232.2 | 2.70% |
| 32735 | 4 | B | 1592 | 235.9 | 4.65% |
| 32735 | 4 | C | 1648 | 240.7 | 4.37% |
| 32735 | 4 | D | 1676 | 231.9 | 3.93% |
| 65486 | 3 | A | 1445 | 368.5 | 3.58% |
| 65486 | 3 | B | 1472 | 369.2 | 4.36% |
| 65486 | 3 | C | 1534 | 365.0 | 2.72% |
| 65486 | 4 | A | 2001 | 370.0 | 2.80% |
| 65486 | 4 | B | 2002 | 365.9 | 4.77% |
| 65486 | 4 | C | 2057 | 371.5 | 4.67% |
| 65486 | 4 | D | 2024 | 366.1 | 3.34% |

### 8k diagnostic

All seven failed warm number checks were for A at 8k. A separate A-B-C-A replay showed that A declined the repeated padding prompt both cold and after restoring 8,188 tokens. Asked directly for the original number in a follow-up, it returned 5724 correctly. This points to a prompt refusal rather than a session mix-up. The timing runs used synthetic padding and repeated prompts, so they do not establish accuracy on real agent histories.
