== 2026-12-25 00:42:56 -ncmoe 14 -t 6 -p 512 -n 32 -r 2 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         14 |   1 |           pp512 |       157.12 ± 35.49 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         14 |   1 |            tg32 |         36.61 ± 1.43 |
== 2026-12-25 00:46:01 -ncmoe 16 -t 6 -p 512 -n 32 -r 2 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         16 |   1 |           pp512 |        116.01 ± 4.63 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         16 |   1 |            tg32 |         28.58 ± 1.71 |
== 2026-12-25 00:46:46 -ncmoe 18 -t 6 -p 512 -n 32 -r 2 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         18 |   1 |           pp512 |        159.68 ± 4.47 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         18 |   1 |            tg32 |         31.27 ± 2.73 |
== 2026-12-25 00:49:33 -ncmoe 20 -t 6 -p 512 -n 32 -r 2 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         20 |   1 |           pp512 |        143.88 ± 6.29 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         20 |   1 |            tg32 |         29.26 ± 0.88 |
== 2026-12-25 00:53:00 -ncmoe 24 -t 6 -p 512 -n 32 -r 2 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         24 |   1 |           pp512 |        149.16 ± 6.31 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         24 |   1 |            tg32 |         25.60 ± 2.84 |
== 2026-12-25 00:55:49 -ncmoe 10 -t 6 -p 512 -n 32 -r 2 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         10 |   1 |           pp512 |        155.34 ± 7.50 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         10 |   1 |            tg32 |         27.78 ± 0.83 |
== 2026-12-25 00:56:58 -ncmoe 12 -t 6 -p 512 -n 32 -r 2 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         12 |   1 |           pp512 |       137.28 ± 11.11 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         12 |   1 |            tg32 |         30.25 ± 0.61 |
== 2026-12-25 00:58:26 -ncmoe 14 -t 4 -p 0 -n 32 -r 3 -fa 1
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  99 |         14 |       4 |   1 |            tg32 |         16.31 ± 5.90 |
== 2026-12-25 02:07:38 automatic fit (-fitt 3900), threads 4,5,6,8,10
| model                          |       size |     params | backend    | ngl | threads |       fitt |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ---------: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |       4 |       3900 |            tg64 |         26.40 ± 2.67 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |       5 |       3900 |            tg64 |         32.85 ± 2.44 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |       6 |       3900 |            tg64 |         33.65 ± 2.19 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |       8 |       3900 |            tg64 |         34.64 ± 3.77 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |      10 |       3900 |            tg64 |         36.33 ± 2.03 |
== 2026-12-25 02:11:46 automatic fit (-fitt 3900), threads in reverse order 10,8,6
| model                          |       size |     params | backend    | ngl | threads |       fitt |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ---------: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |      10 |       3900 |            tg64 |         32.45 ± 0.84 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |       8 |       3900 |            tg64 |         38.17 ± 1.81 |
| qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  29.83 GiB |    56.38 B | Vulkan     |  -1 |       6 |       3900 |            tg64 |         36.62 ± 1.47 |
