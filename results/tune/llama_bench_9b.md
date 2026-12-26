ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon RX 7800 XT (AMD proprietary driver) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp8: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: KHR_coopmat_m1
ggml_vulkan: codegen: on (shaderc)
| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --: | --------------: | -------------------: |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      256 |   0 |           pp512 |      1749.04 ± 28.26 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      256 |   0 |          pp4096 |      1763.72 ± 34.44 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      256 |   0 |            tg64 |         92.29 ± 1.02 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      256 |   1 |           pp512 |       1569.19 ± 1.88 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      256 |   1 |          pp4096 |       1445.72 ± 2.62 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      256 |   1 |            tg64 |         91.90 ± 0.55 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      512 |   0 |           pp512 |      1762.20 ± 25.54 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      512 |   0 |          pp4096 |      1804.65 ± 84.62 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      512 |   0 |            tg64 |         92.83 ± 0.27 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      512 |   1 |           pp512 |     1867.44 ± 119.14 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      512 |   1 |          pp4096 |       1731.37 ± 4.68 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |      512 |   1 |            tg64 |         92.51 ± 0.04 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     1024 |   0 |           pp512 |      1918.57 ± 21.52 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     1024 |   0 |          pp4096 |       1852.35 ± 0.44 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     1024 |   0 |            tg64 |         92.83 ± 0.10 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     1024 |   1 |           pp512 |      1752.85 ± 21.83 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     1024 |   1 |          pp4096 |      1730.63 ± 13.11 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     1024 |   1 |            tg64 |         92.12 ± 0.57 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     2048 |   0 |           pp512 |      1863.86 ± 72.88 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     2048 |   0 |          pp4096 |      2007.87 ± 14.49 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     2048 |   0 |            tg64 |         92.40 ± 0.89 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     2048 |   1 |           pp512 |      1924.42 ± 20.45 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     2048 |   1 |          pp4096 |      1888.60 ± 23.83 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | Vulkan     |  99 |     2048 |   1 |            tg64 |         92.02 ± 0.92 |

build: b3c4781 (1)
