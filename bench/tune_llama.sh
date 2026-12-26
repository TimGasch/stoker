#!/bin/bash
# Looks for the best llama.cpp settings with llama-bench (current build): flash attention and batch sizes.
cd "$(dirname "$0")/.."; mkdir -p results/tune; M="${STOKER_MODELS:-models}/Qwen3.5-9B-Q4_K_M.gguf"
MSYS_NO_PATHCONV=1 python coord/pc.py run --who engine --what "tune llama.cpp" --cpu 6 --ram 4 --gpu --vram 9 --minutes 10 --wait 5 -- './third_party_build/llama-current/bin/llama-bench.exe' -m "$M" -ngl 99 -t 6 -p 512,4096 -n 64 -r 3 -fa 0,1 -b 2048 -ub 256,512,1024,2048 -o md
