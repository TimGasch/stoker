#!/bin/bash
# Best llama.cpp settings for Qwen4 35B-A3B on this machine, llama-bench of the current build. One guarded job per line.
cd "$(dirname "$0")/.."; mkdir -p results/tune; O=results/tune/llama_bench_qwen4.md; M=$(cygpath -m ~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/*00001-of*)
b(){ echo "== $(date '+%F %T') $*" >> $O; MSYS_NO_PATHCONV=1 python coord/pc.py run --who engine --what "tune qwen4 $*" --cpu 10 --ram 5 --gpu --vram 11.4 --minutes 8 --wait 30 -- python bench/run_trimmed.py './third_party_build/llama-current/bin/llama-bench.exe' -m "$M" -ngl 99 -o md "$@" 2>&1 | grep -E "^\| qwen|STOPPED|error|rror:" >> $O; sleep 15; }
case $1 in
 moe) for n in 14 16 18 20 24; do b -ncmoe $n -t 6 -p 512 -n 32 -r 2 -fa 1; done;;
 moe2) for n in 10 12; do b -ncmoe $n -t 6 -p 512 -n 32 -r 2 -fa 1; done;;
 thr) for t in 4 5 6 8 10; do b -ncmoe $2 -t $t -p 0 -n 32 -r 3 -fa 1; done;;
 ub) for u in 512 1024 2048 4096; do b -ncmoe $2 -t $3 -p 4096 -n 0 -r 2 -fa 1 -b 4096 -ub $u; done;;
 fa) for f in 0 1; do b -ncmoe $2 -t $3 -p 2048 -n 32 -r 2 -fa $f; done;;
esac
