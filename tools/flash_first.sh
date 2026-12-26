#!/bin/bash
# tools/flash_first.sh   first runs of Qwen3.8 Flash Next, when part 2 is complete and tools/flash_gpu_tests.sh has passed. Through the guard, stops at the first failure.
# There is no reference by llama.cpp (needs about 38 GB as mapped file): checked are the agreement of the three ways through the engine and the text itself.
cd "$(dirname "$0")/.."; D=${STOKER_MODELS:-models}/Qwen3.8-Flash-Next; M=$D/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf; B='./build_nc3/'; O=results/flash; export RX_STATS=1 RX_KV=4 CPU=8 MINUTES=${MINUTES:-15} VRAM=${VRAM:-11.2}
[ -f $D/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf ] || { echo "part 2 is not complete"; exit 1; }
build_nc3/rxcheck.exe "$M" 8192 4 512 2>&1 | tee $O/check.txt; [ ${PIPESTATUS[0]} = 0 ] || exit 1
# RAM: 4.1 GiB stay free at the start (the guard wants 4), 1.2 GiB for the process itself, 1.3e9 bytes for slots and staging areas; the rest holds experts, at most 14.3e9 bytes
plan(){ read RAM RX_HOST_GB < <(python -c "import sys; sys.path.insert(0,'coord'); import pc; r=pc.free_ram()-4.1; h=min(14.3,(r-1.2)*1.0737-1.3); print(round((h+1.3)/1.0737+1.2,1),round(h,1))"); export RAM RX_HOST_GB; echo "RAM booked $RAM GiB, experts in RAM $RX_HOST_GB GB"; }
for b in 512 8 1; do python tools/cool.py > /dev/null; plan; bash tools/guarded.sh "Flash Next first tokens, passes of $b" "${B}rxrun.exe" "$M" 8192 $([ $b = 512 ] && echo 200 || echo 24) $b 0 < <(if [ $b = 1 ]; then head -2 tmp/flash.ids; else cat tmp/flash.ids; fi) > $O/first$b.tok 2> $O/first$b.txt; c=$?; grep -E "^(experts|loaded|prompt|top5|decode|pieces|disk|error)" $O/first$b.txt; [ $c = 0 ] || { echo "STOP exit $c"; exit $c; }; done
while read -r l; do echo "$l" > tmp/one.tok; echo "--- answer"; python tools/detok.py "$M" tmp/one.tok; done < $O/first512.tok | tee $O/first512.answers.txt | head -80
