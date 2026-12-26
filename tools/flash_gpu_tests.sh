#!/bin/bash
# tools/flash_gpu_tests.sh   GPU tests that were prepared without the card, in this order; every one through the guard. Stops at the first failure.
# Kernels first, then the SSD level on Qwen4 GSQ. About 10 minutes. Results in results/flash and results/ssd. FROM=2 leaves out the kernels, FROM=3 also the runs without the SSD.
cd "$(dirname "$0")/.."; B='./build_nc3/'; M=${STOKER_MODELS:-models}/q4gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf; mkdir -p results/flash results/ssd; export RX_STATS=1
fail(){ echo "STOP: $1 (exit $2)"; exit $2; }
run(){ local n=$1 out=$2 in=$3; shift 3; free; bash tools/guarded.sh "$n" "$@" < $in > $out.tok 2> $out.txt; local c=$?; echo "exit $c" >> $out.txt; [ $c = 0 ] || fail "$n" $c; grep -E "^(experts|loaded|prompt|decode|pieces|disk):?" $out.txt; }
python tools/cool.py > /dev/null
free(){ [ -n "$WAIT_FREE" ] || return 0; timeout 1200 python tmp/wait_free.py || { echo "STOP: the card was not free for 20 minutes"; exit 75; }; }      # the user comes first
if [ "${FROM:-1}" = 1 ]; then free
# 1 kernels: all formats as before, now also 2560 columns; then every new shape
CPU=4 RAM=2 VRAM=2 MINUTES=5 bash tools/guarded.sh "kernel tests" "${B}test_kernels.exe" > results/flash/kernels.txt 2>&1; c=$?; tail -1 results/flash/kernels.txt; [ $c = 0 ] || fail "kernel tests" $c
CPU=4 RAM=3 VRAM=2 MINUTES=8 bash tools/guarded.sh "Flash Next kernels" "${B}test_flash.exe" > results/flash/shapes.txt 2>&1; c=$?; grep -E "FAIL|error|failed" results/flash/shapes.txt; [ $c = 0 ] || fail "Flash Next kernels" $c
fi
# 2 SSD level: the same prompts without it, in pieces without the SSD, with 5 GB of VRAM and 4 GB of RAM for experts, and with less
export RX_NO_MTP=1 CPU=6 MINUTES=8; I=tmp/q4gsq.ids; X="${B}rxrun.exe"; O=results/ssd
if [ "${FROM:-1}" != 3 ]; then
RAM=6 VRAM=11.2 run "GSQ without SSD level" $O/ref $I "$X" "$M" 4096 200 512 0
RX_PIECES=1 RAM=6 VRAM=11.2 run "GSQ in pieces, no SSD" $O/pieces $I "$X" "$M" 4096 200 512 0
fi
RX_EXPERT_VRAM=5 RX_HOST_GB=4 RAM=8 VRAM=8.5 run "GSQ with SSD level" $O/ssd $I "$X" "$M" 4096 200 512 0
RX_EXPERT_VRAM=3 RX_HOST_GB=2 RAM=6 VRAM=6.5 run "GSQ with SSD level, little memory" $O/ssd_small $I "$X" "$M" 4096 200 512 0
for v in pieces ssd ssd_small; do cmp -s $O/ref.tok $O/$v.tok && echo "$v: tokens identical" || echo "$v: TOKENS DIFFER"; diff <(grep "^top5" $O/ref.txt) <(grep "^top5" $O/$v.txt) > /dev/null && echo "$v: logits of the prompts identical" || echo "$v: LOGITS DIFFER"; done
