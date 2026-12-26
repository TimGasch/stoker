#!/bin/bash
# tools/family_check.sh KEY MODEL.gguf [steps]   guarded checks of one model against llama.cpp: first quality first tokens, then perplexity and KL, API, question set
# Build folder: RX_BUILD. Bookings: RAM, VRAM (GiB). Results: results/family/KEY-*.  steps: any of "first ppl kv4 api quiz"
cd "$(dirname "$0")/.."; K=$1; M=$2; S=${3:-first ppl kv4 api quiz}; D=results/family; mkdir -p $D tmp/logits; X="./${RX_BUILD:-build}"; L=./third_party_build/llama-current/bin; export CPU=6 WAIT=${WAIT:-60} MINUTES=${MINUTES:-9} RAM=${RAM:-6} VRAM=${VRAM:-9}
g(){ python tools/cool.py > /dev/null; bash tools/guarded.sh "$@"; c=$?; [ $c = 77 ] && exit 77; return $c; }; note(){ echo "# $(date '+%F %T') $K commit $(git rev-parse --short HEAD) build $X"; }
for s in $S; do case $s in
 first) [ -f $D/$K-first.json ] || g "$K first tokens, llama.cpp" python tests/first_token.py "$M" $D/$K-first.json tmp/$K.ids > $D/$K-ref.log 2>&1
        { note; g "$K first tokens" "$X/rxrun.exe" "$M" 4096 ${GEN:-16} 512 0 < tmp/$K.ids; echo "# exit $?"; } > $D/$K-run.txt 2>&1; { note; python tests/compare_first.py $D/$K-first.json $D/$K-run.txt; } | tee $D/$K-first.txt | cut -c1-210;;
 ppl)   [ -f tmp/logits/$K.bin ] || TRIM_SECONDS=900 g "$K perplexity base, llama.cpp" python bench/run_trimmed.py "$L/llama-perplexity.exe" -m "$M" --fit-target 3900 -c 8192 -b 2048 -ub 512 -f bench/ppl_text.txt --chunks 1 -t 6 --save-all-logits tmp/logits/$K.bin > $D/$K-base.log 2>&1
        { note; g "$K perplexity" "$X/rxppl.exe" "$M" tmp/logits/$K.bin; } > $D/$K-ppl.txt 2>&1; grep -aE "chunk|error|STOPP" $D/$K-ppl.txt | tail -3 | cut -c1-130;;
 kv4)   { note; RX_KV=4 g "$K perplexity, 4-bit cache" "$X/rxppl.exe" "$M" tmp/logits/$K.bin; } > $D/$K-ppl-kv4.txt 2>&1; grep -aE "chunk|error|STOPP" $D/$K-ppl-kv4.txt | tail -2 | cut -c1-130;;
 api)   g "$K API" python tests/test_api.py "$X/stoker.exe" "$M" x $D/$K-api.txt > tmp/$K-api.log 2>&1; grep -E "FAIL|failed|rror|STOPP" tmp/$K-api.log | cut -c1-160;;
 quiz)  g "$K question set" python bench/quiz.py $D/$K-quiz.json -- "$X/stoker.exe" serve -m "$M" -c 4096 --drafts 0 ${RX_EXPERT_USAGE:+--expert-usage $RX_EXPERT_USAGE} > $D/$K-quiz.txt 2>&1; tail -1 $D/$K-quiz.txt;;
 quizref) g "$K question set, llama.cpp" python bench/quiz.py $D/$K-quiz-llama.json -- "$L/llama-server.exe" -m "$M" -c 4096 -np 1 --no-webui --fit-target 3900 -t 6 > $D/$K-quiz-llama.txt 2>&1; tail -1 $D/$K-quiz-llama.txt;;
esac; done
