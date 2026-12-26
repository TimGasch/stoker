#!/bin/bash
# bench/http_compare.sh OUTDIR TEMP "s0 s2 s3 o0 o3 o5 ..."
cd "$(dirname "$0")/.."; D=results/$1; T=$2; mkdir -p $D; M=${USERPROFILE//\\//}/.ollama/models/blobs/sha256-df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a
S="${USERPROFILE//\\//}/.lmstudio/extensions/backends/llama.cpp-win-x86_64-vulkan-avx2-2.86.0/llama-server.exe"
for c in $3; do d=${c:1}; o=$D/t$T-$c-$(ls $D/t$T-$c-*.json 2>/dev/null | wc -l).json; { echo "$(date '+%F %T') $o commit $(git rev-parse --short HEAD)"; python coord/pc.py status | sed 's/^/   /'; } >> $D/log.txt
 if [ ${c:0:1} = s ]; then n="llama.cpp, $([ $d = 0 ] && echo plain || echo MTP $d)"; X=("$S" -m "$M" -ngl 99 -c 4096 -t 2 -np 1 --port 18559 --no-webui); [ $d = 0 ] || X+=(--spec-type draft-mtp --spec-draft-n-max $d); else n="Stoker, $([ $d = 0 ] && echo plain || echo MTP $d)"; X=('./build/stoker.exe' serve -m "$M" -c 4096 --port 18559 --drafts $d); fi
 python coord/pc.py run --who engine --what "http $c t$T" --cpu 3 --ram 5 --gpu --vram 8 --minutes 4 --wait 20 -- python bench/http_compare.py run "$n" $o $T 4096 256 -- "${X[@]}"; echo "$c exit $?" >> $D/log.txt; sleep 5; done
python bench/http_compare.py table $D/t*.json | tee $D/table.txt
