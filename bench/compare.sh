#!/bin/bash
# bench/compare.sh OUTDIR "order of configs"   configs: s0 s2 s3 (stock, drafts), o0 o3 o5 (own); every run is one guarded job
cd "$(dirname "$0")/.."; D=results/$1; mkdir -p $D; M=${USERPROFILE//\\//}/.ollama/models/blobs/sha256-df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a
S="${USERPROFILE//\\//}/.lmstudio/extensions/backends/llama.cpp-win-x86_64-vulkan-avx2-2.86.0/llama-server.exe"; G=${GEN:-256}; X=${CTX:-4096}
job(){ python coord/pc.py run --who engine --what "$1" --cpu 3 --ram 5 --gpu --vram 8 --minutes 4 --wait 20 -- python bench/compare.py "${@:2}"; }
[ -f $D/prompts.json ] || job "tokenize prompts" prepare "$S" - "$M" $D/prompts.json
for c in $2; do n=$(ls $D/$c-*.json 2>/dev/null | wc -l); o=$D/$c-$n.json; d=${c:1}
 { echo "$(date '+%F %T') $c-$n commit $(git rev-parse --short HEAD) gen $G ctx $X"; python coord/pc.py status | sed 's/^/   /'; } >> $D/log.txt
 if [ ${c:0:1} = s ]; then job "compare $c" stock "$S" - "$M" $D/prompts.json $o $d $G $X; else job "compare $c" own './build/rxrun.exe' "$M" $D/prompts.json $o $d $G $X; fi; echo "$c exit $?" | tee -a $D/log.txt; sleep 5; done
python bench/compare.py table $D/[so]*-*.json | tee $D/table.txt
