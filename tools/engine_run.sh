#!/bin/bash
# tools/engine_run.sh LOG PROMPT_IDS CTX NGEN BATCH DRAFTS [minutes]   guarded run of rxrun on the local 9B model
cd "$(dirname "$0")/.."; [ -f tmp/HALT ] && { echo "halted: $(cat tmp/HALT)"; exit 77; }; M=${USERPROFILE//\\//}/.ollama/models/blobs/sha256-df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a
{ echo "# $(date '+%F %T') rxrun 9B prompt=$2 ctx=$3 gen=$4 batch=$5 drafts=$6 commit $(git rev-parse --short HEAD)+"; python coord/pc.py status | grep ACTIVE | sed 's/^/# load: /'
python coord/pc.py run --who engine --what "$(basename $1)" --cpu 2 --ram 5 --gpu --vram 7.5 --minutes ${7:-2} --wait 5 -- './build/rxrun.exe' "$M" $3 $4 $5 $6 < $2; echo "# exit $? | $(tail -1 coord/log.txt | cut -d' ' -f3-)"; } 2>&1 | tee -a $1
