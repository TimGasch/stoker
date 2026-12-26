#!/bin/bash
# tools/q4_run.sh LOG PROMPT_IDS CTX NGEN BATCH DRAFTS [minutes]   guarded run of the Qwen4 model (build folder: RX_BUILD, default build_dev)
cd "$(dirname "$0")/.."; M=$(cygpath -m ~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf); B=${RX_BUILD:-build_dev}
{ echo "# $(date '+%F %T') rxrun Qwen4 IQ4_XS prompt=$2 ctx=$3 gen=$4 batch=$5 drafts=$6 commit $(git rev-parse --short HEAD)+ vram=$RX_EXPERT_VRAM usage=$RX_EXPERT_USAGE"
CPU=${CPU:-6} RAM=${RAM:-9} VRAM=${VRAM:-11.5} MINUTES=${7:-5} WAIT=${WAIT:-15} bash tools/guarded.sh "$(basename $1)" "./$B/rxrun.exe" "$M" $3 $4 $5 $6 < $2; c=$?; echo "# exit $c | $(tail -1 coord/log.txt | cut -d' ' -f3-)"; } 2>&1 | tee -a $1
exit $(grep -oE "^# exit [0-9]+" $1 | tail -1 | grep -oE "[0-9]+$")
