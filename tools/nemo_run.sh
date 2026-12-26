#!/bin/bash
# tools/nemo_run.sh LOG IDS CTX NGEN [minutes]   guarded run of NemoChonk (build folder: RX_BUILD)
cd "$(dirname "$0")/.."; { echo "# $(date '+%F %T') rxrun NemoChonk IQ2_XXS prompt=$2 ctx=$3 gen=$4 build=$RX_BUILD pass=$RX_PASS kv=$RX_KV usage=$RX_EXPERT_USAGE commit $(git rev-parse --short HEAD)+"
CPU=${CPU:-6} RAM=${RAM:-14.8} VRAM=${VRAM:-11.6} MINUTES=${5:-5} WAIT=20 bash tools/guarded.sh "$(basename $1)" "./$RX_BUILD/rxrun.exe" ${STOKER_MODELS:-models}/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf $3 $4 512 0 < $2; echo "# exit $?"; } 2>&1 | tee -a $1
exit $(grep -oE "^# exit [0-9]+" $1 | tail -1 | grep -oE "[0-9]+$")
