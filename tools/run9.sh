#!/bin/bash
# tools/run9.sh LOG IDS CTX NGEN DRAFTS   guarded run of the 9B (build folder: RX_BUILD)
cd "$(dirname "$0")/.."; { echo "# $(date '+%F %T') rxrun 9B prompt=$2 ctx=$3 gen=$4 drafts=$5 build=$RX_BUILD commit $(git rev-parse --short HEAD)+ old_attention=$RX_ATTN_OLD"
RX_MTP=$([ "$5" = 0 ] || echo ${STOKER_MODELS:-models}/Qwen3.5-9B-MTP-sidecar.gguf) CPU=4 RAM=4 VRAM=9 MINUTES=5 bash tools/guarded.sh "$(basename $1)" "./$RX_BUILD/rxrun.exe" ${STOKER_MODELS:-models}/Qwen3.5-9B-Q4_K_M.gguf $3 $4 512 $5 < $2; echo "# exit $?"; } 2>&1 | tee -a $1
exit $(grep -oE "^# exit [0-9]+" $1 | tail -1 | grep -oE "[0-9]+$")
