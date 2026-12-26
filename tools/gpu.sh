#!/bin/bash
# tools/gpu.sh LOGFILE VRAM_GB MINUTES exe args...   one guarded GPU job, output appended to a log with date and machine load
cd "$(dirname "$0")/.."; [ -f tmp/HALT ] && { echo "halted: $(cat tmp/HALT)"; exit 77; }; log=$1; v=$2; m=$3; shift 3; exe="./build/$1.exe"; shift
{ echo "# $(date '+%F %T') $(basename "${exe//\\//}") $*"; python coord/pc.py status | grep ACTIVE | sed 's/^/# load: /'; python coord/pc.py run --who engine --what "$(basename "$log")" --cpu ${CPU:-1} --ram ${RAM:-2} --gpu --vram $v --minutes $m --wait 5 -- "$exe" "$@"; echo "# exit $? | $(tail -1 coord/log.txt | cut -d' ' -f3-)"; } 2>&1 | tee -a "$log"
