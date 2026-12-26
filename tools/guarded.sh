#!/bin/bash
# tools/guarded.sh "NAME" COMMAND...   One GPU job through the guard. CPU, RAM, VRAM (GB), MINUTES, WAIT (minutes) from the environment.
# Exit 77: halted, because the guard has locked the GPU (coord/GPU_LOCKED). Only the coordinator unlocks; then python tools/resume.py --yes WHO.
# Exit 76: stopped for RAM, VRAM or time; do not repeat the same job with the same settings.
cd "$(dirname "$0")/.."; if [ -f tmp/HALT ]; then echo "halted: $(cat tmp/HALT)"; exit 77; fi
W=$1; shift; o=$(mktemp); python coord/pc.py run --who engine --what "$W" --cpu ${CPU:-6} --ram ${RAM:-4} --gpu --vram ${VRAM:-9} --minutes ${MINUTES:-10} --wait ${WAIT:-30} -- "$@" 2> >(tee $o >&2); c=$?
if [ $c = 77 ] || [ -f coord/GPU_LOCKED ]; then { date '+%F %T'; echo "GPU locked by the guard after: $W"; } > tmp/HALT; echo "HALT: no more GPU jobs until the coordinator unlocks"; rm -f $o; exit 77; fi
rm -f $o; exit $c
