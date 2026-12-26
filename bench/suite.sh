#!/bin/bash
# bench/suite.sh OUTDIR MODEL "engines" ROUNDS [extra options for suite.py]   rotated order per round, one guarded job per run
# FIRST=n starts at round n. CPU, RAM, VRAM: what is booked. After a guard stop for heat or sensors the whole queue ends: tmp/HALT is written,
# and no script of this project starts a job while that file exists.
cd "$(dirname "$0")/.."; D=results/$1; M=$2; E=($3); N=$4; shift 4; mkdir -p $D
{ echo "# $(date '+%F %T') commit $(git rev-parse --short HEAD) model "$M" engines ${E[*]} rounds $N options $*"; python coord/pc.py status | grep -E "RAM|ACTIVE" | sed 's/^/#  /'; } | tee -a $D/log.txt
declare -A stopped
for ((r=${FIRST:-0};r<N;r++)); do for ((i=0;i<${#E[@]};i++)); do e=${E[$(( (i+r*2) % ${#E[@]} ))]}
 [ -n "${stopped[$e]}" ] && { echo "== skipped "$M" $e round $r: stopped by the guard before" >> $D/log.txt; continue; }
 echo "== $(date +%T) "$M" $e round $r" >> $D/log.txt; CPU=${CPU:-6} RAM=${RAM:-4} VRAM=${VRAM:-9} MINUTES=10 WAIT=20 bash tools/guarded.sh "suite "$M" $e" python bench/suite.py run $D "$M" $e $r "$@" >> $D/log.txt 2>&1; c=$?
 echo "== exit $c $(tail -1 coord/log.txt | grep -o 'peak.*')" >> $D/log.txt; [ $c = 77 ] && exit 77; [ $c = 76 ] && stopped[$e]=1; sleep 5; done; done
