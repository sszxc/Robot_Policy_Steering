#!/bin/bash
# Scaled ICL round (2026-11-30): Vision only / Vision + label (VLM-PERM --feedback vision / numeric) and CEM on the
# 4 hard inits, r0-r9, budget 20. Rollouts are bit-identical only at equal --batch-size, so every rep group uses the same
# B in all arms: r0-r2 B=24 (= old Sol chains: t7/t9 VLM resume from 10, CEM r0-r2 reused, cut to 20), r3-r6 B=32, r7-r9 B=24.
# On Sol from the repo root: bash experiments/libero/icl/scale_sol.sh A|B   (A: t4/t9 VLM + all CEM, B: t0/t7 VLM)
R=/scratch/xzhan742/rss/smolvla/icl_vision OLD=/scratch/xzhan742/rss/smolvla/icl
declare -A INIT=([0]=4 [4]=7 [7]=6 [9]=3)
GROUPS_VLM="0:3:24 3:4:32 7:3:24"  # rep-start:repeats:batch-size
GROUPS_CEM="3:4:32 7:3:24"
opt="python -m research.optimize --policy \$POLICY --k 8 --budget 20"
mkdir -p $R/lines
sub() { sbatch -J $1 -p public -q public -t $2 -c 12 --mem=$3 platforms/hpc/slurm/steer_lines.sbatch $4 $5; }

vlm() {  # task, feedback: one job, 3 rep groups side by side
  local f=$R/lines/scale-t$1-$2.txt
  for g in $GROUPS_VLM; do IFS=: read s n b <<< $g
    echo "$opt --rep-start $s --repeats $n --batch-size $b --method vlm --perm --task-id $1 --inits ${INIT[$1]} --feedback $2 --output-dir $R/t$1/vlm-perm-$2"
  done > $f
  sub icl-t$1-$2 05:00:00 150G $f 3
}

cem() {  # task: r0-r2 = old Sol chains cut to 20, r3-r9 here
  local f=$R/lines/scale-cem-t$1.txt
  mkdir -p $R/t$1/cem/chains
  for r in 0 1 2; do
    c=$R/t$1/cem/chains/i${INIT[$1]}-r$r.jsonl
    [[ -e $c ]] || head -n 20 $OLD/t$1/cem/chains/i${INIT[$1]}-r$r.jsonl > $c
  done
  for g in $GROUPS_CEM; do IFS=: read s n b <<< $g
    echo "$opt --rep-start $s --repeats $n --batch-size $b --method cem --task-id $1 --inits ${INIT[$1]} --output-dir $R/t$1/cem"
  done > $f
  sub icl-cem-t$1 04:00:00 100G $f 2
}

case $1 in
  A) for t in 4 9; do vlm $t vision; vlm $t numeric; done; for t in 0 4 7 9; do cem $t; done ;;
  B) for t in 0 7; do vlm $t vision; vlm $t numeric; done ;;
esac
