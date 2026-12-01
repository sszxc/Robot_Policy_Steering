#!/bin/bash
# Scaled ICL round (2026-11-30): Vision only / Vision + label (VLM-PERM --feedback vision / numeric) and CEM on the
# 4 hard inits, r0-r9, budget 20. VLM jobs = one (task, 5-rep half) with both feedback arms; t7/t9 r0-r2 resume from 10.
# CEM r0-r2 = old Sol chains (bit-identical) truncated to 20; r3-r9 run here.
# On Sol from the repo root: bash experiments/libero/icl/scale_sol.sh A|B   (A: t4/t9 VLM + CEM, B: t0/t7 VLM)
R=/scratch/xzhan742/rss/smolvla/icl_vision OLD=/scratch/xzhan742/rss/smolvla/icl
declare -A INIT=([0]=4 [4]=7 [7]=6 [9]=3)
opt="python -m research.optimize --policy \$POLICY --k 8 --budget 20"
mkdir -p $R/lines
sub() { sbatch -J $1 -p public -q public -t $2 -c 12 --mem=$3 platforms/hpc/slurm/steer_lines.sbatch $4 2; }

vlm() {  # task, rep-start
  local f=$R/lines/scale-t$1-r$2.txt
  for fb in vision numeric; do
    echo "$opt --repeats 5 --rep-start $2 --batch-size 40 --method vlm --perm --task-id $1 --inits ${INIT[$1]} --feedback $fb --output-dir $R/t$1/vlm-perm-$fb"
  done > $f
  sub icl-t$1-r$2 04:30:00 160G $f
}

cem() {  # two tasks per job
  local f=$R/lines/scale-cem-t$1t$2.txt
  for t in $1 $2; do
    mkdir -p $R/t$t/cem/chains
    for r in 0 1 2; do
      c=$R/t$t/cem/chains/i${INIT[$t]}-r$r.jsonl
      [[ -e $c ]] || head -n 20 $OLD/t$t/cem/chains/i${INIT[$t]}-r$r.jsonl > $c
    done
    echo "$opt --repeats 7 --rep-start 3 --batch-size 42 --method cem --task-id $t --inits ${INIT[$t]} --output-dir $R/t$t/cem"
  done > $f
  sub icl-cem-t$1t$2 05:00:00 176G $f
}

case $1 in
  A) for t in 4 9; do vlm $t 0; vlm $t 5; done; cem 7 9; cem 0 4 ;;
  B) for t in 0 7; do vlm $t 0; vlm $t 5; done ;;
esac
