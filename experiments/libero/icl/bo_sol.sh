#!/bin/bash
# GP-BO baseline (2026-12-03) for the scaled ICL round: simulator score, 4 hard inits, r0-r9, budget 20, no --perm (as CEM).
# Same B per rep group as scale_sol.sh (r0-r2 24, r3-r6 32, r7-r9 24) so BO's first 5 candidates (= CEM gen 0) are bit-identical to CEM's.
# On Sol from the repo root: bash experiments/libero/icl/bo_sol.sh   (one A100 job per task, 3 rep groups side by side)
R=/scratch/xzhan742/rss/smolvla/icl_vision
declare -A INIT=([0]=4 [4]=7 [7]=6 [9]=3)
mkdir -p $R/lines
for t in 0 4 7 9; do
  f=$R/lines/bo-t$t.txt
  for g in 0:3:24 3:4:32 7:3:24; do IFS=: read s n b <<< $g
    echo "python -m research.optimize --policy \$POLICY --k 8 --budget 20 --rep-start $s --repeats $n --batch-size $b --method bo --task-id $t --inits ${INIT[$t]} --output-dir $R/t$t/bo"
  done > $f
  sbatch -J icl-bo-t$t -p public -q public -t 04:00:00 -c 12 --mem=150G platforms/hpc/slurm/steer_lines.sbatch $f 3
done
