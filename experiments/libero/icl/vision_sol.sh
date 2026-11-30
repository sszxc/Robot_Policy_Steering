#!/bin/bash
# Vision-only ICL round (2026-11-30): VLM-PERM --feedback vision vs numeric (same 8 unlabeled rollouts + free notes,
# numeric adds R). t7 i6 / t9 i3, r0-r2 = seeds and permutations of the 2026-10-06 Sol VLM-PERM / CEM chains.
# On Sol from the repo root: bash experiments/libero/icl/vision_sol.sh   (one public A100 job per task; re-run resumes)
R=/scratch/xzhan742/rss/smolvla/icl_vision
run="python -m research.optimize --policy \$POLICY --repeats 3 --k 8 --budget 10 --batch-size 24 --method vlm --perm"
mkdir -p $R/lines
for ti in "7 6" "9 3"; do
  set -- $ti
  f=$R/lines/t$1.txt
  for fb in vision numeric; do
    echo "$run --task-id $1 --inits $2 --feedback $fb --output-dir $R/t$1/vlm-perm-$fb"
  done > $f
  sbatch -J icl-vis-t$1 -p public -q public -t 01:30:00 -c 10 --mem=100G platforms/hpc/slurm/steer_lines.sbatch $f 2
done
