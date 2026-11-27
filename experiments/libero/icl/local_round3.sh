#!/bin/bash
# Local round 3 (4090 laptop): random-search baseline on the four hard inits (same box, grid, K, budget and (init, rep) seeds as the VLM/CEM chains), then held-out re-eval of the new chains' best z (32 new seeds). 
# bash experiments/libero/icl/local_round3.sh   (resumable: re-run to continue)

cd "$(dirname "$0")/../../.."
export LIBERO_CONFIG_PATH=$PWD/out/config/libero MUJOCO_GL=egl
P=/home/lab/miniforge3/envs/vla-libero/bin/python
ROOTS="out/libero/smolvla/icl/hpc out/icl-local"
L=out/icl-local/logs; mkdir -p $L

for ti in "0 4" "7 6" "9 3" "4 7"; do set -- $ti
  $P -m research.optimize --repeats 5 --k 8 --budget 30 --batch-size 8 --task-id $1 --inits $2 --method random \
    --output-dir out/icl-local/t$1/random >> $L/random-t$1.log 2>&1
done
for t in 0 7 9 4; do $P -m research.heldout --task-id $t --roots $ROOTS --n 32 --batch-size 8 \
    --output-dir out/icl-heldout/t$t >> $L/heldout-t$t.log 2>&1; done
echo done
