#!/bin/bash
# Laptop queue, object-size shift (run detached: setsid nohup bash experiments/libero/object_scale/local.sh &; re-run
# to continue). Target object scaled by s, mass kept (research/object_scale.py). 0: prepare; 1: z=0 pilot t7/t1/t6 ×
# s on held-out inits 10-39 × 2; 2: select.py picks sizes + second task; 3: per (task, s) R′ d8 split γ-on-x̂ axis grid
# ±0.5/1/2 on inits 0-7, held-out of its best γ and β pick, and the s=1 picks transferred to s (t7 s=1 = film_split).
cd "$(dirname "$0")/../../.."
export LIBERO_CONFIG_PATH=$PWD/out/config/libero MUJOCO_GL=egl HF_HUB_OFFLINE=1
P=/home/lab/miniforge3/envs/vla-libero/bin/python
E=experiments/libero/object_scale; G=out/libero/smolvla/object_scale; F=out/libero/smolvla/film_split
mkdir -p $G/logs
FILM="--inject expert_film --w split --center token --layers 7,15,23,31 --dim 8 --alpha 0.3 --batch-size 12"
HELD="--zero-reps 0 --z-reps 2 --init-start 10 --inits 30 --videos 0"
[ -f $G/axes8.npy ] || $P -c "import numpy as np; np.save('$G/axes8.npy', np.eye(8) * 8**0.5)"
log() { echo "$(date '+%F %T') $*" >> $G/logs/queue.log; }

steer() {  # name task scale args...: research.run into a fresh $G/name; DONE marks completion
  local n=$1 d=$G/$1 t=$2 s=$3; shift 3
  [ -f $d/DONE ] && return; rm -rf $d; log "start $n"
  $P -m research.run $FILM --task-id $t --object-scale $s --output-dir $d "$@" > $G/logs/$n.log 2>&1 && touch $d/DONE
  log "end $n $([ -f $d/DONE ] && echo ok || echo FAILED)"
}
pick() {  # task scale kind -> $G/pick-t$1-s$2-$3.npy, best γ or β axis of that grid (t7 s=1: film_split grids)
  local p=$G/pick-t$1-s$2-$3.npy g=$G/grid-t$1-s$2 key
  [ -f $p ] && return
  [ $1 = 7 ] && [ $2 = 1.00 ] && g=$F/grid-t7-split$([ $3 = gamma ] && echo -in)
  key=$($P experiments/libero/film_ablation/pick.py $p 8 $3 - $g 2>> $G/logs/pick.log) || { log "pick FAILED $p"; return 1; }
  echo "t$1 s$2 $3 $key" >> $G/picks.txt
}
cell() {  # task scale
  local t=$1 s=$2 k
  steer grid-t$t-s$s $t $s --z-file $G/axes8.npy --scales=-2,-1,-0.5,0.5,1,2 --inits 8
  for k in gamma beta; do pick $t $s $k && steer held-t$t-s$s-$k $t $s --z-file $G/pick-t$t-s$s-$k.npy --scales 1 $HELD; done
  [ $s = 1.00 ] && return
  for k in gamma beta; do pick $t 1.00 $k && steer xfer-t$t-s$s-$k $t $s --z-file $G/pick-t$t-s1.00-$k.npy --scales 1 $HELD; done
}

for t in 7 1 6; do
  $P -m research.object_scale --task-id $t --scales 0.7,0.8,0.9,1.0,1.1,1.2,1.3 >> $G/logs/prepare.log 2>&1
done
for s in 1.00 0.80 1.20 0.90 1.10 0.70 1.30; do for t in 7 1 6; do
  steer pilot-t$t-s$s $t $s --n-z 0 --zero-reps 2 --init-start 10 --inits 30 --videos 2
done; done
log "stage 1 done"

if [ ! -f $G/select.txt ]; then
  $P $E/select.py $G > $G/select.tmp 2>> $G/logs/select.log || { log "select FAILED"; exit 1; }
  mv $G/select.tmp $G/select.txt
fi
[ -s $G/select.txt ] || { log "stop: no size puts z=0 retention in 0.2-0.6"; exit 0; }
mapfile -t CELLS < $G/select.txt
for c in "${CELLS[@]}"; do cell $c; done
log "all done"
