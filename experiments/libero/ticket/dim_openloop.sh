#!/bin/bash
# Open-loop FiLM dimension ablation (no simulation): research.openloop at d = 2, 4, 8, 16 x W seeds 0-2 on the saved
# LIBERO-Object inputs of tasks 0, 7, 9, 4, 2; settings as steer/openloop-t*-random. Skips finished runs.
# bash experiments/libero/ticket/dim_openloop.sh          run, then print the LaTeX rows
# bash experiments/libero/ticket/dim_openloop.sh table    print rows only
cd "$(dirname "$0")/../../.."
export LIBERO_CONFIG_PATH=$PWD/out/config/libero MUJOCO_GL=egl HF_HUB_OFFLINE=1
P=/home/lab/miniforge3/envs/vla-libero/bin/python
O=out/libero/smolvla/dim_openloop; I=out/libero/smolvla/steer/scan; mkdir -p $O/logs

if [ "${1:-}" != table ]; then
  for d in 2 4 8 16; do for s in 0 1 2; do for t in 0 7 9 4 2; do
    r=$O/t$t-d$d-w$s; [ -f $r/openloop.npz ] && continue; rm -rf $r
    echo "$(date '+%F %T') t$t d$d w$s" >> $O/logs/queue.log
    $P -m research.openloop --task-id $t --inputs $I/t$t/inputs.pt --dim $d --alpha 0.3 --w-seed $s \
       --n-z $((d < 8 ? d : 8)) --scales 0.25,0.5,1,2,4 --fd 1.0 --noise-reps 8 --max-inputs 96 --batch-size 32 \
       --output-dir $r > $O/logs/t$t-d$d-w$s.log 2>&1 || echo "  FAILED" >> $O/logs/queue.log
  done; done; done
fi

# Per d: median change of the first action at c = 1 (normalized units) and effective rank (participation ratio of the
# singular values) of the chunk Jacobian da/dz; mean over tasks per W seed, then mean ± sd over seeds.
$P - $O <<'EOF'
import sys
from pathlib import Path
import numpy as np
O, D, S, T = Path(sys.argv[1]), (2, 4, 8, 16), (0, 1, 2), (0, 7, 9, 4, 2)

def stats(f):
    r = np.load(f)
    A, c1 = r["base"].shape[-1], list(r["scales"]).index(1.0)
    da = np.median(np.linalg.norm(r["dose"][:, :, c1, 0], axis=-1)) / np.sqrt(A)  # as plot_steer.openloop_a0
    s2 = np.linalg.svd(r["jac"].reshape(len(r["jac"]), -1, r["jac"].shape[-1]), compute_uv=False) ** 2
    return da, (s2.sum(1) ** 2 / (s2 ** 2).sum(1)).mean()

for d in D:
    v = [[stats(f) for t in T if (f := O / f"t{t}-d{d}-w{s}/openloop.npz").exists()] for s in S]
    v = np.array([np.mean(x, 0) for x in v if len(x) == len(T)])
    if len(v) == 0:
        print(f"        {d} & ? & ? \\\\"); continue
    print(f"        {d} & {v[:, 0].mean():.3f} & {v[:, 1].mean():.2f} $\\pm$ {v[:, 1].std():.2f} \\\\  % {len(v)} W seeds")
EOF
