"""FiLM dimension ablation with the steer2 grid protocol (random W seed 0, alpha 0.3): per task and d, grid on inits 0-7
-> top-1 pick (select_z) -> held-out inits 10-39 x 2. d = 8 is steer2/grid-random-s0. n_z = min(d, 8) directions.
One A100 job per task: sbatch --array=0-4 platforms/hpc/slurm/steer_lines.sbatch .../lines/part%a.txt 2
python experiments/libero/dim_grid/make_lines.py B OUT_DIR
"""
import sys
from pathlib import Path

B, out = int(sys.argv[1]), Path(sys.argv[2])
R = "/scratch/xzhan742/thesis/results/smolvla/dim_grid"
run = "python -m research.run --policy $POLICY --w random --alpha 0.3 --w-seed 0"
out.mkdir(parents=True, exist_ok=True)
for i, t in enumerate((0, 7, 9, 4, 2)):
    lines = []
    for d in (16, 2, 4):  # longest first
        o = f"{R}/t{t}/d{d}"
        lines.append(f"{run} --task-id {t} --dim {d} --n-z {min(d, 8)} --scales=-2,-1,-0.5,0.5,1,2 --inits 8 "
                     f"--zero-reps 0 --batch-size {B} --videos 1 --output-dir {o}/grid"
                     f" && python -m research.select_z {o}/grid --top 1 --out {o}/sel"
                     f" && {run} --task-id {t} --dim {d} --z-file {o}/sel-val.npy --scales 1 --inits 30 --init-start 10 "
                     f"--z-reps 2 --zero-reps 0 --batch-size {B} --videos 1 --output-dir {o}/val")
    (out / f"part{i}.txt").write_text("\n".join(lines) + "\n")
print(sorted(p.name for p in out.iterdir()))
