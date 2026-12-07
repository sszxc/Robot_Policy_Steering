#!/bin/bash
# FiLM dimension ablation: ticket-search FiLM chains at d = 2, 4, 16 with the film8 defaults (d = 8 = existing film8).
# Local 4090 only (film8 ran there). Resumable. Ends by printing the LaTeX rows of tab:dim.
# bash experiments/libero/ticket/dim.sh          run, then print rows
# bash experiments/libero/ticket/dim.sh table    print rows only
cd "$(dirname "$0")/../../.."
export LIBERO_CONFIG_PATH=$PWD/out/config/libero MUJOCO_GL=egl HF_HUB_OFFLINE=1
P=/home/lab/miniforge3/envs/vla-libero/bin/python
O=out/ticket-local; mkdir -p $O/logs

if [ "${1:-}" != table ]; then
  for d in 2 4 16; do for t in 0 7 9 4 2; do
    echo "$(date '+%F %T') start t$t film$d" >> $O/logs/queue.log
    $P -m research.ticket --task-id $t --inject expert_film --dim $d --repeats 2 --batch-size 12 \
       --output-dir $O/t$t/film$d >> $O/logs/t$t-film$d.log 2>&1 || echo "  FAILED t$t film$d" >> $O/logs/queue.log
  done; done
fi

$P - $O <<'EOF'
import json, sys
from pathlib import Path
O, D, T = Path(sys.argv[1]), (2, 4, 8, 16), (0, 7, 9, 4, 2)

def rates(t, d):
    f = O / f"t{t}/film{d}/heldout.jsonl"
    return {r["key"]: r["rate"] for r in map(json.loads, f.open())} if f.exists() else {}

fmt = lambda x: "?" if x is None else f"{x:.2f}"
mean = lambda v: None if None in v else sum(v) / len(v)
zero, chains = [], {d: [] for d in D}
for t in T:
    zero.append(rates(t, 8).get("zero"))
    cells = []
    for d in D:
        c = [rates(t, d).get(k) for k in ("r0", "r1")]
        chains[d] += c
        cells.append(" / ".join(map(fmt, c)))
    print(f"        {t} & {fmt(zero[-1])} & " + " & ".join(cells) + r" \\")
print("        Mean & " + " & ".join(fmt(mean(v)) for v in [zero] + [chains[d] for d in D]) + r" \\")
EOF
