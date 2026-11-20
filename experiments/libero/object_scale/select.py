"""Sizes and second task from the z=0 pilot (held-out inits 10-39 x 2) -> "task scale" lines to run, in run order.

Retention r(s) = rate(s) / rate(1); eligible: 0.2 <= r <= 0.6. Per task up to 3 sizes: the eligible s closest to 1
below and above, then the next closest. Second task: t1 or t6 with eligible sizes and the larger mean drop 1 - r
(its s = 1 grid runs first). No lines = stop. Writes G/select.json.
python select.py G > G/select.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

G = Path(sys.argv[1])
S = (0.7, 0.8, 0.9, 1.1, 1.2, 1.3)


def rate(t, s):
    return float(np.load(G / f"pilot-t{t}-s{s:.2f}" / "results.npz")["success"].mean())


def sizes(t):
    base = rate(t, 1.0)
    r = {s: rate(t, s) / base if base else 0.0 for s in S}
    ok = sorted((s for s in S if 0.2 <= r[s] <= 0.6), key=lambda s: (abs(s - 1), s))
    first = [s for s in ok if s < 1][:1] + [s for s in ok if s > 1][:1]
    return sorted(first + [s for s in ok if s not in first][:3 - len(first)]), base, r


info = {t: sizes(t) for t in (7, 1, 6)}
second = max((t for t in (1, 6) if info[t][0]), key=lambda t: np.mean([1 - v for v in info[t][2].values()]),
             default=None)
plan = {t: info[t][0] for t in (7, second) if t is not None and info[t][0]}
for t, (sel, base, r) in info.items():
    print(f"t{t}: z=0 rate(1) {base:.3f}, retention " + " ".join(f"{s}:{v:.2f}" for s, v in r.items())
          + f" -> {sel}", file=sys.stderr)
(G / "select.json").write_text(json.dumps(dict(
    second=second, plan={str(t): v for t, v in plan.items()},
    pilot={str(t): dict(rate1=b, retention={str(s): v for s, v in r.items()}) for t, (_, b, r) in info.items()}),
    indent=1) + "\n")
lines = [(second, 1.0)] if second in plan else []
for i in range(3):
    lines += [(t, v[i]) for t, v in plan.items() if i < len(v)]
print("\n".join(f"{t} {s:.2f}" for t, s in lines))
