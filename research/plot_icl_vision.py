"""Figures + tables for docs/results/smolvla_icl_vision.html: Vision only / Vision + label / CEM / BO on the 4 hard inits,
paired chains (same seeds and permutation per (task, rep)), budget 20. Old Sol VLM-PERM (legacy prompt) r0-r2 as reference.
python -m research.plot_icl_vision NEW_ROOT OLD_ROOT --out FIG_DIR [--template T --page P]
NEW_ROOT/t{T}/{vlm-perm-vision, vlm-perm-numeric, cem, bo}/chains/*.jsonl; OLD_ROOT/t{T}/vlm-perm/... (old VLM-PERM).
"""
import argparse
import base64
import html
import json
import re
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import wilcoxon

from research.plot_icl import page, save, table

B = 20  # budget
TASKS = {0: "t0 soup (init 4)", 4: "t4 ketchup (init 7)", 7: "t7 milk (init 6)", 9: "t9 orange juice (init 3)"}
ARMS = {"vision": ("Vision only", "vlm-perm-vision", "#257de0"),
        "numeric": ("Vision + label", "vlm-perm-numeric", "#f47230"),
        "cem": ("CEM", "cem", "#b07d00"),
        "bo": ("BO", "bo", "#8a4bd6")}
OLD = ("Old VLM-PERM", "vlm-perm", "#00a37a")
PAIRS = (("vision", "numeric"), ("vision", "cem"), ("numeric", "cem"), ("vision", "bo"), ("numeric", "bo"), ("cem", "bo"))


def load(root, sub):
    """{(task, rep): chain} for one arm, truncated to the budget."""
    C = {}
    for t in TASKS:
        for f in sorted((root / f"t{t}" / sub / "chains").glob("i*-r*.jsonl")):
            cands = [json.loads(l) for l in f.read_text().splitlines() if l.strip()][:B]
            if not cands:
                continue
            rate = np.array([c["rate"] for c in cands])
            solved = bool(rate.max() == 1)
            C[(t, int(f.stem.split("-r")[1]))] = dict(
                task=t, rep=int(f.stem.split("-r")[1]), name=f.stem, cands=cands, rate=rate, solved=solved,
                finished=solved or len(cands) >= B, dir=root / f"t{t}" / sub)
    return C


def hit(ch, thr=1.0):
    i = np.flatnonzero(ch["rate"] >= thr - 1e-9)
    return int(i[0]) if len(i) else None


def bsf(ch):
    b = np.maximum.accumulate(ch["rate"])
    return np.concatenate([b, np.ones(B - len(b))]) if ch["solved"] else b


def cands_to(ch, thr=1.0):
    """Candidates until thr (index of the hit); censored chains count as B (one past the last index)."""
    h = hit(ch, thr)
    return h if h is not None else B


# ---------- figures ----------

def fig_best(A, O, out):
    fig = make_subplots(rows=2, cols=2, subplot_titles=list(TASKS.values()), shared_xaxes=True, shared_yaxes=True,
                        vertical_spacing=0.1)
    for n, t in enumerate(TASKS):
        r, c = n // 2 + 1, n % 2 + 1
        for key, (name, _, col) in ARMS.items():
            chs = [ch for (tt, _), ch in sorted(A[key].items()) if tt == t]
            ys = [bsf(ch) for ch in chs]
            for ch, y in zip(chs, ys):
                fig.add_scatter(x=np.arange(len(y)), y=y, mode="lines", line=dict(color=col, width=1), opacity=0.3,
                                legendgroup=key, showlegend=False, row=r, col=c,
                                hovertemplate=f"{name} r{ch['rep']} cand %{{x}}: best %{{y:.3f}}<extra></extra>")
            if ys:
                L = min(map(len, ys))
                fig.add_scatter(x=np.arange(L), y=np.mean([y[:L] for y in ys], 0), mode="lines+markers",
                                line=dict(color=col, width=3), marker=dict(size=4), name=name, legendgroup=key,
                                showlegend=n == 0, row=r, col=c,
                                hovertemplate=f"{name} cand %{{x}}: mean best %{{y:.3f}} ({len(ys)} chains)<extra></extra>")
        ys = [bsf(ch) for (tt, _), ch in sorted(O.items()) if tt == t]
        if ys:
            L = min(map(len, ys))
            fig.add_scatter(x=np.arange(L), y=np.mean([y[:L] for y in ys], 0), mode="lines",
                            line=dict(color=OLD[2], width=2, dash="dash"), name=OLD[0] + " (r0–r2)", legendgroup="old",
                            showlegend=n == 0, row=r, col=c,
                            hovertemplate=f"{OLD[0]} cand %{{x}}: mean best %{{y:.3f}} ({len(ys)} chains)<extra></extra>")
    fig.update_xaxes(range=[-0.5, B - 0.5], dtick=2)
    fig.update_xaxes(title_text="candidates evaluated (0 = z=0)", row=2)
    fig.update_yaxes(range=[-0.03, 1.05], dtick=0.25)
    fig.update_yaxes(title_text="best success so far", col=1)
    save(fig, out, "best", title="Best-so-far success: chains (thin) and arm mean (bold)", height=640)


def fig_solved(A, out):
    cols = list(TASKS) + ["all"]
    fig = make_subplots(rows=2, cols=5, shared_yaxes=True, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[f"t{t}" if t != "all" else "pooled" for t in cols] * 2,
                        row_titles=["8/8", "≥ 6/8"])
    for row, thr in ((1, 1.0), (2, 6 / 8)):
        for c, t in enumerate(cols, 1):
            for key, (name, _, col) in ARMS.items():
                chs = [ch for (tt, _), ch in A[key].items() if t == "all" or tt == t]
                if not chs:
                    continue
                hs = [hit(ch, thr) for ch in chs]
                X = np.arange(min(B if (h is not None or ch["finished"]) else len(ch["cands"]) for ch, h in zip(chs, hs)))
                Y = [np.mean([h is not None and h <= x for h in hs]) for x in X]
                fig.add_scatter(x=X, y=Y, mode="lines", line=dict(color=col, width=2.5, shape="hv"), name=name,
                                legendgroup=key, showlegend=row == 1 and c == 1, row=row, col=c,
                                hovertemplate=f"{name} cand %{{x}}: %{{y:.2f}} of {len(chs)} chains<extra></extra>")
    fig.update_xaxes(range=[-0.5, B - 0.5], dtick=5)
    fig.update_xaxes(title_text="candidates", row=2)
    fig.update_yaxes(range=[-0.03, 1.05], dtick=0.25)
    fig.update_yaxes(title_text="fraction of chains", col=1)
    save(fig, out, "solved", title="Fraction of chains that reached 8/8 (top) or ≥6/8 (bottom) within x candidates",
         height=560)


def fig_paired(A, out):
    fig = make_subplots(rows=(len(PAIRS) + 2) // 3, cols=3, subplot_titles=[f"{ARMS[a][0]} vs {ARMS[b][0]}" for a, b in PAIRS],
                        vertical_spacing=0.14)
    rng = np.random.default_rng(0)
    sym = {0: "circle", 4: "triangle-up", 7: "diamond", 9: "square"}
    for i, (a, b) in enumerate(PAIRS):
        r, c = i // 3 + 1, i % 3 + 1
        for t in TASKS:
            keys = sorted(k for k in A[a] if k in A[b] and k[0] == t and A[a][k]["finished"] and A[b][k]["finished"])
            if not keys:
                continue
            x = np.array([cands_to(A[a][k]) for k in keys]) + rng.uniform(-0.25, 0.25, len(keys))
            y = np.array([cands_to(A[b][k]) for k in keys]) + rng.uniform(-0.25, 0.25, len(keys))
            fig.add_scatter(x=x, y=y, mode="markers", marker=dict(symbol=sym[t], size=9, color="#444", opacity=0.7),
                            name=f"t{t}", legendgroup=f"t{t}", showlegend=i == 0, row=r, col=c,
                            text=[f"t{t} r{k[1]}" for k in keys],
                            hovertemplate="%{text}: %{x:.0f} vs %{y:.0f}<extra></extra>")
        fig.add_scatter(x=[0, B], y=[0, B], mode="lines", line=dict(color="#aaa", dash="dot"), showlegend=False,
                        hoverinfo="skip", row=r, col=c)
        fig.update_xaxes(title_text=ARMS[a][0], row=r, col=c)
        fig.update_yaxes(title_text=ARMS[b][0], row=r, col=c)
    ticks = dict(range=[-0.8, B + 0.8], tickvals=[0, 5, 10, 15, B], ticktext=["0", "5", "10", "15", f"&gt;{B - 1}"])
    fig.update_xaxes(**ticks)
    fig.update_yaxes(**ticks)
    save(fig, out, "paired", title=f"Candidates until 8/8 per paired chain (same seeds and permutation); "
                                   f"&gt;{B - 1} = not solved (jittered)", height=820)


def fig_latency(A, out):
    fig = go.Figure()
    for key in ("vision", "numeric"):
        name, _, col = ARMS[key]
        for t in TASKS:
            lat = [c["latency"] for (tt, _), ch in A[key].items() if tt == t for c in ch["cands"] if "latency" in c]
            fig.add_box(y=lat, x=[f"t{t}"] * len(lat), name=name, marker_color=col, legendgroup=key,
                        showlegend=t == 0, boxpoints=False)
    fig.update_layout(boxmode="group")
    fig.update_yaxes(title_text="seconds per proposal (incl. retries)", rangemode="tozero")
    save(fig, out, "latency", title="VLM latency per proposal", height=380)


# ---------- tables ----------

def km_median(chs, thr=1.0):
    hs = [hit(ch, thr) for ch in chs]
    for x in range(B):
        if np.mean([h is not None and h <= x for h in hs]) >= 0.5:
            return str(x)
    return f"&gt;{B - 1}"


def tables(A, out):
    rows = []
    for t in list(TASKS) + ["all"]:
        for key, (name, _, _) in ARMS.items():
            chs = [ch for (tt, _), ch in sorted(A[key].items()) if (t == "all" or tt == t) and ch["finished"]]
            if not chs:
                continue
            b = np.array([bsf(ch) for ch in chs])
            n = len(chs)
            rows.append([f"t{t}" if t != "all" else "<b>pooled</b>", name, n, f"{b[:, 0].mean():.2f}",
                         f"{b[:, 4].mean():.2f}", f"{b[:, 9].mean():.2f}", f"{b[:, B - 1].mean():.2f}",
                         f"{sum((hit(ch) or B) < 10 for ch in chs)}/{n}", f"{sum(ch['solved'] for ch in chs)}/{n}",
                         km_median(chs), f"{sum(hit(ch, 6 / 8) is not None for ch in chs)}/{n}", f"{b.mean():.3f}"])
    table(out, "summary", ["task", "arm", "chains", "z=0", "best@5", "best@10", f"best@{B}", "8/8 ≤ 9",
                           f"8/8 ≤ {B - 1}", "median cands to 8/8", f"≥6/8 ≤ {B - 1}", "AUC"], rows)

    rows = []
    for a, b in PAIRS:
        for t in list(TASKS) + ["all"]:
            keys = sorted(k for k in A[a] if k in A[b] and (t == "all" or k[0] == t)
                          and A[a][k]["finished"] and A[b][k]["finished"])
            if not keys:
                continue
            ca = np.array([cands_to(A[a][k]) for k in keys]); cb = np.array([cands_to(A[b][k]) for k in keys])
            ua = np.array([bsf(A[a][k]).mean() for k in keys]); ub = np.array([bsf(A[b][k]).mean() for k in keys])
            p = wilcoxon(ua, ub).pvalue if np.any(ua != ub) else 1.0
            pc = wilcoxon(ca, cb).pvalue if np.any(ca != cb) else 1.0
            rows.append([f"{ARMS[a][0]} vs {ARMS[b][0]}", f"t{t}" if t != "all" else "<b>pooled</b>", len(keys),
                         f"{(ca < cb).sum()} / {(ca > cb).sum()} / {(ca == cb).sum()}", f"{pc:.3f}",
                         f"{ua.mean() - ub.mean():+.3f}", f"{(ua > ub).sum()} / {(ua < ub).sum()} / {(ua == ub).sum()}",
                         f"{p:.3f}"])
    table(out, "pairs", ["pair (A vs B)", "task", "pairs", "cands to 8/8: A faster / B faster / tie", "Wilcoxon p",
                         "AUC A − B", "AUC A / B / tie", "Wilcoxon p (AUC)"], rows)

    rows = []
    for key in ("vision", "numeric"):
        cs = [c for ch in A[key].values() for c in ch["cands"] if c.get("source", "") != "zero"]
        src = [c.get("source", "") for c in cs]
        bad = {"dup": 0, "clip": 0, "noparam": 0, "error": 0}
        for ch in A[key].values():
            for k, v in rejected(ch).items():
                bad[k] += v
        rows.append([ARMS[key][0], len(cs), sum(s.startswith("vlm_retry") for s in src),
                     sum(s == "fallback_random" for s in src), bad["dup"], bad["clip"], bad["noparam"], bad["error"],
                     sum(not c.get("note") for c in cs), f"{np.median([c['latency'] for c in cs]):.0f}" if cs else "–"])
    table(out, "vlm", ["arm", "proposals", "accepted on a retry", "random fallbacks", "rejected: already evaluated z",
                       "rejected: out of box, clipped onto an evaluated z", "rejected: no / bad &lt;param&gt;", "API errors", "empty notes", "median latency [s]"], rows)


def rejected(ch):
    """Rejected VLM attempts of a chain from its response logs (accepted final attempts are skipped)."""
    n = {"dup": 0, "clip": 0, "noparam": 0, "error": 0}
    for f in sorted((ch["dir"] / "vlm" / ch["name"]).glob("response_*.txt")):
        i = int(f.stem.split("_")[1])
        if i >= len(ch["cands"]):  # not evaluated (yet)
            continue
        seen = {tuple(c["z"]) for c in ch["cands"][:i]}
        parts = re.split(r"^--- retry \d+ temp [\d.]+", f.read_text(), flags=re.M)[1:]
        if ch["cands"][i]["source"].startswith("vlm"):
            parts = parts[:-1]
        for part in parts:
            if part.lstrip().startswith(": error"):
                n["error"] += 1
                continue
            m = re.findall(r"<param\b[^>]*>(.*?)</param\s*>", part.split("--- content ---")[-1], flags=re.S | re.I)
            vals = dict((int(a), float(b)) for a, b in re.findall(r"params\[(\d+)\]\s*:\s*([-+]?\d*\.?\d+)", m[-1])) if m else {}
            if len(vals) < 8:
                n["noparam"] += 1
                continue
            raw = np.array([vals[d] for d in range(8)])
            z = tuple(float(v) + 0.0 for v in np.round(np.clip(raw, -1.5, 1.5), 1))
            n[("clip" if np.abs(raw).max() > 1.5 else "dup") if z in seen else "noparam"] += 1
    return n


# ---------- what the VLM sees ----------

def b64(path, scale):
    im = cv2.imread(str(path))
    im = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()


def example(A, out, t=7, rep=0, n=3):
    """Prompt n of chain (t, rep) for both VLM arms + the 8 images Vision only got with it."""
    parts = []
    for key in ("vision", "numeric"):
        ch = A[key].get((t, rep))
        d = ch["dir"] / "vlm" / ch["name"] if ch else None
        if not d or not (d / f"prompt_{n:03d}.txt").exists():
            return print("skip example")
        txt = (d / f"prompt_{n:03d}.txt").read_text()
        hist = re.search(r"Evaluated candidates so far.*?\n(.*?)\n\nAttached", txt, flags=re.S)
        parts.append(f"<div><b>{ARMS[key][0]}</b>: history block of prompt {n}"
                     f"<pre class=\"vlm\">{html.escape(hist.group(1) if hist else txt)}</pre></div>")
    ch = A["vision"][(t, rep)]
    imgs = sorted((ch["dir"] / "vlm" / ch["name"]).glob(f"image_{n:03d}_*.jpg"), key=lambda p: int(p.stem.split("_")[-1]))
    strip = "".join(f'<img src="data:image/jpeg;base64,{b64(p, 0.5)}" alt="rollout {j}" '
                    f'style="width:12%;margin:0 .2%;vertical-align:top">' for j, p in enumerate(imgs))
    (out / "example.html").write_text(
        f'<div class="two">{"".join(parts)}</div><div>{strip}</div>'
        f"<figcaption>t{t} r{rep}, prompt for candidate {n}: the {len(imgs)} rollout images of candidate {n - 1} "
        f"(seed order, 5 frames each, third-person | wrist; half resolution) are attached in both arms.</figcaption>")
    print("fragment example")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--template", type=Path)
    p.add_argument("--page", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    A = {key: load(args.new, sub) for key, (_, sub, _) in ARMS.items()}
    O = {k: v for k, v in load(args.old, OLD[1]).items() if k[1] < 3}
    for key in A:
        print(key, {f"t{t}": sum(k[0] == t for k in A[key]) for t in TASKS},
              "unfinished", sum(not ch["finished"] for ch in A[key].values()))
    fig_best(A, O, args.out)
    fig_solved(A, args.out)
    fig_paired(A, args.out)
    fig_latency(A, args.out)
    tables(A, args.out)
    example(A, args.out)
    if args.template:
        page(args.template, args.out, args.page)


if __name__ == "__main__":
    main()
