"""Figures + tables for docs/results/smolvla_object_scale.html: z=0 vs FiLM-z picks under a scaled target object.

G = experiments/libero/object_scale/local.sh outputs, F = film_split outputs (t7 s=1 grids and held-outs, R′ d8).
Axes use d16 split names: γ 0-3, β 8-11. Held-out = inits 10-39 × 2, paired with the pilot's z=0 at the same s.
python -m research.plot_object_scale out/libero/smolvla/object_scale out/libero/smolvla/film_split \
    --out out/object-scale-figs --template research/object_scale_report.html --page docs/results/smolvla_object_scale.html
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from scipy.stats import binomtest

from platforms.paths import output_path
from research import plot_ticket as pt
from research.plot_icl import page
from research.plot_steer2 import wilson

S = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
C = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
AXES = (0, 1, 2, 3, 8, 9, 10, 11)
NAME = {7: "t7 milk", 1: "t1 cream cheese", 6: "t6 butter"}
COL = {"zero": "#52514e", "gamma": "#2a78d6", "beta": "#eb6834", "xgamma": "#2a78d6", "xbeta": "#eb6834"}
ARM = {"zero": "z=0", "gamma": "best γ at s", "beta": "best β at s", "xgamma": "best γ at s=1", "xbeta": "best β at s=1"}
G = F = None


def done(d):
    return d is not None and (d / "results.npz").exists() and np.load(d / "results.npz")["done"].all()


def runs(d):
    """success and steps per (init, rep), ordered by init then rep."""
    r = np.load(d / "results.npz")
    o = np.lexsort((r["ep_rep"], r["ep_init"]))
    return r["success"][o], r["steps"][o], r["ep_init"][o]


def held_dir(t, s, arm):
    if arm == "zero":
        return G / f"pilot-t{t}-s{s:.2f}"
    k = arm.lstrip("x")
    if arm.startswith("x") and s != 1.0:
        return G / f"xfer-t{t}-s{s:.2f}-{k}"
    if t == 7 and s == 1.0:
        return F / ("held-t7-split-in-gamma" if k == "gamma" else "held-t7-split-beta")
    return G / f"held-t{t}-s1.00-{k}" if s == 1.0 else G / f"held-t{t}-s{s:.2f}-{k}"


def held(t, s, arm):
    d = held_dir(t, s, arm)
    return runs(d)[0] if done(d) else None


def grid(t, s):
    """{(axis, c): success over inits 0-7} incl. (axis, 0) = z=0, or None. t7 s=1 = film_split γ·x̂ + β grids."""
    ds = [F / "grid-t7-split-in", F / "grid-t7-split"] if (t == 7 and s == 1.0) else [G / f"grid-t{t}-s{s:.2f}"]
    if not all(done(d) for d in ds):
        return None
    out = {}
    for d in ds:
        r = np.load(d / "results.npz")
        D = r["Z"].shape[1]
        for k in range(len(r["Z"])):
            m = r["ep_z"] == k
            succ = r["success"][m][np.argsort(r["ep_init"][m])]
            if k == 0:
                out.update({(a, 0.0): succ for a in AXES})
                continue
            a = int(np.abs(r["Z"][k]).argmax())
            out[(a if a < D // 2 else a - D // 2 + 8, round(float(r["Z"][k][a] / D**0.5), 3))] = succ
    return out


def plan():
    """{task: sizes run, incl. 1.0} from G/select.txt (rule picks in select.json; extra lines added by hand)."""
    sel = json.loads((G / "select.json").read_text()) if (G / "select.json").exists() else {"plan": {}}
    lines = (G / "select.txt").read_text().split() if (G / "select.txt").exists() else []
    P = {}
    for t, s in zip(lines[::2], lines[1::2]):
        P.setdefault(int(t), {1.0}).add(float(s))
    return {t: sorted(v) for t, v in P.items()}, sel


def picks():
    p = G / "picks.txt"
    return {tuple(l.split()[:3]): l.split()[3] for l in p.read_text().splitlines()} if p.exists() else {}


def fig_scenes(out, tasks):
    fig = make_subplots(len(tasks), len(S), subplot_titles=[f"{NAME[t]}, s = {s}" if i == 0 else f"s = {s}"
                                                            for t in tasks for i, s in enumerate(S)],
                        horizontal_spacing=0.01, vertical_spacing=0.06)
    for r, t in enumerate(tasks):
        for c, s in enumerate(S):
            v = output_path("libero", "object_scale", "prep", f"libero_object-t{t}-s{s:.2f}", "view.npz")
            if v.exists():
                buf = io.BytesIO()
                Image.fromarray(np.load(v)["agent0"][40:200, 0:200]).save(buf, "png")
                fig.add_trace(go.Image(source="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()),
                              r + 1, c + 1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(**{**pt.LAYOUT, "height": 170 * len(tasks) + 60, "margin": dict(l=10, r=10, t=40, b=10)})
    fig.update_annotations(font_size=11)
    pt.save(fig, out, "scenes")


def fig_pilot(out, tasks, sel, P):
    fig = make_subplots(1, 2, subplot_titles=["z=0 held-out success (inits 10–39 × 2)", "retention rate(s) / rate(1)"])
    for i, t in enumerate(tasks):
        col = ["#2a78d6", "#eb6834", "#1baf7a"][i]
        xs, ys, lo, hi = [], [], [], []
        for s in S:
            h = held(t, s, "zero")
            if h is None:
                continue
            p, a, b = wilson(int(h.sum()), len(h))
            xs.append(s), ys.append(p), lo.append(p - a), hi.append(b - p)
        if not xs:
            continue
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=NAME[t], line_color=col, legendgroup=str(t),
                                 error_y=dict(type="data", array=hi, arrayminus=lo, thickness=1)), 1, 1)
        base = ys[xs.index(1.0)] if 1.0 in xs else np.nan
        fig.add_trace(go.Scatter(x=xs, y=[y / base for y in ys], mode="lines+markers", line_color=col,
                                 legendgroup=str(t), showlegend=False), 1, 2)
        rule = sel.get("plan", {}).get(str(t), [])
        for sym, ch in (("circle-open", rule), ("diamond-open", [s for s in P.get(t, []) if s != 1.0 and s not in rule])):
            ch = [s for s in ch if s in xs]
            fig.add_trace(go.Scatter(x=ch, y=[ys[xs.index(s)] / base for s in ch], mode="markers",
                                     marker=dict(symbol=sym, size=16, color=col, line_width=2),
                                     legendgroup=str(t), showlegend=False, hoverinfo="skip"), 1, 2)
    fig.add_hrect(y0=0.2, y1=0.6, fillcolor="#8a8984", opacity=0.12, line_width=0, row=1, col=2)
    fig.update_xaxes(title="object scale s", tickvals=S)
    fig.update_yaxes(range=[-0.03, 1.05], row=1, col=1)
    fig.update_layout(**{**pt.LAYOUT, "height": 400})
    pt.save(fig, out, "pilot")


def fig_grids(out, P):
    cells = [(t, s) for t, ss in P.items() for s in sorted(ss)]
    nc = max(len(ss) for ss in P.values()) if P else 1
    titles = [f"{NAME[t]}, s = {s}" for t, ss in P.items() for s in sorted(ss)]
    fig = make_subplots(len(P), nc, subplot_titles=titles + [""] * (len(P) * nc - len(titles)),
                        horizontal_spacing=0.04, vertical_spacing=0.15)
    for t_i, (t, ss) in enumerate(P.items()):
        for s_i, s in enumerate(sorted(ss)):
            g = grid(t, s)
            if g is None:
                continue
            z = [[g[(a, c)].mean() if (a, c) in g else np.nan for c in C] for a in AXES]
            fig.add_trace(go.Heatmap(z=z, x=[f"{c:+g}" for c in C], y=[("γ" if a < 8 else "β") + str(a % 8) for a in AXES],
                                     zmin=0, zmax=1, colorscale="Blues", showscale=t_i == 0 and s_i == 0,
                                     colorbar=dict(title="success", len=0.5),
                                     text=[[f"{v:.2f}" for v in row] for row in z], texttemplate="%{text}",
                                     hovertemplate="axis %{y} c %{x}: %{z:.2f}<extra></extra>"), t_i + 1, s_i + 1)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="c (z = c·√8·e_axis)")
    fig.update_layout(**{**pt.LAYOUT, "height": 330 * max(len(P), 1) + 60})
    fig.update_annotations(font_size=11)
    pt.save(fig, out, "grids")


def fig_held(out, P):
    fig = make_subplots(1, max(len(P), 1), subplot_titles=[NAME[t] for t in P])
    for i, (t, ss) in enumerate(P.items()):
        ss = sorted(ss)
        for j, arm in enumerate(ARM):
            xs, ys, lo, hi = [], [], [], []
            for s in ss:
                h = held(t, s, arm)
                if h is None:
                    continue
                p, a, b = wilson(int(h.sum()), len(h))
                xs.append(s + (j - 2) * 0.012), ys.append(p), lo.append(p - a), hi.append(b - p)
            fig.add_trace(go.Scatter(x=xs, y=ys, name=ARM[arm], legendgroup=arm, showlegend=i == 0,
                                     mode="lines+markers" if arm in ("zero", "gamma", "beta") else "markers",
                                     line=dict(color=COL[arm], dash="solid"),
                                     marker=dict(color=COL[arm], symbol="circle" if not arm.startswith("x") else "x", size=8),
                                     error_y=dict(type="data", array=hi, arrayminus=lo, thickness=1)), 1, i + 1)
        fig.update_xaxes(tickvals=ss, title="object scale s", row=1, col=i + 1)
    fig.update_yaxes(range=[-0.03, 1.05])
    fig.update_layout(**{**pt.LAYOUT, "height": 420})
    pt.save(fig, out, "held")


def fig_landscape(out, P):
    """Pearson r between the 48-cell grid success profiles of two sizes (does the best-z landscape move with s?)."""
    fig = make_subplots(1, max(len(P), 1), subplot_titles=[NAME[t] for t in P], horizontal_spacing=0.12)
    for i, (t, ss) in enumerate(P.items()):
        ss = sorted(s for s in ss if grid(t, s) is not None)
        vec = {s: np.array([grid(t, s)[(a, c)].mean() for a in AXES for c in C if c]) for s in ss}
        m = [[np.corrcoef(vec[a], vec[b])[0, 1] for b in ss] for a in ss]
        lab = [str(s) for s in ss]
        fig.add_trace(go.Heatmap(z=m, x=lab, y=lab, zmin=-1, zmax=1, colorscale="RdBu", showscale=i == 0,
                                 text=[[f"{v:.2f}" for v in row] for row in m], texttemplate="%{text}"), 1, i + 1)
        fig.update_xaxes(title="s", type="category", row=1, col=i + 1)
        fig.update_yaxes(type="category", autorange="reversed", row=1, col=i + 1)
    fig.update_layout(**{**pt.LAYOUT, "height": 380})
    pt.save(fig, out, "landscape")


def table(out, P):
    pk = picks()
    rows = []
    for t, ss in P.items():
        for s in sorted(ss):
            z = held(t, s, "zero")
            g = grid(t, s)
            row = [NAME[t], f"{s}", f"{z.mean():.2f}" if z is not None else "", f"{g[(0, 0.0)].mean():.2f}" if g else ""]
            for arm in ("gamma", "beta", "xgamma", "xbeta"):
                h = held(t, s, arm)
                key = pk.get((f"t{t}", f"s{1.0 if arm.startswith('x') else s:.2f}", arm.lstrip("x")), "")
                if h is None or z is None:
                    row.append(key)
                    continue
                w, l = int((h & ~z).sum()), int((~h & z).sum())
                p = binomtest(w, w + l).pvalue if w + l else 1.0
                row.append(f"{key} {h.mean():.2f} ({w}/{l}{', p=%.3f' % p if p < 0.05 else ''})")
            rows.append(row)
    head = ["task", "s", "z=0 held-out", "z=0 grid", "best γ at s", "best β at s", "s=1 γ at s", "s=1 β at s"]
    html = "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
    html += "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
    (out / "summary.html").write_text(html)
    for r in rows:
        print(" | ".join(r))


def main():
    global G, F
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("G", type=Path)
    parser.add_argument("F", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--page", type=Path)
    args = parser.parse_args()
    G, F = args.G, args.F
    args.out.mkdir(parents=True, exist_ok=True)
    P, sel = plan()
    fig_scenes(args.out, (7, 1, 6))
    fig_pilot(args.out, (7, 1, 6), sel, P)
    if P:
        fig_grids(args.out, P)
        fig_held(args.out, P)
        fig_landscape(args.out, P)
        table(args.out, P)
    if args.template:
        page(args.template, args.out, args.page)


if __name__ == "__main__":
    main()
