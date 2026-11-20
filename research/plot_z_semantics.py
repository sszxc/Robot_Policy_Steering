"""Figures for docs/results/smolvla_z_semantics.html: what each FiLM-z axis does to the behaviour (R′ d8, object t0/t7).

Closed loop: per-episode event metrics (first close = finger width drop), paired with z=0 of the same init; slope over
c ∈ ±0.5, ±1 per init, mean ± SE over the 8 inits; noise σ = z=0 reps 1-7 vs rep 0 (film_split zero-t*). Open loop:
∂a0/∂z (executed action, n_action_steps = 1) from film_split openloop-t*-split-in, split by gripper open / closed.
Scenes: python -m research.scene --suite libero_object --task-id T --inits 40 --out S/scene-tT.json
python -m research.plot_z_semantics out/libero/smolvla/film_split out/libero/smolvla/object_scale out/libero/smolvla/semantic \
    --out out/z-semantics-figs --template research/z_semantics_report.html --page docs/results/smolvla_z_semantics.html
"""
import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from huggingface_hub import hf_hub_download
from plotly.subplots import make_subplots
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation
from scipy.stats import t as tdist

from research import plot_ticket as pt
from research.plot_icl import page

TASKS = {0: "t0 alphabet soup", 7: "t7 milk"}
AXES = ("γ0", "γ1", "γ2", "γ3", "β0", "β1", "β2", "β3")  # d8 z index; d16 names a00-a03, a08-a11
C = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
C_FIT = (-1.0, -0.5, 0.5, 1.0)
DROP, EMPTY, OPEN = 0.006, 0.01, 0.07  # finger width [m]: drop from start = closing; < EMPTY = empty; > OPEN = open
METRICS = {"t_grasp": ("first close time", "steps"), "gx": ("grasp x − object", "cm"), "gy": ("grasp y − object", "cm"),
           "gz": ("grasp z − object", "cm"), "yaw": ("wrist yaw at close", "deg"), "speed": ("approach speed", "cm/step"),
           "empty": ("first close empty", ""), "attempts": ("close attempts", ""), "lift": ("rise after close", "cm"),
           "success": ("success", "")}
CH = ("dx", "dy", "dz", "rx", "ry", "rz", "grip")
CH_UNIT = ("cm/step",) * 3 + ("act",) * 4
SLOT = ("#2a78d6", "#eb6834", "#1baf7a")  # categorical slots 1-3
GB = {"γ": "#2a78d6", "β": "#eb6834"}
INK2 = "#52514e"
DIV = [[0, "#1c5cab"], [0.25, "#6da7ec"], [0.5, "#f0efec"], [0.75, "#f09a99"], [1, "#b8302f"]]
POLICY = "HuggingFaceVLA/smolvla_libero"


def ep_metrics(state, steps, success, obj):
    s = state[:int(steps)].astype(float)
    w = s[:, 6] - s[:, 7]
    below = w < w[0] - DROP
    on = np.flatnonzero(below[1:] & ~below[:-1]) + 1
    m = dict.fromkeys(METRICS, np.nan)
    m["attempts"], m["success"] = len(on), float(success)
    if len(on):
        t = on[0]
        g = 100 * (s[t, :3] - obj)
        R = Rotation.from_rotvec(s[t, 3:6]).as_matrix()
        m.update(t_grasp=t, gx=g[0], gy=g[1], gz=g[2], yaw=np.degrees(np.arctan2(R[1, 0], R[0, 0])),
                 speed=100 * np.linalg.norm(np.diff(s[:t + 1, :3], axis=0), axis=1).mean(),
                 empty=float(w[t:t + 20].min() < EMPTY), lift=100 * (s[t:t + 60, 2].max() - s[t, 2]))
    return m


def run(d, scene, keep=None):
    """Episodes of one research.run output as arrays: axis (−1 = z=0), c, init, rep, state, steps, action, metrics."""
    r = np.load(d / "results.npz")
    D, o = r["Z"].shape[1], scene["objects"][0]
    rows = []
    for i in np.flatnonzero(r["done"]):
        z = r["Z"][r["ep_z"][i]]
        k = int(np.abs(z).argmax())
        c = round(float(z[k]) / D**0.5, 3)
        k = -1 if c == 0 else k
        if keep is not None and k not in keep:
            continue
        sc = scene["inits"][str(int(r["ep_init"][i]))]
        rows.append(dict(axis=k, c=c, init=int(r["ep_init"][i]), rep=int(r["ep_rep"][i]), state=r["state"][i],
                         steps=r["steps"][i], action=r["action"][i],
                         **ep_metrics(r["state"][i], r["steps"][i], r["success"][i], np.array(sc[o]))))
    return {k: np.array([x[k] for x in rows]) for k in rows[0]}


def cat(*E):
    return {k: np.concatenate([e[k] for e in E]) for k in E[0]}


def sub(E, m):
    return {k: v[m] for k, v in E.items()}


def delta(E, Z0, name):
    """E[name] minus z=0 of the same (init, rep), or of (init, rep 0) when Z0 has no such rep."""
    ref = {(i, r): v for i, r, v in zip(Z0["init"], Z0["rep"], Z0[name])}
    d = np.array([v - ref.get((i, r), ref[i, 0]) for i, r, v in zip(E["init"], E["rep"], E[name])], float)
    return (d + 180) % 360 - 180 if name == "yaw" else d


def slope(E, D, k):
    """Per-init LS slope of D on c through 0 (c ∈ C_FIT, axis k); mean, SE, p (t over inits), n inits."""
    b = []
    for r in np.unique(E["init"]):
        m = (E["axis"] == k) & (E["init"] == r) & np.isin(E["c"], C_FIT) & ~np.isnan(D)
        if m.sum() >= 2:
            b.append((E["c"][m] * D[m]).sum() / (E["c"][m] ** 2).sum())
    n = len(b)
    if n < 3:
        return np.nan, np.nan, np.nan, n
    mu, se = np.mean(b), np.std(b, ddof=1) / np.sqrt(n)
    return mu, se, (2 * tdist.sf(abs(mu / se), n - 1) if se > 0 else (1.0 if mu == 0 else 0.0)), n


def load_task(F, S, t):
    scene = json.loads((S / f"scene-t{t}.json").read_text())
    E = cat(run(F / f"grid-t{t}-split-in", scene, keep={-1, 0, 1, 2, 3}), run(F / f"grid-t{t}-split", scene, keep={4, 5, 6, 7}))
    Z0 = sub(E, E["axis"] == -1)
    N = run(F / f"zero-t{t}", scene)
    N0 = sub(N, N["rep"] == 0)
    N1 = sub(N, N["rep"] > 0)
    sigma = {n: float(np.sqrt(np.nanmean(delta(N1, N0, n) ** 2))) for n in METRICS}
    J = {}  # (metric, axis) -> (slope, se, p, n)
    for n in METRICS:
        D = delta(E, Z0, n)
        for k in range(8):
            J[n, k] = slope(E, D, k)
    z0 = {n: round(float(np.nanmean(N[n])), 3) for n in ("gx", "gy", "gz", "empty", "success")}  # z=0, 8 inits × 8 reps
    return dict(scene=scene, E=E, Z0=Z0, sigma=sigma, J=J, z0=z0)


def eef_map(T):
    """3×3 W with Δeef[m] ≈ action[:3] @ W, fit on the z=0 grid episodes."""
    X, Y = [], []
    for d in T.values():
        for s, a, n in zip(d["Z0"]["state"], d["Z0"]["action"], d["Z0"]["steps"]):
            X.append(a[:n - 1, :3])
            Y.append(s[1:n, :3] - s[:n - 1, :3])
    return np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)[0]


def openloop(F, t, W, st):
    """Executed-action sensitivity per unit c: {phase: (mean [7, 8], consistency |mean|/RMS, noise sd [7])}, n per phase."""
    run_dir = F / f"openloop-t{t}-split-in"
    d = np.load(run_dir / "openloop.npz")
    cfg = json.loads((run_dir / "provenance.json").read_text())["config"]
    bank = torch.load(cfg["inputs"])
    N = d["jac"].shape[0]
    idx = np.random.default_rng(0).choice(len(bank["task"]), N, replace=False)  # same draw as openloop.py
    x = bank["observation.state"][idx].numpy() * st["observation.state.std"] + st["observation.state.mean"]
    is_open = (x[:, 6] - x[:, 7]) > OPEN

    sd = st["action.std"]
    J = d["jac"][:, 0] * np.sqrt(8) * sd[:, None]  # [N, 7, 8] env units per unit c (z = c·√8·e_k)
    J = np.concatenate([100 * np.einsum("nak,ab->nbk", J[:, :3], W), J[:, 3:]], 1)  # xyz -> cm/step
    A = d["noise_a"][:, :, 0] * sd  # [N, R, 7] executed action, flow-noise resamples at z=0
    noise = np.concatenate([100 * np.einsum("nra,ab->nrb", A[..., :3], W), A[..., 3:]], -1).std(1)  # [N, 7]
    out = {}
    for ph, m in (("gripper open", is_open), ("gripper closed", ~is_open)):
        mu = J[m].mean(0)
        out[ph] = (mu, np.abs(mu) / np.sqrt((J[m] ** 2).mean(0)), noise[m].mean(0), int(m.sum()))
    return out


def stats():
    f = hf_hub_download(POLICY, "policy_postprocessor_step_1_unnormalizer_processor.safetensors", local_files_only=True)
    return {k: v.numpy().astype(float) for k, v in load_file(f).items()}


def layout(fig, **kw):
    fig.update_layout(**{**pt.LAYOUT, **kw})


def fig_closed(T, out):
    names = list(METRICS)
    fig = make_subplots(1, len(T), subplot_titles=[TASKS[t] for t in T], horizontal_spacing=0.12)
    for col, (t, d) in enumerate(T.items(), 1):
        Z, txt, hov = np.full((len(names), 8), np.nan), [], []
        for i, n in enumerate(names):
            row_t, row_h = [], []
            for k in range(8):
                mu, se, p, nn = d["J"][n, k]
                Z[i, k] = mu / d["sigma"][n] if d["sigma"][n] > 0 else np.nan
                row_t.append("●" if p < 0.01 else ("·" if p < 0.05 else ""))
                row_h.append(f"{METRICS[n][0]}, {AXES[k]}<br>{mu:+.3g} ± {se:.2g} {METRICS[n][1]} per unit c"
                             f"<br>{Z[i, k]:+.2f} σ_noise / c, p = {p:.3g}, {nn} inits")
            txt.append(row_t)
            hov.append(row_h)
        fig.add_trace(go.Heatmap(z=Z, x=list(AXES), y=[METRICS[n][0] for n in names], text=txt, texttemplate="%{text}",
                                 customdata=hov, hovertemplate="%{customdata}<extra></extra>", colorscale=DIV, zmid=0,
                                 zmin=-3, zmax=3, xgap=2, ygap=2, showscale=col == 1,
                                 colorbar=dict(title="σ / c", len=0.9)), 1, col)
        fig.update_yaxes(autorange="reversed", row=1, col=col, showticklabels=col == 1)
    layout(fig, height=520, margin=dict(l=150, r=40, t=50, b=40))
    pt.save(fig, out, "closed")


def fig_open(OL, out):
    phases = list(next(iter(OL.values())))
    titles = [f"{TASKS[t]} · {ph} (n = {OL[t][ph][3]})" for t in OL for ph in phases]
    fig = make_subplots(len(OL), len(phases), subplot_titles=titles, vertical_spacing=0.14, horizontal_spacing=0.08)
    for r, t in enumerate(OL, 1):
        for c, ph in enumerate(phases, 1):
            mu, cons, sd, _ = OL[t][ph]
            Z = mu / sd[:, None]
            hov = [[f"{CH[a]}, {AXES[k]}<br>{mu[a, k]:+.3g} {CH_UNIT[a]} per unit c<br>{Z[a, k]:+.2f} σ_noise / c, "
                    f"sign consistency {cons[a, k]:.2f}" for k in range(8)] for a in range(7)]
            fig.add_trace(go.Heatmap(z=Z, x=list(AXES), y=list(CH), customdata=hov, hovertemplate="%{customdata}<extra></extra>",
                                     text=[[f"{v:.1f}" for v in row] for row in cons], texttemplate="%{text}",
                                     colorscale=DIV, zmid=0, zmin=-1.5, zmax=1.5, xgap=2, ygap=2,
                                     showscale=(r, c) == (1, 1), colorbar=dict(title="σ / c", len=0.9)), r, c)
            fig.update_yaxes(autorange="reversed", row=r, col=c)
    layout(fig, height=620, margin=dict(l=60, r=40, t=60, b=40))
    pt.save(fig, out, "open")


def fig_ol_cl(T, OL, out):
    fig = make_subplots(1, len(T), subplot_titles=[TASKS[t] for t in T], horizontal_spacing=0.1)
    rs = {}
    for col, t in enumerate(T, 1):
        mu = OL[t]["gripper open"][0]
        xs, ys = [], []
        for a, (n, lab) in enumerate((("gx", "x"), ("gy", "y"), ("gz", "z"))):
            J = np.array([T[t]["J"][n, k] for k in range(8)])
            xs += list(mu[a])
            ys += list(J[:, 0])
            fig.add_trace(go.Scatter(x=mu[a], y=J[:, 0], error_y=dict(array=J[:, 1], thickness=1, width=0), mode="markers",
                                     marker=dict(size=10, color=SLOT[a], line=dict(width=2, color="#fcfcfb")),
                                     name=lab, legendgroup=lab, showlegend=col == 1, text=list(AXES),
                                     hovertemplate=f"{lab}, %{{text}}: push %{{x:.3f}} cm/step, grasp shift %{{y:.2f}} cm"
                                                   " per unit c<extra></extra>"), 1, col)
        xs, ys = np.array(xs), np.array(ys)
        ok = ~np.isnan(ys)
        g = float(xs[ok] @ ys[ok] / (xs[ok] @ xs[ok]))  # shift ≈ g · push: g = steps the push integrates over
        rs[t] = (float(np.corrcoef(xs[ok], ys[ok])[0, 1]), g)
        e = np.abs(xs).max() * 1.1
        fig.add_trace(go.Scatter(x=[-e, e], y=[-g * e, g * e], mode="lines", line=dict(color=INK2, width=1, dash="dot"),
                                 name="shift = g · push", legendgroup="g", showlegend=col == 1, hoverinfo="skip"), 1, col)
        fig.add_hline(0, line=dict(color="#e1e0d9", width=1), row=1, col=col)
        fig.add_vline(0, line=dict(color="#e1e0d9", width=1), row=1, col=col)
        fig.layout.annotations[col - 1].text += f" (r = {rs[t][0]:.2f}, g = {g:.0f} steps)"
        fig.update_xaxes(title_text="open-loop push, gripper open (cm/step per unit c)", row=1, col=col)
    fig.update_yaxes(title_text="closed-loop grasp shift (cm per unit c)", row=1, col=1)
    layout(fig, height=420)
    pt.save(fig, out, "ol_cl")
    return rs


def top_pairs(T, n=6, per_axis=2):
    """Distinct (metric, axis), success excluded, ranked by max over tasks of |standardized slope| with p < 0.01."""
    best = {}
    for d in T.values():
        for (m, k), (mu, se, p, _) in d["J"].items():
            if p < 0.01 and m != "success" and d["sigma"][m] > 0:
                best[m, k] = max(best.get((m, k), 0), abs(mu / d["sigma"][m]))
    out, used = [], {}
    for (m, k), _ in sorted(best.items(), key=lambda x: -x[1]):
        if used.get(k, 0) < per_axis and len(out) < n:
            out.append((m, k))
            used[k] = used.get(k, 0) + 1
    return out


def fig_dose(T, out):
    pairs = top_pairs(T)
    fig = make_subplots(2, 3, subplot_titles=[f"{AXES[k]} → {METRICS[m][0]}" for m, k in pairs],
                        vertical_spacing=0.2, horizontal_spacing=0.08)
    band = 1.96 / np.sqrt(8)
    for i, (m, k) in enumerate(pairs):
        r, c = i // 3 + 1, i % 3 + 1
        fig.add_trace(go.Scatter(x=[-2, 2, 2, -2, -2], y=[-band, -band, band, band, -band], fill="toself", mode="lines",
                                 fillcolor="rgba(82,81,78,0.12)", line=dict(width=0), hoverinfo="skip",
                                 name="z=0 reruns (95%, 8 inits)", legendgroup="n", showlegend=i == 0), r, c)
        for j, (t, d) in enumerate(T.items()):
            E, D, sg = d["E"], delta(d["E"], d["Z0"], m), d["sigma"][m]
            xs, ys, se, raw = [0.0], [0.0], [0.0], [0.0]
            for x in C:
                v = D[(E["axis"] == k) & (E["c"] == x) & ~np.isnan(D)]
                xs.append(x)
                raw.append(v.mean() if len(v) else np.nan)
                ys.append(raw[-1] / sg)
                se.append(v.std(ddof=1) / np.sqrt(len(v)) / sg if len(v) > 1 else np.nan)
            o = np.argsort(xs)
            fig.add_trace(go.Scatter(x=np.array(xs)[o], y=np.array(ys)[o], customdata=np.array(raw)[o],
                                     error_y=dict(array=np.array(se)[o], thickness=1, width=0), mode="lines+markers",
                                     line=dict(width=2, color=SLOT[j]), marker=dict(size=8, color=SLOT[j]),
                                     name=TASKS[t], legendgroup=str(t), showlegend=i == 0,
                                     hovertemplate=f"{TASKS[t]}, c = %{{x}}: Δ %{{customdata:.2f}} {METRICS[m][1]}"
                                                   " (%{y:.2f} σ)<extra></extra>"), r, c)
        fig.update_xaxes(title_text="c", row=r, col=c)
        if c == 1:
            fig.update_yaxes(title_text="Δ vs z=0 (σ)", row=r, col=c)
    layout(fig, height=620)
    pt.save(fig, out, "dose")
    return pairs


def fig_paths(T, out):
    """3D eef paths of one init along the axis with the largest standardized grasp-position shift, c = −2 … 2."""
    specs = [[{"type": "scene"}] * len(T)]
    picks = {}
    for t, d in T.items():
        g = [np.linalg.norm([d["J"][n, k][0] / d["sigma"][n] for n in ("gx", "gy", "gz")]) for k in range(8)]
        k = int(np.nanargmax(g))
        E = d["E"]
        inits = [r for r in np.unique(E["init"]) if not np.isnan(E["t_grasp"][(E["axis"] == k) & (E["init"] == r)]).any()
                 and not np.isnan(d["Z0"]["t_grasp"][d["Z0"]["init"] == r]).any()]
        picks[t] = (k, int(inits[0]) if inits else int(E["init"][0]))
    fig = make_subplots(1, len(T), specs=specs,
                        subplot_titles=[f"{TASKS[t]} · {AXES[k]}, init {r}" for t, (k, r) in picks.items()])
    cols = {-2.0: "#1c5cab", -1.0: "#5598e7", -0.5: "#9ec5f4", 0.0: INK2, 0.5: "#f3b3b2", 1.0: "#e34948", 2.0: "#9e2a2a"}
    for col, (t, (k, r)) in enumerate(picks.items(), 1):
        d, E = T[t], T[t]["E"]
        sc = d["scene"]["inits"][str(r)]
        for c in sorted(cols):
            m = (E["init"] == r) & ((E["axis"] == k) & (E["c"] == c) if c else (E["axis"] == -1))
            if not m.any():
                continue
            i = np.flatnonzero(m)[0]
            p = 100 * E["state"][i, :E["steps"][i], :3]
            ok = "success" if E["success"][i] else "fail"
            fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines", line=dict(width=4, color=cols[c]),
                                       name=f"c = {c:+.1f}" if c else "z = 0", legendgroup=str(c), showlegend=col == 1,
                                       hovertemplate=f"c = {c:+.1f} ({ok})<br>%{{x:.1f}}, %{{y:.1f}}, %{{z:.1f}} cm<extra></extra>"),
                          1, col)
            if not np.isnan(E["t_grasp"][i]):
                q = p[int(E["t_grasp"][i])]
                fig.add_trace(go.Scatter3d(x=[q[0]], y=[q[1]], z=[q[2]], mode="markers", showlegend=False, legendgroup=str(c),
                                           marker=dict(size=5, color=cols[c], symbol="diamond"),
                                           hovertemplate=f"first close, c = {c:+.1f}<extra></extra>"), 1, col)
        for name, sym in zip(d["scene"]["objects"], ("circle", "square")):
            q = 100 * np.array(sc[name])
            fig.add_trace(go.Scatter3d(x=[q[0]], y=[q[1]], z=[q[2]], mode="markers+text", text=[name.rsplit("_", 1)[0]],
                                       marker=dict(size=6, color="#0b0b0b", symbol=sym), showlegend=False,
                                       hovertemplate=f"{name} start<extra></extra>"), 1, col)
    for i in range(1, len(T) + 1):
        fig.layout[f"scene{i if i > 1 else ''}"].update(xaxis_title="x (cm)", yaxis_title="y (cm)", zaxis_title="z (cm)",
                                                         aspectmode="data")
    layout(fig, height=560, margin=dict(l=10, r=10, t=50, b=10))
    pt.save(fig, out, "paths")
    return picks


def fig_cross(T, OL, out):
    """cos(t0, t7) per axis of the standardized closed-loop column and of the open-loop (gripper open) column."""
    t0, t7 = list(T)
    cl, ol = [], []
    for k in range(8):
        a = np.array([T[t0]["J"][n, k][0] / T[t0]["sigma"][n] for n in METRICS])
        b = np.array([T[t7]["J"][n, k][0] / T[t7]["sigma"][n] for n in METRICS])
        ok = ~(np.isnan(a) | np.isnan(b))
        cl.append(float(a[ok] @ b[ok] / np.linalg.norm(a[ok]) / np.linalg.norm(b[ok])))
        u, v = (OL[t]["gripper open"][0][:, k] / OL[t]["gripper open"][2] for t in (t0, t7))
        ol.append(float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
    fig = go.Figure()
    for name, y, col in (("open loop (7 action channels)", ol, SLOT[0]), ("closed loop (10 metrics)", cl, SLOT[1])):
        fig.add_trace(go.Bar(x=list(AXES), y=y, name=name, marker=dict(color=col, cornerradius=4),
                             hovertemplate=f"{name}, %{{x}}: cos %{{y:.2f}}<extra></extra>"))
    fig.add_hline(0, line=dict(color=INK2, width=1))
    layout(fig, height=360, barmode="group", bargap=0.3, bargroupgap=0.08, yaxis=dict(title="cos(t0, t7)", range=[-1, 1]))
    pt.save(fig, out, "cross")
    return cl, ol


def fig_held(T, F, O, S, out):
    """t7 held-out picks: paired Δ vs z=0 at the same s (inits 10-39 × 2), standardized by the s = 1 noise σ."""
    scene, d7 = json.loads((S / "scene-t7.json").read_text()), T[7]
    runs = [("s = 1.0", F / "held-t7-split-in-gamma", O / "pilot-t7-s1.00"), ("s = 1.0", F / "held-t7-split-beta", O / "pilot-t7-s1.00"),
            ("s = 1.1", O / "held-t7-s1.10-gamma", O / "pilot-t7-s1.10"), ("s = 1.1", O / "held-t7-s1.10-beta", O / "pilot-t7-s1.10")]
    names = list(METRICS)
    fig, rows = go.Figure(), {}
    for j, (s, hd, zd) in enumerate(runs):
        H, Z0 = run(hd, scene), run(zd, scene)
        k, c = int(H["axis"][0]), float(H["c"][0])
        lab = f"{s} · {AXES[k]} c {c:+.1f}"
        col, sym = GB[AXES[k][0]], ("circle" if s == "s = 1.0" else "circle-open")
        x, lo, hi, txt = [], [], [], []
        for n in names:
            D = delta(H, Z0, n)
            D = D[~np.isnan(D)]
            mu = D.mean() if len(D) else np.nan
            h = tdist.ppf(0.975, len(D) - 1) * D.std(ddof=1) / np.sqrt(len(D)) if len(D) > 2 else np.nan
            sg = d7["sigma"][n]
            x.append(mu / sg)
            lo.append(h / sg)
            txt.append(f"{METRICS[n][0]}: {mu:+.3g} ± {h:.2g} {METRICS[n][1]} (n = {len(D)})")
            rows.setdefault(lab, {})[n] = (mu, h, len(D))
        y = np.arange(len(names)) + (j - 1.5) * 0.17
        fig.add_trace(go.Scatter(x=x, y=y, error_x=dict(array=lo, thickness=1.5, width=0), mode="markers", name=lab,
                                 marker=dict(size=9, color=col, symbol=sym, line=dict(width=2, color=col)), text=txt,
                                 hovertemplate=f"{lab}<br>%{{text}}<extra></extra>"))
        if s == "s = 1.0":
            p = [c * d7["J"][n, k][0] / d7["sigma"][n] for n in names]
            fig.add_trace(go.Scatter(x=p, y=y, mode="markers", name=f"grid slope × c, {AXES[k]}",
                                     marker=dict(size=10, symbol="diamond-open", color=col, line=dict(width=1.5)),
                                     hovertemplate=f"grid prediction {AXES[k]} c {c:+.1f}: %{{x:.2f}} σ<extra></extra>"))
    fig.add_vline(0, line=dict(color=INK2, width=1))
    layout(fig, height=560, margin=dict(l=150, r=20, t=30, b=50),
           yaxis=dict(tickvals=list(range(len(names))), ticktext=[METRICS[n][0] for n in names], autorange="reversed"),
           xaxis=dict(title="paired Δ vs z=0, in z=0 noise σ (95% CI)"), legend=dict(orientation="h", y=-0.12))
    pt.save(fig, out, "held")
    return rows


def table_dict(T, out):
    """Per axis × task: metrics with p < 0.01, largest |σ| first, as slope per unit c."""
    def cell(d, k):
        hits = sorted(((abs(mu / d["sigma"][n]), n, mu) for (n, kk), (mu, se, p, _) in d["J"].items()
                       if kk == k and p < 0.01 and d["sigma"][n] > 0), reverse=True)
        return "; ".join(f"{METRICS[n][0]} {mu:+.2g} {METRICS[n][1]}".rstrip().replace("-", "−") for _, n, mu in hits) or "—"
    head = "".join(f"<th>{TASKS[t]}</th>" for t in T)
    rows = "".join(f"<tr><td>{AXES[k]}</td>" + "".join(f"<td>{cell(d, k)}</td>" for d in T.values()) + "</tr>" for k in range(8))
    (out / "dict.html").write_text(f"<table><tr><th>axis</th>{head}</tr>{rows}</table>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("film_split", type=Path)
    parser.add_argument("object_scale", type=Path)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--page", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    F, O, S = args.film_split, args.object_scale, args.scenes
    T = {t: load_task(F, S, t) for t in TASKS}
    W = eef_map(T)
    st = stats()
    OL = {t: openloop(F, t, W, st) for t in TASKS}
    rep = {"eef_cm_per_action": np.round(100 * np.diag(W), 3).tolist()}
    for t, d in T.items():
        P = np.array([d["J"][n, k][2] for n in METRICS for k in range(8)])
        Zs = np.array([[d["J"][n, k][0] / d["sigma"][n] for k in range(8)] for n in METRICS])
        Zs = Zs[~np.isnan(Zs).any(1)]
        sv = np.linalg.svd(Zs, compute_uv=False)
        rep[f"t{t}"] = {"sigma": {n: round(v, 3) for n, v in d["sigma"].items()},
                        "sig01": int((P < 0.01).sum()), "sig05": int((P < 0.05).sum()), "tests": int((~np.isnan(P)).sum()),
                        "eff_rank": round(float(sv.sum() ** 2 / (sv ** 2).sum()), 2), "sv": np.round(sv, 2).tolist(),
                        "z0": d["z0"],
                        "open": {ph: {"n": v[3], "mean_consistency": round(float(v[1].mean()), 2)} for ph, v in OL[t].items()}}
    fig_closed(T, args.out)
    fig_open(OL, args.out)
    rep["ol_cl_r"] = fig_ol_cl(T, OL, args.out)
    rep["dose"] = [(m, AXES[k]) for m, k in fig_dose(T, args.out)]
    rep["paths"] = {t: (AXES[k], r) for t, (k, r) in fig_paths(T, args.out).items()}
    rep["cross_cl"], rep["cross_ol"] = fig_cross(T, OL, args.out)
    rep["held"] = fig_held(T, F, O, S, args.out)
    table_dict(T, args.out)
    (args.out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
    if args.template and args.page:
        page(args.template, args.out, args.page)


if __name__ == "__main__":
    main()
