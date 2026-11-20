"""Uniformly scaled target object of a LIBERO task (geometry only, mass kept): `research.run --object-scale S`.

prepare: out/libero/object_scale/prep/<suite>-t<id>-s<S>/ = assets/ (target HOPE XML scaled about its body origin,
other HOPE objects symlinked), inits.npy (target z shifted so its lowest collision point stays put), check.json, view.npz.
activate patches LIBERO to use them; workers get it via forkserver preload of this module + the RPS_OBJECT_SCALE env var.
python -m research.object_scale --task-id 7 --scales 0.7,1.0,1.3
"""
import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from platforms.paths import output_path

ENV = "RPS_OBJECT_SCALE"
HOPE = "stable_hope_objects"


def prep_dir(suite, task_id, s):
    return output_path("libero", "object_scale", "prep", f"{suite}-t{task_id}-s{s:.2f}")


def _mul(v, s):
    return " ".join(repr(float(x) * s) for x in v.split())


def scale_xml(src, dst, s):
    """Scale every length of a HOPE object XML by s about the body origin; density / s³ keeps the mass."""
    root = ET.parse(src).getroot()
    for n in root.iter():
        assert not {"fromto", "mass", "zaxis"} & set(n.keys()) and n.tag != "inertial", f"unhandled {n.tag} in {src}"
        if "file" in n.attrib:
            n.set("file", str(src.parent / n.get("file")))
        if n.tag == "mesh":
            n.set("scale", _mul(n.get("scale", "1 1 1"), s))
        if n.tag in ("geom", "site", "body") and "pos" in n.attrib:
            n.set("pos", _mul(n.get("pos"), s))
        if n.tag in ("geom", "site") and "size" in n.attrib:
            n.set("size", _mul(n.get("size"), s))
        if n.tag == "geom" and "density" in n.attrib:
            n.set("density", repr(float(n.get("density")) / s**3))
    ET.ElementTree(root).write(dst)


def _task(suite, task_id):
    from libero.libero import benchmark, get_libero_path
    task = benchmark.get_benchmark_dict()[suite]().tasks[task_id]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    text = bddl.read_text()
    name = re.search(r"\(:obj_of_interest\s+(\S+)", text)[1]
    category = re.search(rf"\b{name} - (\w+)", text)[1]
    return bddl, name, category


def activate(d):
    """Point LIBERO's HOPE assets and (if prepared) the task init states at prep dir d."""
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    from libero.libero.envs.objects import hope_objects
    hope_objects.get_assets_path = lambda: str(d / "assets")
    if (d / "inits.npy").exists():
        import lerobot.envs.libero as L
        inits = np.load(d / "inits.npy")

        def init_states(task_suite, i, is_libero_plus=False):
            assert task_suite.tasks[i].bddl_file == meta["bddl"], "scaled inits belong to another task"
            return inits
        L.get_task_init_states = init_states


def _lowest(sim, geoms):
    """Lowest world z over the box collision geoms."""
    m, d = sim.model, sim.data
    z = [d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g] for g in geoms]
    return min(z)


def _bodies_pos(sim, names):
    return np.array([sim.data.body_xpos[sim.model.body_name2id(n)] for n in names])


def prepare(suite, task_id, s, settle=10):
    """Scaled assets + init states for one (task, s); returns the prep dir. Skips if done."""
    d = prep_dir(suite, task_id, s)
    if (d / "check.json").exists():
        return d
    from libero.libero import get_assets_path
    from libero.libero.envs import OffScreenRenderEnv
    import lerobot.envs.libero as L
    bddl, name, cat = _task(suite, task_id)
    src = Path(get_assets_path()) / HOPE
    assert (src / cat).is_dir(), f"{cat} is not a HOPE object"
    (d / "assets" / HOPE).mkdir(parents=True, exist_ok=True)
    for o in src.iterdir():
        t = d / "assets" / HOPE / o.name
        if o.name == cat:
            t.mkdir(exist_ok=True)
            scale_xml(o / f"{cat}.xml", t / f"{cat}.xml", s)
        elif not t.exists():
            t.symlink_to(o)
    (d / "meta.json").write_text(json.dumps(dict(suite=suite, task_id=task_id, scale=s, object=name, category=cat,
                                                 bddl=bddl.name, mass_kept=True), indent=1) + "\n")
    import torch
    from libero.libero import benchmark, get_libero_path
    task = benchmark.get_benchmark_dict()[suite]().tasks[task_id]
    orig = torch.load(Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
                      weights_only=False)
    activate(d)  # assets only: inits.npy does not exist yet
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.reset()
    sim, prob = env.sim, env.env
    obj = prob.objects_dict[name]
    root = sim.model.body_name2id(obj.root_body)

    def under(b):
        while b not in (0, root):
            b = sim.model.body_parentid[b]
        return b == root
    geoms = [g for g in range(sim.model.ngeom) if under(sim.model.geom_bodyid[g]) and sim.model.geom_contype[g]]
    assert geoms and all(sim.model.geom_type[g] == 6 for g in geoms), "only box collision geoms are handled"
    qz = 1 + sim.model.get_joint_qpos_addr(obj.joints[0])[0] + 2  # flattened state = [time, qpos, qvel]
    others = [o.root_body for n, o in prob.objects_dict.items() if n != name]
    out, rows, views = orig.copy(), [], {}
    for i, st in enumerate(orig):
        env.set_init_state(st)
        lo = _lowest(sim, geoms)
        lift = -(lo - st[qz]) * (1 - 1 / s)  # original lowest point = z + (lo - z) / s
        out[i, qz] += lift
        env.set_init_state(out[i])
        err = _lowest(sim, geoms) - (st[qz] + (lo - st[qz]) / s)
        pen = {}
        for c in sim.data.contact[:sim.data.ncon]:
            g1, g2 = c.geom1, c.geom2
            if (g1 in geoms) == (g2 in geoms):
                continue
            other = sim.model.body_id2name(sim.model.geom_bodyid[g2 if g1 in geoms else g1])
            pen[other] = min(pen.get(other, 0.0), float(c.dist))
        p0, o0 = _bodies_pos(sim, [obj.root_body]), _bodies_pos(sim, others)
        for _ in range(settle):
            obs, *_ = env.step(L.get_libero_dummy_action())
        rows.append(dict(init=i, lift=float(lift), lowest_err=float(err), penetration=pen,
                         settle_target=float(np.linalg.norm(_bodies_pos(sim, [obj.root_body]) - p0)),
                         settle_others=float(np.linalg.norm(_bodies_pos(sim, others) - o0, axis=1).max())))
        if i in (0, 10):
            views[f"agent{i}"] = obs["agentview_image"][::-1, ::-1]
            views[f"wrist{i}"] = obs["robot0_eye_in_hand_image"][::-1, ::-1]
    env.close()
    np.save(d / "inits.npy", out)
    np.savez_compressed(d / "view.npz", **views)
    (d / "check.json").write_text(json.dumps(rows, indent=1) + "\n")
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--scales", required=True, help="comma list")
    args = parser.parse_args()
    for s in (float(x) for x in args.scales.split(",")):
        d = prepare(args.suite, args.task_id, s)
        rows = json.loads((d / "check.json").read_text())
        pen = [min([v for k, v in r["penetration"].items()] or [0.0]) for r in rows]
        print(f"t{args.task_id} s={s:.2f}: lift {np.mean([r['lift'] for r in rows]) * 1000:+.1f} mm, "
              f"worst contact {min(pen) * 1000:+.1f} mm, settle target max {max(r['settle_target'] for r in rows) * 1000:.1f} mm, "
              f"others max {max(r['settle_others'] for r in rows) * 1000:.1f} mm -> {d}", flush=True)


if os.environ.get(ENV):
    activate(os.environ[ENV])

if __name__ == "__main__":
    main()
