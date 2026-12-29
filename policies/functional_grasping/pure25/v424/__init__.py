"""v424 functional grasp planning shared by the three right hands."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pads
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import qmc

from .grounding import as_directive, ground, observation


def reconstruct(pc, m, n):
    p = pc @ m
    center = (p.max(0) + p.min(0)) * 0.5
    p -= center
    ext = np.ptp(p, 0)
    low = p[:, 0].min()
    grids = np.linspace(low, p[:, 0].max(), n + 1)
    verts = []
    faces = []
    parts = []
    size = 0
    for i in range(n):
        pts = p[(p[:, 0] >= grids[i] - 0.0008) & (p[:, 0] <= grids[i + 1] + 0.0008)]
        if len(pts) < 5:
            continue
        try:
            hull = ConvexHull(pts)
        except QhullError:
            continue
        if hull.volume < 2e-10:
            continue
        v, ff = np.unique(hull.simplices.ravel(), return_inverse=True)
        verts.append(pts[v])
        faces.append(size + ff.reshape(-1, 3))
        size += len(v)
        parts.append(len(hull.simplices))
    return dict(
        pos=m @ center,
        rot=m,
        v=np.vstack(verts),
        f=np.vstack(faces),
        parts=parts,
        mass=0.15,
        inertia=(ext @ ext - ext**2) * 0.15 / 12,
        points=p.astype("f"),
    )


class Controller:
    """Interface consumed by the existing CPU PhysX trial loop."""

    def __init__(self, body, task):
        self.body = body
        self.cmd = body.cmd
        self.dof = self.cmd.shape[1]
        self.direction = np.asarray(task["frame"])[:, 0]
        self.start = body.c.start
        self.grip = body.c.grip
        self.tune = getattr(body.c, "tune", {})

    def step(self, t, points, environment, q):
        if t == 0:
            return self.cmd[0].copy()
        if points is None:
            raise ValueError("The v424 controller requires a fresh object cloud")
        q = np.asarray(q, dtype=float)
        if q.shape != (self.dof,) or not np.isfinite(q).all():
            raise ValueError("Invalid joint feedback")
        return self.body.step(t, observation(points), None, q)


class FunctionalPlanner:
    hand = None
    grasp = None
    reconstruct = staticmethod(reconstruct)

    def __init__(self, h, spec, tpl):
        if h != self.hand:
            raise ValueError(f"Expected {self.hand}, got {h}")
        from .contacts import ContactModel

        self.h, self.tpl, self.spec = h, tpl, spec
        self.contact_model = ContactModel(h, spec)
        self.mod = SimpleNamespace(Grasp=self.grasp)
        root = Path(__file__).resolve().parents[2]
        src = root / "cross_a077_tri"
        if not src.is_dir():
            src = root.parents[1] / "cross_a077_tri"
        self.cfg = json.loads((src / "tri.json").read_text())
        self.cfg.pop("preview", None)
        self.robot = {k: spec[k] for k in ("base", "offsets", "axes", "limits", "home", "tool", "cal")}
        self.robot["cal"] = dict(spec["cal"])
        self.robot["cal"]["pads"] = pads.calibrate(
            spec["nodes"], spec["hl"], json.loads((src / "code/a055.json").read_text())
        )

    def task(self, pc, *, text=None, command=None):
        """Legacy calls request a handle wrap. Explicit requests require a resolved command."""
        if text is None and command is None:
            text = "Grasp the handle"
            command = {"intent": {"region": "handle", "thumb_contact": "pad"}, "mode": "wrap"}
        return ground(pc, as_directive(text, command))

    def geometry(self, pc):
        task = self.task(observation(pc))
        return np.asarray(task["frame"]), task["length"], task["interval"][1], task["confidence"]

    def choose(self, pc, env, q, budget, *, text=None, command=None):
        from .search import choose, digest

        if type(budget) is not int or budget < 1:
            raise ValueError("Invalid candidate budget")
        pc = observation(pc)
        q = np.asarray(q, dtype=float)
        if q.shape != self.tpl[-1].shape or not np.isfinite(q).all():
            raise ValueError("Expected measured arm and hand joint positions")
        task = self.task(pc, text=text, command=command)
        self.environment = self.spec["cloud"] if env is None else env
        ctrl, selection, trace, log = choose(self, pc, task, q, budget)
        extension = selection["extension"]
        chosen = selection.get("selected")
        calls = len(log) + extension["trials"] + int(extension["changed"])
        info = dict(
            version=424,
            region=task["region"],
            mode=task["mode"],
            selection=selection,
            calls=calls,
            hits=sum(bool(row[2]) for row in log),
            chosen=chosen,
            log=log,
            confidence=task["confidence"],
            fraction=task["interval"][1],
        )
        if ctrl is None:
            return None, info
        info["preview_sha256"] = digest(trace[0])
        return Controller(ctrl, task), info

    def configs(self, L, cut):
        off = float(np.clip(cut * 0.42, 0.115, 0.25))
        width = int(np.clip(L * cut * 850, 42, 86))
        yield off, width, -2, 0, 0, 0, 0, False
        for dz, dy, dx, a, spare, shift in [
            (-5, 0, 0, 0, True, 0),
            (-2, 0, 0, 0, False, 0),
            (-6, 0, 0, 0, False, -0.045),
            (-3, 8, 5, 6, True, 0),
            (1, -6, -5, -6, False, -0.035),
            (-9, 0, 7, 9, True, 0.035),
            (-4, -12, 0, 0, False, 0),
            (-6, 10, -8, -9, True, -0.012),
            (0, 0, 11, 12, False, 0.032),
            (-9, 0, -4, 0, False, -0.055),
            (-4, 0, 0, 0, True, -0.07),
        ]:
            for sign in (1, -1):
                yield max(0.09, off + shift), width, dz, dy, dx, a, sign, spare
        for u in qmc.Halton(7, scramble=False).random(250 if self.h == "Wuji" else 360)[1:]:
            yield (
                float(np.clip(off + 0.17 * (u[0] - 0.5), 0.08, 0.35)),
                int(np.clip(width * (0.6 + 0.65 * u[1]), 32, 100)),
                -14 + 18 * u[2],
                -18 + 36 * u[3],
                -14 + 32 * u[4],
                -22 + 46 * u[5],
                1 if u[6] > 0.5 else -1,
                u[1] < 0.36,
            )

    def make(self, pc, env, q, g, i, params):
        off, width, dz, dy, dx, angle, sign, spare = params
        cfg = copy.deepcopy(self.cfg)
        cfg.update(
            dx=cfg["dx"] + 0.001 * dx,
            dy=cfg["dy"] + 0.001 * dy,
            dz=cfg["dz"] + 0.001 * dz,
            pitch=cfg["pitch"] + angle,
            force=1.075 if i % 4 in (1, 2) else 1.025,
        )
        if i >= 23:
            cfg.update(
                steep=bool(i % 2),
                force=[1.0, 1.06, 1.13][i % 3],
                curl=cfg["curl"] + (-0.12, 0.08, 0.16, 0)[i % 4],
            )
            cfg["robust"].update(thumb_lead=[-5, 0, 6][i % 3])
        if i >= 52:
            cfg["steep"] = bool(i % 3)
            cfg["roll_pinch"] = [-11.0, 11.0, -5.0, 5.0, 0.0][i % 5]
            cfg["force"] = [1.0, 1.08, 1.14][i % 3]
            cfg["retain"] = [0.1, 0.45][(i // 3) % 2]
            cfg["override"] = dict(
                thumb_lead=[-6.0, 4.0, 10.0, 0.0][(i // 2) % 4],
                thumb_tip=[0.16, -0.12, 0.0][i % 3],
                sync=True,
            )
            if i % 5 == 2 and self.h != "XHand":
                cfg["rail"] = -1 if i % 2 else 1
        c = self.mod.Grasp(self.robot, cfg)
        c.plan_crop(pc, env, q, g, off, width, sign, spare)
        return c
