"""The arm's learned body, and how to reach a point on the table with it.

Glue between the real robot and selfmodel.py's body description:
  - learn:  encoder readings + camera positions of marker 11 (on link 1, near the elbow)
            and the tip marker 10 -> base position, link lengths, joint offsets, motor
            directions. Marker 11 does NOT have to sit on the elbow axis: its place on
            link 1 (r11 from the shoulder, b11 off the shoulder->elbow line) is fitted too.
            (Dec 4 run: it was ~8 cm off the axis and the on-axis model failed, 5 cm error.)
  - tool:   the GRAB POINT (between the open jaws) is not the tip marker. It is stored as
            (u, v) in link 2's own frame: u along the elbow->tip-marker line, v to its left.
            Taught once by jogging the jaws around an object the camera has located.
            Physical, so it stays valid when the encoders are re-zeroed.
  - reach:  a table point -> the two joint angles (encoder degrees) that put the grab
            point there; both elbow solutions, kept inside the allowed joint ranges.
  - see:    pixel -> table cm for a marker at any height, by interpolating between the
            table-plane and arm-plane homographies (exact for a pinhole camera: a ray's
            x, y are linear in height).

Encoder readings stay in motor DEGREES outside this module; selfmodel wants radians.
Column order for selfmodel's Layout: 0 = tool (gripper), 1 = shoulder, 2 = elbow.
"""
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import selfmodel as sm
from . import vision

CONFIG = Path(__file__).resolve().parents[1] / "config" / "arm_model.json"
DEG = math.pi / 180
TIP, ELBOW, LINK1 = 10, 11, 12


# ----------------------------------------------------------------------------
# Seeing: pixel -> cm at a given height
# ----------------------------------------------------------------------------
class Planes:
    """Pixel -> table cm for points at any height, from the two calibrated planes."""

    def __init__(self, ws=None):
        ws = ws or vision.load_workspace()
        self.H0, _ = vision.load_homography("table")
        self.H1, _ = vision.load_homography("arm")
        if self.H0 is None or self.H1 is None:
            raise RuntimeError("calibrate both planes first: lab/calibrate_table.py "
                               "(table) and --name arm (corners raised to arm-marker height)")
        self.h1 = float(ws.get("arm_plane_cm", 5.1))
        self.heights = {int(k): float(v) for k, v in ws.get("marker_heights_cm", {}).items()}

    def to_cm(self, px, height_cm):
        p0 = vision.to_cm(self.H0, px)[0]
        p1 = vision.to_cm(self.H1, px)[0]
        return p0 + (height_cm / self.h1) * (p1 - p0)

    def to_px(self, cm, height_cm):
        """Inverse, for drawing: table cm at a height -> pixel (2 Newton-ish steps)."""
        cm = np.asarray(cm, float)
        guess = vision.to_cm(np.linalg.inv(self.H0), cm)[0]
        for _ in range(3):  # the map is close to linear; fix the height part iteratively
            err = cm - self.to_cm(guess, height_cm)
            J = self._jac(guess, height_cm)
            guess = guess + np.linalg.solve(J, err)
        return guess

    def _jac(self, px, h, e=0.5):
        c = self.to_cm(px, h)
        jx = (self.to_cm(px + [e, 0], h) - c) / e
        jy = (self.to_cm(px + [0, e], h) - c) / e
        return np.column_stack([jx, jy])

    def marker_cm(self, mid, px, default_height=0.0):
        return self.to_cm(px, self.heights.get(mid, default_height))


# ----------------------------------------------------------------------------
# The learned arm
# ----------------------------------------------------------------------------
class Arm:
    def __init__(self, body, s1, s2, joints, tool_uv=None, info=None, m11=None):
        self.body = body
        # marker 11 on link 1: distance from the shoulder, angle off the shoulder->elbow line
        self.m11 = np.array([body.L1, 0.0]) if m11 is None else np.asarray(m11, float)
        self.layout = sm.Layout(tool=0, shoulder=1, elbow=2, s1=s1, s2=s2)
        self.joints = list(joints)          # real ports, shoulder first, e.g. ["D", "C"]
        self.tool_uv = None if tool_uv is None else np.asarray(tool_uv, float)
        self.info = info or {}

    # encoder degrees (shoulder, elbow) <-> selfmodel's (N,3) radians
    @staticmethod
    def enc_rad(enc_deg):
        e = np.atleast_2d(np.asarray(enc_deg, float))
        out = np.zeros((len(e), 3))
        out[:, 1:] = e * DEG
        return out

    def angles(self, enc_deg):
        """Absolute directions (rad, table frame) of link 1 and of the elbow->tip line."""
        q1, q2 = sm.joint_angles(self.enc_rad(enc_deg), self.layout, self.body)
        a1 = q1 + self.body.phi1
        return a1, a1 + q2 + self.body.phi2

    def points(self, enc_deg):
        """Predicted base, elbow joint, marker 11, tip marker and grab point (cm)."""
        m = sm.forward(self.enc_rad(enc_deg), self.layout, self.body)
        a1, a2 = self.angles(enc_deg)
        base = m["base"][0]
        out = {"base": base, "joint": m["elbow"][0], "tip": m["tip"][0],
               "m11": base + self.m11[0] * np.array([math.cos(a1[0] + self.m11[1]), math.sin(a1[0] + self.m11[1])])}
        if self.tool_uv is not None:
            out["grab"] = out["joint"] + rot(a2[0]) @ self.tool_uv
        return out

    def teach_tool(self, enc_deg, object_cm, max_off_cm=12.0):
        """The object sits between the jaws at this pose: store its place in link 2's frame.
        Refuses (ValueError) if that is implausibly far from the tip marker."""
        _, a2 = self.angles(enc_deg)
        joint = self.points(enc_deg)["joint"]
        uv = rot(-a2[0]) @ (np.asarray(object_cm, float) - joint)
        off = float(np.hypot(uv[0] - self.body.L2, uv[1]))
        if off > max_off_cm:
            raise ValueError("the object is {:.0f} cm from the tip marker: it cannot be between the "
                             "jaws (or the learned body is wrong)".format(off))
        self.tool_uv = uv
        return self.tool_uv

    def reach(self, target_cm, ranges_deg, current_deg=None):
        """Encoder degrees [shoulder, elbow] putting the grab point on target_cm, or
        (None, reason). Tries both elbow solutions and whole turns; keeps the ones inside
        ranges_deg [(lo, hi), (lo, hi)]; picks the one closest to current_deg."""
        uv = self.tool_uv if self.tool_uv is not None else np.array([self.body.L2, 0.0])
        b = self.body
        base = np.array([b.x0, b.y0])
        d = np.asarray(target_cm, float) - base
        r = float(np.hypot(*d))
        L1, Lt = b.L1, float(np.hypot(*uv))
        if not abs(L1 - Lt) <= r <= L1 + Lt:
            return None, "out of reach: {:.1f} cm from the shoulder, the arm reaches {:.1f}..{:.1f}".format(
                r, abs(L1 - Lt), L1 + Lt)
        # angle at the shoulder between base->target and base->elbow (law of cosines)
        c = (L1 ** 2 + r ** 2 - Lt ** 2) / (2 * L1 * r)
        alpha = math.acos(max(-1.0, min(1.0, c)))
        heading = math.atan2(d[1], d[0])
        tool_off = math.atan2(uv[1], uv[0])      # grab point's angle off the elbow->tip line
        cands = []
        for sgn in (1, -1):
            a1 = heading + sgn * alpha
            elbow = base + L1 * np.array([math.cos(a1), math.sin(a1)])
            g = np.asarray(target_cm) - elbow
            a2 = math.atan2(g[1], g[0]) - tool_off
            q1 = a1 - b.phi1
            q2 = a2 - a1 - b.phi2
            e1 = q1 / (self.layout.s1 * b.g1) / DEG
            e2 = q2 / (self.layout.s2 * b.g2) / DEG
            per1 = 360.0 / b.g1   # encoder degrees per whole joint turn
            per2 = 360.0 / b.g2
            for k1 in range(-2, 3):
                for k2 in range(-2, 3):
                    cands.append([e1 + k1 * per1, e2 + k2 * per2])
        ok = [c for c in cands
              if ranges_deg[0][0] <= c[0] <= ranges_deg[0][1] and ranges_deg[1][0] <= c[1] <= ranges_deg[1][1]]
        if not ok:
            # say what it WOULD take: the candidate that breaks the ranges least
            def over(c):
                return [max(lo - v, v - hi, 0.0) for v, (lo, hi) in zip(c, ranges_deg)]
            near = min(cands, key=lambda c: sum(over(c)))
            why = ["{} {:+.0f} (allowed {:.0f}..{:.0f})".format(name, v, lo, hi)
                   for name, v, (lo, hi), o in zip(("shoulder", "elbow"), near, ranges_deg, over(near)) if o > 0]
            return None, "would need " + " and ".join(why)
        cur = np.zeros(2) if current_deg is None else np.asarray(current_deg, float)
        best = min(ok, key=lambda c: np.abs(np.asarray(c) - cur).sum())
        return [float(best[0]), float(best[1])], ""

    def grab_from_markers(self, enc_deg, m11_cm, tip_cm):
        """Where the grab point IS: the elbow joint from the SEEN marker 11 (plus its known
        offset on link 1), link 2's direction from the joint to the SEEN tip marker."""
        p = self.points(enc_deg)
        joint = np.asarray(m11_cm, float) + (p["joint"] - p["m11"])
        t = np.asarray(tip_cm, float)
        a2 = math.atan2(t[1] - joint[1], t[0] - joint[0])
        return joint + rot(a2) @ self.tool_uv   # tool_uv is in the joint->tip-marker frame

    # saving -------------------------------------------------------------------
    def save(self, path=CONFIG):
        data = {"body": asdict(self.body), "m11": self.m11.tolist(), "s1": self.layout.s1, "s2": self.layout.s2,
                "joints": self.joints, "tool_uv": None if self.tool_uv is None else self.tool_uv.tolist(),
                "info": self.info, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path=CONFIG):
        if not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        body = sm.Body(**{k: v for k, v in d["body"].items() if k in sm.Body.PARAMS})
        a = cls(body, d["s1"], d["s2"], d["joints"], d.get("tool_uv"), d.get("info"), d.get("m11"))
        a.info["saved"] = d.get("saved")
        return a

    def describe(self):
        b = self.body
        return ("shoulder at ({:.1f}, {:.1f}) cm, shoulder->elbow {:.1f} cm, elbow->tip marker {:.1f} cm, "
                "marker 11 {:.1f} cm from the shoulder ({:+.0f} deg off the link), motor directions {:+d}/{:+d}".format(
                    b.x0, b.y0, b.L1, b.L2, self.m11[0], math.degrees(self.m11[1]),
                    self.layout.s1, self.layout.s2))


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def learn(enc_deg, m11_cm, tip_cm, joints, n_starts=12, rng=0):
    """Fit the body to poses. enc_deg (N,2) [shoulder, elbow]; m11_cm, tip_cm (N,2), NaN
    where not seen. Unknowns: shoulder position, shoulder->elbow and elbow->tip lengths,
    both joint offsets, marker 11's place on link 1, and the two motor directions (all
    four combinations tried). Direct drive (Dec 4 data: tip turns ~1 deg per motor deg)."""
    from scipy.optimize import least_squares
    enc = np.asarray(enc_deg, float) * DEG
    e, t = np.asarray(m11_cm, float), np.asarray(tip_cm, float)
    me, mt = ~np.isnan(e).any(1), ~np.isnan(t).any(1)
    e0, t0 = np.nan_to_num(e), np.nan_to_num(t)
    rng = np.random.default_rng(rng)
    centre = np.nanmean(e, 0)

    def predict(p, s1, s2):
        x0, y0, phi1, L1, r11, b11, phi2, L2 = p
        a1 = s1 * enc[:, 0] + phi1
        a2 = a1 + s2 * enc[:, 1] + phi2
        joint = np.c_[x0 + L1 * np.cos(a1), y0 + L1 * np.sin(a1)]
        m11 = np.c_[x0 + r11 * np.cos(a1 + b11), y0 + r11 * np.sin(a1 + b11)]
        tip = joint + L2 * np.c_[np.cos(a2), np.sin(a2)]
        return m11, tip

    def residual(p, s1, s2):
        m11, tip = predict(p, s1, s2)
        return np.r_[((m11 - e0) * me[:, None]).ravel(), ((tip - t0) * mt[:, None]).ravel()]

    lo = [-300, -300, -np.inf, 2, 0.5, -np.pi, -np.inf, 2]
    hi = [300, 300, np.inf, 60, 60, np.pi, np.inf, 60]
    best = None
    for s1 in (1, -1):
        for s2 in (1, -1):
            for _ in range(n_starts):
                p0 = [centre[0] + rng.normal(0, 10), centre[1] + rng.normal(0, 10), rng.uniform(-np.pi, np.pi),
                      rng.uniform(5, 25), rng.uniform(3, 25), rng.uniform(-1, 1),
                      rng.uniform(-np.pi, np.pi), rng.uniform(5, 25)]
                r = least_squares(residual, np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6),
                                  bounds=(lo, hi), loss="soft_l1", f_scale=0.5, args=(s1, s2))
                if best is None or r.cost < best[0].cost:
                    best = (r, s1, s2)
    r, s1, s2 = best
    x0, y0, phi1, L1, r11, b11, phi2, L2 = r.x
    rr = residual(r.x, s1, s2).reshape(-1, 2)
    n_obs = int(me.sum() + mt.sum())
    rms = float(np.sqrt((rr ** 2).sum() / max(n_obs, 1)))
    body = sm.Body(x0=x0, y0=y0, L1=L1, L2=L2, phi1=sm._wrap(phi1), phi2=sm._wrap(phi2))
    n = len(enc)
    err = np.hypot(rr[:, 0], rr[:, 1])
    per_pose = [[float(err[i]) if me[i] else None, float(err[n + i]) if mt[i] else None] for i in range(n)]
    return Arm(body, s1, s2, joints, m11=[r11, sm._wrap(b11)],
               info={"rms_cm": rms, "poses": n, "seen": n_obs, "per_pose_cm": per_pose})
