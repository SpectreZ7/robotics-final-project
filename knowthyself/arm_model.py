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

SLOP (Dec 4 data, analysed Dec 10): the links are NOT where the encoders say. With the
camera's view of the links, each joint sat up to ~18 deg (shoulder) / ~20 deg (elbow) away
from its encoder reading, depending on which way it last moved, and link 1 swung 17 deg
while only the ELBOW motor moved. Meanwhile marker 11 lay on a circle around the shoulder
to 0.2 cm and the tip on a circle around the elbow to 0.3 cm: the links are rigid, the
drive between motor and link has a dead band. Hence:
  - learn_seen: geometry (shoulder, link lengths, marker 11's place) from the camera alone,
    by circle fits; the encoders only give the joint offsets and the measured slop.
  - seen_angles / grab_seen: where the links and the grab point ARE, from markers only.
  - correction: encoder targets computed from the seen link angles, not the encoder ones.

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
TIP, ELBOW = 10, 11       # (12 was on link 1 until Dec 10; now the destination marker)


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

    def seen_angles(self, m11_cm, tip_cm):
        """Where the links ARE, from the camera only (no encoders): absolute directions
        (rad) of link 1 and of the elbow->tip line, and the elbow joint (cm).
        Link 1's direction comes from marker 11 seen around the (fixed) shoulder."""
        b = self.body
        m = np.asarray(m11_cm, float)
        a1 = math.atan2(m[1] - b.y0, m[0] - b.x0) - self.m11[1]
        joint = np.array([b.x0 + b.L1 * math.cos(a1), b.y0 + b.L1 * math.sin(a1)])
        t = np.asarray(tip_cm, float)
        a2 = math.atan2(t[1] - joint[1], t[0] - joint[0])
        return a1, a2, joint

    def grab_seen(self, m11_cm, tip_cm):
        """Where the grab point IS, from the camera only."""
        _, a2, joint = self.seen_angles(m11_cm, tip_cm)
        return joint + rot(a2) @ self.tool_uv   # tool_uv is in the joint->tip-marker frame

    # old name, kept for other scripts
    def grab_from_markers(self, enc_deg, m11_cm, tip_cm):
        return self.grab_seen(m11_cm, tip_cm)

    def teach_tool_seen(self, m11_cm, tip_cm, object_cm, max_off_cm=12.0):
        """teach_tool, but with link 2's place taken from the camera, not the encoders."""
        _, a2, joint = self.seen_angles(m11_cm, tip_cm)
        uv = rot(-a2) @ (np.asarray(object_cm, float) - joint)
        off = float(np.hypot(uv[0] - self.body.L2, uv[1]))
        if off > max_off_cm:
            raise ValueError("the object is {:.0f} cm from the tip marker: it cannot be between the "
                             "jaws (or the learned body is wrong)".format(off))
        self.tool_uv = uv
        return uv

    def correction(self, enc_deg, m11_cm, tip_cm, aim_cm, ranges_deg):
        """Encoder targets that should put the grab point on aim_cm, given where the
        camera SEES the links now (the encoders can be ~10 deg out, see SLOP above).

        Returns (targets, slip_deg, why): slip_deg = (seen - encoder model) per joint, deg.
        Assumes the links stay as far off their encoders as they are now; move_link adds
        the dead band when a joint has to turn back."""
        sol, why = self.reach(aim_cm, ranges_deg, enc_deg)
        if sol is None:
            return None, None, why
        A1, A2 = (float(v[0]) for v in self.angles(sol))         # wanted link angles
        M1, M2 = (float(v[0]) for v in self.angles(enc_deg))     # encoder model, now
        a1, a2, _ = self.seen_angles(m11_cm, tip_cm)              # camera, now
        d1 = sm._wrap(a1 - M1)
        d2 = sm._wrap((a2 - a1) - (M2 - M1))                      # elbow's own angle
        b, L = self.body, self.layout
        tgt = [sol[0] - d1 / (L.s1 * b.g1) / DEG, sol[1] - d2 / (L.s2 * b.g2) / DEG]
        return tgt, [math.degrees(d1), math.degrees(d2)], ""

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


def _circle(pts):
    """Least-squares circle through points (N,2) -> centre, radius."""
    pts = np.asarray(pts, float)
    A = np.c_[2 * pts, np.ones(len(pts))]
    c = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    return c[:2], math.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0))


def _circmean(a):
    return math.atan2(np.sin(a).mean(), np.cos(a).mean())


def learn_seen(enc_deg, m11_cm, tip_cm, joints):
    """Fit the body from what the CAMERA sees, so slop between motor and link cannot bend it.

    1. Marker 11 is on link 1: it moves on a circle around the shoulder -> shoulder, r11.
    2. Seen from link 1 (axes turning with marker 11), the tip marker moves on a circle
       around the elbow joint -> joint's place on link 1 (L1, marker 11's angle off it), L2.
    3. Only now the encoders: motor directions and joint offsets (circular means), and the
       SLOP: how far each link's seen angle wanders from its encoder reading.
    Needs poses where both markers are seen, over a good spread of both joints."""
    enc = np.asarray(enc_deg, float)
    e, t = np.asarray(m11_cm, float), np.asarray(tip_cm, float)
    ok = ~(np.isnan(e).any(1) | np.isnan(t).any(1))
    if ok.sum() < 6:
        raise ValueError("need both arm markers in at least 6 poses, have {}".format(int(ok.sum())))
    enc, e, t = enc[ok], e[ok], t[ok]
    C, R = _circle(e)
    am = np.arctan2(e[:, 1] - C[1], e[:, 0] - C[0])
    if np.ptp(np.unwrap(am)) < math.radians(30):
        raise ValueError("link 1 turned only {:.0f} deg over the poses: too little to find the shoulder".format(
            math.degrees(np.ptp(np.unwrap(am)))))
    rel = t - C
    c, s = np.cos(-am), np.sin(-am)
    loc = np.c_[c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]]
    J, L2 = _circle(loc)
    L1, b11 = float(np.hypot(*J)), -math.atan2(J[1], J[0])
    geo = np.r_[np.hypot(*(e - C).T) - R, np.hypot(*(loc - J).T) - L2]
    a1 = am - b11
    joint = C + L1 * np.c_[np.cos(a1), np.sin(a1)]
    q2 = np.arctan2(t[:, 1] - joint[:, 1], t[:, 0] - joint[:, 0]) - a1   # elbow's own angle
    E = enc * DEG

    def fit_joint(seen, E_j):
        best = None
        for sgn in (1, -1):
            phi = _circmean(seen - sgn * E_j)
            off = (seen - sgn * E_j - phi + np.pi) % (2 * np.pi) - np.pi
            if best is None or np.abs(off).mean() < np.abs(best[2]).mean():
                best = (sgn, phi, off)
        return best
    s1, phi1, off1 = fit_joint(a1, E[:, 0])
    s2, phi2, off2 = fit_joint(q2, E[:, 1])
    off_deg = np.degrees(np.c_[off1, off2])
    slop = [float(np.percentile(off_deg[:, j], 90) - np.percentile(off_deg[:, j], 10)) for j in range(2)]
    body = sm.Body(x0=float(C[0]), y0=float(C[1]), L1=L1, L2=float(L2), phi1=sm._wrap(phi1), phi2=sm._wrap(phi2))
    arm = Arm(body, int(s1), int(s2), joints, m11=[R, sm._wrap(b11)])
    # how far the ENCODER model is off at each pose (what open-loop moves will suffer)
    n = len(enc)
    pm11 = np.array([arm.points(x)["m11"] for x in enc])
    ptip = np.array([arm.points(x)["tip"] for x in enc])
    err = np.c_[np.hypot(*(pm11 - e).T), np.hypot(*(ptip - t).T)]
    arm.info = {"method": "camera", "geometry_rms_cm": float(np.sqrt((geo ** 2).mean())),
                "rms_cm": float(np.sqrt((err ** 2).mean())), "poses": n, "seen": 2 * n,
                "per_pose_cm": err.tolist(), "slop_deg": slop, "slip_deg": off_deg.tolist()}
    return arm
