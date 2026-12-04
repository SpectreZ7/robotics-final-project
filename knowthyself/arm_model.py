"""The arm's learned body, and how to reach a point on the table with it.

Glue between the real robot and selfmodel.py:
  - learn:  encoder readings + camera positions of the elbow (11) and tip (10) markers
            -> selfmodel.fit_body -> base position, link lengths, joint offsets, motor
            directions (and gear ratios if they clearly help)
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
    def __init__(self, body, s1, s2, joints, tool_uv=None, info=None):
        self.body = body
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
        """Predicted base, elbow, tip marker and grab point (cm) for encoder degrees."""
        m = sm.forward(self.enc_rad(enc_deg), self.layout, self.body)
        out = {"base": m["base"][0], "elbow": m["elbow"][0], "tip": m["tip"][0]}
        if self.tool_uv is not None:
            _, a2 = self.angles(enc_deg)
            out["grab"] = out["elbow"] + rot(a2[0]) @ self.tool_uv
        return out

    def teach_tool(self, enc_deg, object_cm):
        """The object sits between the jaws at this pose: store its place in link 2's frame."""
        _, a2 = self.angles(enc_deg)
        elbow = self.points(enc_deg)["elbow"]
        self.tool_uv = rot(-a2[0]) @ (np.asarray(object_cm, float) - elbow)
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
            return None, "reachable in principle, but not inside the allowed joint ranges {}".format(ranges_deg)
        cur = np.zeros(2) if current_deg is None else np.asarray(current_deg, float)
        best = min(ok, key=lambda c: np.abs(np.asarray(c) - cur).sum())
        return [float(best[0]), float(best[1])], ""

    def grab_from_markers(self, elbow_cm, tip_cm):
        """Where the grab point IS, measured from the elbow and tip markers (no model angles)."""
        e, t = np.asarray(elbow_cm, float), np.asarray(tip_cm, float)
        a2 = math.atan2(t[1] - e[1], t[0] - e[0])
        return e + rot(a2) @ self.tool_uv

    # saving -------------------------------------------------------------------
    def save(self, path=CONFIG):
        data = {"body": asdict(self.body), "s1": self.layout.s1, "s2": self.layout.s2,
                "joints": self.joints, "tool_uv": None if self.tool_uv is None else self.tool_uv.tolist(),
                "info": self.info, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path=CONFIG):
        if not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        body = sm.Body(**{k: v for k, v in d["body"].items() if k in sm.Body.PARAMS})
        a = cls(body, d["s1"], d["s2"], d["joints"], d.get("tool_uv"), d.get("info"))
        a.info["saved"] = d.get("saved")
        return a

    def describe(self):
        b = self.body
        return ("shoulder at ({:.1f}, {:.1f}) cm, link 1 {:.1f} cm, elbow->tip marker {:.1f} cm, "
                "motor directions {:+d}/{:+d}, gears {:.2f}/{:.2f}".format(
                    b.x0, b.y0, b.L1, b.L2, self.layout.s1, self.layout.s2, b.g1, b.g2))


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def learn(enc_deg, elbow_cm, tip_cm, joints, gear_gain=0.7):
    """Fit the body to poses. enc_deg (N,2) [shoulder, elbow]; elbow_cm, tip_cm (N,2) with
    NaN where not seen. Tries all four motor-direction combinations; fits gear ratios too
    but only keeps them if they cut the error to below gear_gain of the direct-drive fit."""
    enc = Arm.enc_rad(enc_deg)
    n = len(enc)
    obs = np.full((n, 3, 2), np.nan)
    obs[:, 0] = elbow_cm
    obs[:, 2] = tip_cm            # "mid" (column 1) stays NaN: marker 12 is on link 1
    best = {}
    for gear in (False, True):
        for s1 in (1, -1):
            for s2 in (1, -1):
                lay = sm.Layout(tool=0, shoulder=1, elbow=2, s1=s1, s2=s2)
                r = sm.fit_body(enc, obs, lay, fit_gear=gear, fit_bend=False, n_starts=8, rng=0)
                if gear not in best or r.rms < best[gear].rms:
                    best[gear] = r
    use_gear = best[True].rms < gear_gain * best[False].rms
    r = best[use_gear]
    arm = Arm(r.body, r.layout.s1, r.layout.s2, joints,
              info={"rms_cm": r.rms, "rms_direct_cm": best[False].rms, "rms_geared_cm": best[True].rms,
                    "gear_fitted": bool(use_gear), "poses": n})
    return arm
