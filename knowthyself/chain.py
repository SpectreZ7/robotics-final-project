"""An arm with ANY number of joints in the table plane, learned from the camera.

Nothing here knows how many joints there are, which motor port drives which, which way
they turn, or how they are geared. It needs:
  - one ArUco marker on each link (any id; each marker gives position AND heading),
  - motors that each turn one joint about a vertical axis (the gripper aside).

  discover:  wiggle each motor alone and see which markers move. A joint moves every
             marker beyond it, so the motor that moves the most markers is the shoulder,
             and so on out: that gives the number of joints, their order, and which
             marker sits on which link.
  learn:     sweep each joint alone. Seen from the link before it, a link turns about one
             fixed point: the joint's pivot (linear least squares, one joint at a time).
             Joint angle = the difference of the two markers' headings, so the encoders
             are only needed for their direction, gearing and offset, and for the SLOP
             (dead band between motor and link) they show.
  reach:     numerical inverse kinematics within the joint ranges; with more joints than
             needed, the solution closest to where the arm is.
  correct:   from the joint angles the camera SEES, not the encoders (see arm_model.py:
             Dec 4 the links sat up to ~18 deg from their encoders).

Frames: every link's frame is its marker's frame (origin at the marker centre, x along
the marker's top edge). Units: cm, radians; encoder readings in motor degrees.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from . import vision

CONFIG = Path(__file__).resolve().parents[1] / "config" / "chain_model.json"
DEG = math.pi / 180


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def to_world(pose, p):
    return np.asarray(pose[:2], float) + rot(pose[2]) @ np.asarray(p, float)


def to_local(pose, p):
    return rot(-pose[2]) @ (np.asarray(p, float) - np.asarray(pose[:2], float))


# ----------------------------------------------------------------------------
# Seeing: a marker's pose (x, y, heading) in table cm
# ----------------------------------------------------------------------------
def marker_pose(planes, corners_px, height_cm):
    """Pose of a marker lying flat at height_cm, from its 4 image corners."""
    c = np.asarray(corners_px, float).reshape(4, 2)
    cm = np.array([planes.to_cm(p, height_cm) for p in c])
    centre = planes.to_cm(vision.marker_center(c), height_cm)
    v = (cm[1] - cm[0]) + (cm[2] - cm[3])            # both edges along the marker's x
    return np.array([centre[0], centre[1], math.atan2(v[1], v[0])])


def mean_pose(poses):
    p = np.asarray(poses, float)
    return np.array([np.median(p[:, 0]), np.median(p[:, 1]),
                     math.atan2(np.sin(p[:, 2]).mean(), np.cos(p[:, 2]).mean())])


def moved(before, after, min_cm=0.7, min_deg=4.0):
    """Ids of markers whose pose changed between two looks (seen both times)."""
    out = set()
    for i in set(before) & set(after):
        b, a = before[i], after[i]
        if np.hypot(a[0] - b[0], a[1] - b[1]) > min_cm or abs(wrap(a[2] - b[2])) > min_deg * DEG:
            out.add(i)
    return out


def discover(moved_by):
    """moved_by: {port: set of marker ids that moved when that motor alone turned}.
    Returns (joints shoulder->tip, one marker id per link, ports that moved nothing).
    Raises ValueError if the motion is not one chain (a marker hidden or loose)."""
    still = sorted(p for p, m in moved_by.items() if not m)
    joints = sorted((p for p, m in moved_by.items() if m), key=lambda p: (-len(moved_by[p]), p))
    if not joints:
        raise ValueError("no motor moved any marker: are the arm markers in view?")
    markers = []
    for k, p in enumerate(joints):
        nxt = moved_by[joints[k + 1]] if k + 1 < len(joints) else set()
        if not nxt < moved_by[p]:
            raise ValueError(
                "motor {} moved markers {} and motor {} moved {}: in one chain, each joint moves "
                "everything the next one does and more (a marker hidden, loose, or on the wrong "
                "link?)".format(p, sorted(moved_by[p]), joints[k + 1], sorted(nxt)))
        markers.append(min(moved_by[p] - nxt))
    return joints, markers, still


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------
class Chain:
    """joints: motor ports, shoulder first. markers: one marker id per link.
    base: joint 0's pivot on the table. pivots[k] (k >= 1): joint k's pivot in link k-1's
    frame. centres[k]: joint k's pivot in link k's own frame.
    Joint angle q_k (link k's heading minus link k-1's; for k = 0, link 0's heading)
      = slope_k * encoder_k * DEG + offset_k   (slope: direction x gearing)."""

    def __init__(self, joints, markers, base, pivots, centres, slope, offset, ranges,
                 tool=None, info=None):
        self.joints, self.markers = list(joints), [int(m) for m in markers]
        self.base = np.asarray(base, float)
        self.pivots = [None if p is None else np.asarray(p, float) for p in pivots]
        self.centres = [np.asarray(c, float) for c in centres]
        self.slope, self.offset = np.asarray(slope, float), np.asarray(offset, float)
        self.ranges = [tuple(map(float, r)) for r in ranges]
        self.tool = None if tool is None else np.asarray(tool, float)
        self.info = info or {}

    @property
    def n(self):
        return len(self.joints)

    # encoders <-> joint angles ---------------------------------------------------
    def q_from_enc(self, enc):
        return self.slope * np.asarray(enc, float) * DEG + self.offset

    def enc_from_q(self, q):
        return (np.asarray(q, float) - self.offset) / (self.slope * DEG)

    def q_bounds(self):
        a = self.q_from_enc([r[0] for r in self.ranges])
        b = self.q_from_enc([r[1] for r in self.ranges])
        return np.minimum(a, b), np.maximum(a, b)

    # forward ---------------------------------------------------------------------
    def link_poses(self, q):
        out, th, prev = [], 0.0, None
        for k in range(self.n):
            th += q[k]
            pivot = self.base if k == 0 else to_world(prev, self.pivots[k])
            prev = np.r_[pivot - rot(th) @ self.centres[k], th]
            out.append(prev)
        return out

    def pivots_world(self, q):
        poses = self.link_poses(q)
        return [to_world(p, c) for p, c in zip(poses, self.centres)]

    def grab(self, q):
        return to_world(self.link_poses(q)[-1], self.tool)

    # from the camera ---------------------------------------------------------------
    def grab_seen(self, poses):
        """Grab point from the LAST link's marker alone (None if not seen)."""
        last = poses.get(self.markers[-1])
        return None if last is None else to_world(last, self.tool)

    def q_seen(self, poses, near=None):
        """Joint angles from the markers' headings (None if a link marker is missing).
        near: pick the whole turn closest to these angles."""
        if any(m not in poses for m in self.markers):
            return None
        th = [poses[m][2] for m in self.markers]
        q = np.array([th[0]] + [th[k] - th[k - 1] for k in range(1, self.n)])
        ref = np.zeros(self.n) if near is None else np.asarray(near, float)
        return ref + wrap(q - ref)

    # inverse -----------------------------------------------------------------------
    def solve(self, target, q_start, tol_cm=0.3, n_starts=12, rng=0, shift=None):
        """Joint angles putting the grab point on target, inside the joint ranges, closest
        to q_start. shift: how far the links sit from their encoders now (rad), which moves
        the angles the ranges allow. Returns (q, "") or (None, reason)."""
        from scipy.optimize import least_squares
        target = np.asarray(target, float)
        lo, hi = self.q_bounds()
        if shift is not None:
            lo, hi = lo + shift, hi + shift
        eps = 1e-6
        q_start = np.clip(np.asarray(q_start, float), lo + eps, hi - eps)
        reg = 0.05   # cm per rad: picks among equally good answers the one nearest q_start

        def f(q):
            return np.r_[self.grab(q) - target, reg * (q - q_start)]
        g = np.random.default_rng(rng)
        starts = [q_start, (lo + hi) / 2] + [g.uniform(lo, hi) for _ in range(n_starts)]
        good, best = [], np.inf
        for q0 in starts:
            r = least_squares(f, np.clip(q0, lo + eps, hi - eps), bounds=(lo, hi))
            err = float(np.hypot(*(self.grab(r.x) - target)))
            best = min(best, err)
            if err <= tol_cm:
                good.append(r.x)
        if not good:
            return None, "out of reach inside the joint ranges (gets within {:.1f} cm at best)".format(best)
        return min(good, key=lambda q: np.abs(q - q_start).sum()), ""

    def reach(self, target, enc_now):
        """Encoder targets (deg) for the grab point on target, from the encoder model."""
        q, why = self.solve(target, self.q_from_enc(enc_now))
        return (None, why) if q is None else (self.enc_from_q(q), "")

    def correction(self, enc_now, poses, aim):
        """Encoder targets that should put the grab point on aim, starting from the joint
        angles the camera SEES. Returns (targets, slip_deg, why); slip = seen - encoder model.
        Falls back to the encoder model if a link marker is hidden."""
        model = self.q_from_enc(enc_now)
        seen = self.q_seen(poses, near=model)
        if seen is None:
            g = self.grab_seen(poses)
            if g is None:
                return None, None, "markers not seen"
            # nudge the model's aim by the seen miss
            tgt, why = self.reach(self.grab(model) + (np.asarray(aim) - g), enc_now)
            return tgt, None, why
        q, why = self.solve(aim, seen, shift=seen - model)   # the ranges are in ENCODER terms
        if q is None:
            return None, None, why
        tgt = np.asarray(enc_now, float) + (q - seen) / (self.slope * DEG)
        return tgt, np.degrees(seen - model), ""

    # saving --------------------------------------------------------------------------
    def save(self, path=CONFIG):
        d = {"joints": self.joints, "markers": self.markers, "base": self.base.tolist(),
             "pivots": [None if p is None else p.tolist() for p in self.pivots],
             "centres": [c.tolist() for c in self.centres], "slope": self.slope.tolist(),
             "offset": self.offset.tolist(), "ranges": self.ranges,
             "tool": None if self.tool is None else self.tool.tolist(), "info": self.info,
             "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        Path(path).write_text(json.dumps(d, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

    @classmethod
    def load(cls, path=CONFIG):
        if not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        c = cls(d["joints"], d["markers"], d["base"], d["pivots"], d["centres"], d["slope"],
                d["offset"], d["ranges"], d.get("tool"), d.get("info"))
        c.info["saved"] = d.get("saved")
        return c

    def describe(self):
        lines = ["{} joint{}, base at ({:.1f}, {:.1f}) cm".format(self.n, "s" if self.n > 1 else "", *self.base)]
        piv = self.pivots_world(self.q_from_enc(np.zeros(self.n)))
        for k in range(self.n):
            nxt = (piv[k + 1] if k + 1 < self.n
                   else (self.grab(self.q_from_enc(np.zeros(self.n))) if self.tool is not None else None))
            length = "" if nxt is None else ", {:.1f} cm to the {}".format(
                float(np.hypot(*(nxt - piv[k]))), "next joint" if k + 1 < self.n else "grab point")
            lines.append("  joint {} = motor {}: marker {}{}, {:+.2f} joint deg per motor deg, range {:+.0f}..{:+.0f}".format(
                k + 1, self.joints[k], self.markers[k], length, self.slope[k], *self.ranges[k]))
        return "\n".join(lines)


def learn(joints, markers, rows, ranges):
    """Fit the chain. rows: [(encoders (n,), {marker id: pose}, directions (n,))] from
    sweeping each joint alone (others still), up AND back down; directions = which way each
    motor last turned (+1 / -1). With them the dead band is fitted (a link trails its motor
    by half of it) instead of bending the gearing estimate. Raises ValueError when a joint
    cannot be pinned down."""
    n = len(joints)
    enc = np.array([r[0] for r in rows], float)
    dirs = np.array([r[2] if len(r) > 2 else [0] * n for r in rows], float)
    base, pivots, centres, slope, offset, fit_cm, slop, slips = None, [], [], [], [], [], [], []
    for k in range(n):
        parent = None if k == 0 else markers[k - 1]
        use = [i for i, r in enumerate(rows) if markers[k] in r[1] and (parent is None or parent in r[1])]
        if len(use) < 3:
            raise ValueError("joint {} (motor {}): its markers were seen in only {} poses".format(
                k + 1, joints[k], len(use)))
        t, phi = [], []
        for i in use:
            P = rows[i][1]
            child = P[markers[k]]
            if parent is None:
                t.append(child[:2]); phi.append(child[2])
            else:
                par = P[parent]
                t.append(to_local(par, child[:2])); phi.append(child[2] - par[2])
        t, phi = np.array(t), np.array(phi)
        if np.ptp(np.unwrap(np.sort(wrap(phi)))) < 20 * DEG:
            raise ValueError("joint {} (motor {}) turned under 20 deg while learning: cannot find its pivot".format(
                k + 1, joints[k]))
        # pivot: fixed in the parent frame (p) and in the child frame (c): t_i + R(phi_i) c = p
        A = np.vstack([np.c_[np.eye(2), -rot(a)] for a in phi])
        sol, *_ = np.linalg.lstsq(A, t.ravel(), rcond=None)
        p, c = sol[:2], sol[2:]
        res = (A @ sol - t.ravel()).reshape(-1, 2)
        fit_cm.append(float(np.sqrt((res ** 2).sum(1).mean())))
        if k == 0:
            base = p
            pivots.append(None)
        else:
            pivots.append(p)
        centres.append(c)
        # encoder -> angle: straight line through the seen angles (in encoder order)
        e = enc[use, k]
        order = np.argsort(e, kind="stable")
        qa = np.empty_like(phi)
        qa[order] = np.unwrap(wrap(phi[order]))
        if np.ptp(e) < 10:
            raise ValueError("motor {} barely turned while learning".format(joints[k]))
        dk = dirs[use, k]
        if len(set(dk)) > 1:      # both directions seen: angle = a*enc + b - h*direction
            (a, b, h), *_ = np.linalg.lstsq(np.c_[e * DEG, np.ones_like(e), -dk], qa, rcond=None)
        else:
            (a, b), h = np.polyfit(e * DEG, qa, 1), None
        if not 0.05 < abs(a) < 5:
            raise ValueError("motor {}: joint turns {:.2f} deg per motor deg -- not a joint it drives?".format(
                joints[k], a))
        slope.append(a)
        offset.append(float(wrap(b)))
        s = np.degrees(wrap(qa - (a * e * DEG + b)))     # where the link sat vs the encoder model
        slips.append(s.tolist())
        slop.append(float(2 * abs(np.degrees(h))) if h is not None
                    else float(np.percentile(s, 90) - np.percentile(s, 10)))
    ch = Chain(joints, markers, base, pivots, centres, slope, offset, ranges)
    ch.info = {"pivot_fit_cm": fit_cm, "slop_deg": slop, "slip_deg": slips, "poses": len(rows)}
    return ch
