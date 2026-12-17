#!/usr/bin/env python3
"""The arm the robot learned about itself -> the simulator's arm, and a URDF for RViz.

    python simulator/URDF_translator.py                   # newest learned arm -> simulator/generated/ev3_arm.urdf
    python simulator/URDF_translator.py --list            # every arm the robot has learned
    python simulator/URDF_translator.py --model 10-11-30  # a particular arm (its link markers)
    python simulator/URDF_translator.py --sync            # copy the learned arms into simulator/generated/
    python simulator/URDF_translator.py --check           # print the arm, write nothing

NOTHING about the arm is fixed here: how many joints, which motor port drives which, which
way they turn, the gearing, link lengths and joint ranges all come from the robot's
self-model (knowthyself/chain.py, written by lab/chain_pick_place.py). Rebuild the arm
with 2 or 3 joints, swap the motor cables, and the next learning run gives the simulator
the new arm.

Where the arm comes from (first one found):
  1. --model FILE, or --model 10-30 = config/chain_model_10-30.json (an arm is named by its
     link markers; each arm keeps its own file)
  2. config/chain_model_*.json: the arm the robot learned MOST RECENTLY ("saved")
  3. simulator/generated/chain_model_*.json: the copies --sync makes, for the Docker
     container, which only sees simulator/
The grab point comes from config/grab_point.json (it belongs to the gripper's marker, so
it holds whichever arm the gripper is on), else from the arm file. The gripper motor
(config/gripper.json) is never a joint. Older files still load with --model:
config/arm_model.json (lab/camera_pick_place.py's 2-joint arm) and config/chain_model.json.

Besides the shape, the simulator uses what the robot measured:
  - slop (info.slop_deg): how far each link can sit from where its encoder says. The arm's
    outline is widened by what SLOP_SHARE of that can move each part.
  - stalls: where a joint stalled in the runs that used this arm (data/*_pick_place_*):
    caution spots, not limits.
Sizes the camera cannot see (link widths, how far the jaws stick out) are in GEOMETRY;
override them in config/arm_geometry.json, e.g. {"link_width_cm": 7.0, "link3_width_cm": 5}.

Conventions used by all the simulator scripts:
  - positions: TABLE cm, the camera's frame (from corner marker 0: x towards 1, y towards 2)
  - joints:    ENCODER degrees from home, one per joint, base first, in the order of
               arm.joints (the motor ports)
  - angles:    joint k's angle = slope_k * encoder_k + offset_k, relative to link k-1
               (knowthyself/chain.py); every link's frame is its marker's frame
  - URDF:      joint value = |slope| * encoder angle; the sign of the slope sits in the
               joint axis, so a URDF joint value maps straight back to an encoder target.
               "world" is corner marker 0 with z up; "table" is the camera frame. Seen from
               above, image-x right / image-y down turns CLOCKWISE, so the table frame's z
               points DOWN into the table (--table-z up if your camera image is mirrored).
"""
import argparse
import json
import math
import re
import shutil
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
ROOT = SIM.parent
CONFIG = ROOT / "config"
GENERATED = SIM / "generated"
DATA = ROOT / "data"
GEOMETRY_FILE = CONFIG / "arm_geometry.json"
URDF_OUT = GENERATED / "ev3_arm.urdf"
STALL_WINDOW_DEG = 10.0  # a recorded stall covers the other joints within this many degrees...
STALL_MARGIN_DEG = 2.0   # ...and the stalled joint from this short of where it stopped onwards
SLOP_SHARE = 0.5         # a link sits up to this share of its measured slop band to either side
IK_TOL_CM = 0.3          # a goal counts as reached when the grab point is this close
DEG = math.pi / 180

GEOMETRY = {
    "link_width_cm": 6.0,     # beam + motor, seen from above (any link; linkK_width_cm for one)
    "tool_extra_cm": 4.0,     # the jaws reach this far past the grab point
    "link_height_cm": 3.0,    # visual only
    "arm_height_cm": 5.0,     # link centre-line above the table (visual only)
    "base_radius_cm": 4.0,    # first motor (visual only)
}


def wrap(a):
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


def _rot(c, s, v):
    """Rotate the fixed 2-vector v by angles with cos c, sin s (any shape) -> (..., 2)."""
    return np.stack([c * v[0] - s * v[1], s * v[0] + c * v[1]], -1)


@dataclass
class ChainArm:
    joints: list             # motor ports, base joint first
    markers: list            # the marker on each link
    base: list               # joint 1's pivot on the table (cm)
    pivots: list             # pivots[k], k >= 1: joint k's pivot in link k-1's marker frame (cm)
    centres: list            # centres[k]: joint k's pivot in link k's marker frame (cm)
    slope: list              # joint deg per motor deg (direction x gearing)
    offset: list             # joint angle at encoder 0 (rad)
    ranges: list             # allowed encoder degrees per joint [[lo, hi], ...]
    tool: list = None        # grab point in the last link's marker frame (cm); None = not taught
    tool_source: str = ""
    slop_deg: list = None    # measured dead band per joint, deg (full width)
    stalls: list = None      # where the real arm stalled: [{"port", "target", "stopped_at", "file"}]
    gripper: str = None      # the gripper's motor port (never a joint)
    geometry: dict = field(default_factory=lambda: dict(GEOMETRY))
    source: str = ""
    saved: str = None        # when the robot learned this arm
    fit_cm: list = None      # how well each joint turned about one point while learning
    kind: str = "chain"      # "chain" (self-model) or "arm_model" (converted 2-joint file)

    # -- sizes ------------------------------------------------------------------------------
    @property
    def n(self):
        return len(self.joints)

    @property
    def names(self):
        """URDF joint names: joint1 .. jointN, base first."""
        return ["joint{}".format(k + 1) for k in range(self.n)]

    def label(self, k):
        return "joint {} (motor {})".format(k + 1, self.joints[k])

    def width(self, k):
        return float(self.geometry.get("link{}_width_cm".format(k + 1), self.geometry["link_width_cm"]))

    # -- forward model (knowthyself/chain.py Chain.link_poses, for many poses at once) --------
    def q(self, enc):
        e = np.atleast_2d(np.asarray(enc, float))
        return np.asarray(self.slope) * e * DEG + np.asarray(self.offset)

    def frames(self, enc):
        """Encoder degrees (N, n) -> pivots (N, n, 2), link headings (N, n), marker centres
        (N, n, 2), grab point (N, 2), jaw tips (N, 2), base (2,). Table cm."""
        th = np.cumsum(self.q(enc), axis=1)
        c, s = np.cos(th), np.sin(th)
        N = th.shape[0]
        piv = np.zeros((N, self.n, 2))
        mk = np.zeros((N, self.n, 2))
        for k in range(self.n):
            piv[:, k] = self.base if k == 0 else mk[:, k - 1] + _rot(c[:, k - 1], s[:, k - 1], self.pivots[k])
            mk[:, k] = piv[:, k] - _rot(c[:, k], s[:, k], self.centres[k])
        tool = self.tool if self.tool is not None else [0.0, 0.0]
        grab = mk[:, -1] + _rot(c[:, -1], s[:, -1], tool)
        d = grab - piv[:, -1]
        end = grab + self.geometry["tool_extra_cm"] * d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        return {"pivots": piv, "heading": th, "markers": mk, "grab": grab, "end": end,
                "base": np.asarray(self.base, float)}

    points = frames

    def grab(self, enc):
        return self.frames(enc)["grab"]

    def skeleton(self, enc):
        """One pose -> the polyline base .. each joint .. grab point .. jaw tips (cm)."""
        f = self.frames(enc)
        return np.vstack([f["pivots"][0], f["grab"][0], f["end"][0]])

    def slop_rad(self):
        """How far each joint can be off its encoder reading, either way (rad)."""
        return [SLOP_SHARE * v * DEG for v in (self.slop_deg or [0.0] * self.n)]

    def capsules(self, enc, carrying=False, object_radius_cm=0.0, slop=True):
        """The arm's outline seen from above: [(start (N,2), end (N,2), radius cm (N,))].
        Link k runs from joint k to joint k+1 (the last one to the jaw tips). slop: a point at
        distance r from joint j moves r * (joint j's slop), so each link is widened by the sum
        over the joints before it of its far end's distance from that joint * that slop."""
        f = self.frames(enc)
        P = f["pivots"]
        d = self.slop_rad() if slop else [0.0] * self.n
        caps = []
        for k in range(self.n):
            a = P[:, k]
            b = P[:, k + 1] if k + 1 < self.n else f["end"]
            r = np.full(len(a), self.width(k) / 2)
            for j in range(k + 1):
                if d[j]:
                    r = r + np.maximum(np.linalg.norm(a - P[:, j], axis=-1), np.linalg.norm(b - P[:, j], axis=-1)) * d[j]
            caps.append((a, b, r))
        if carrying and object_radius_cm > 0:
            g = f["grab"]
            r = np.full(len(g), float(object_radius_cm))
            for j in range(self.n):
                r = r + np.linalg.norm(g - P[:, j], axis=-1) * d[j]
            caps.append((g, g, r))
        return caps

    def link_lengths(self):
        """Pivot to pivot, the last link pivot to grab point (cm)."""
        f = self.frames([0.0] * self.n)
        pts = np.vstack([f["pivots"][0], f["grab"][0]])
        return [float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:])]

    def reach_cells(self, cell_cm=1.0, max_samples=6e6, chunk=200000):
        """Where the grab point can go with every joint inside its range: the centres (M, 2)
        of the table cells (cell_cm square) it passes through, sweeping all joints together
        in steps small enough that the far end moves under half a cell. -> (cells, step_deg)"""
        reach = max(sum(self.link_lengths()), 1.0)
        step = math.degrees(0.5 * cell_cm / reach) / max(max(abs(s) for s in self.slope), 1e-3)
        spans = [max(hi - lo, 0.0) for lo, hi in self.ranges]
        while np.prod([s / step + 1 for s in spans]) > max_samples:
            step *= 1.25
        axes = [np.linspace(lo, hi, int(math.ceil((hi - lo) / step)) + 1) for lo, hi in self.ranges]
        total = int(np.prod([len(a) for a in axes]))
        seen = set()
        for start in range(0, total, chunk):
            idx = np.unravel_index(np.arange(start, min(start + chunk, total)), [len(a) for a in axes])
            E = np.stack([a[i] for a, i in zip(axes, idx)], -1)
            g = np.floor(self.grab(E) / cell_cm).astype(np.int64)
            seen.update(map(tuple, np.unique(g, axis=0)))
        cells = (np.array(sorted(seen), float) + 0.5) * cell_cm if seen else np.zeros((0, 2))
        return cells, step

    # -- inverse ----------------------------------------------------------------------------
    def in_range(self, enc, eps=1e-6):
        return len(enc) == self.n and all(lo - eps <= v <= hi + eps for v, (lo, hi) in zip(enc, self.ranges))

    def _solve(self, target, seeds, lo, hi):
        """Least squares from every seed (encoder deg, within lo..hi) -> [(err cm, enc)]."""
        from scipy.optimize import least_squares
        out = []
        for s in seeds:
            s = np.clip(s, lo + 1e-6, hi - 1e-6)
            r = least_squares(lambda e: self.grab(e)[0] - target, s, bounds=(lo, hi), x_scale=30.0)
            out.append((float(np.linalg.norm(self.grab(r.x)[0] - target)), r.x))
        return out

    def ik(self, target_cm, near=None, n_seeds=24, max_out=12):
        """Encoder poses putting the grab point on target_cm inside the ranges, closest to
        `near` first: ([pose, ...], "") or ([], reason). With 2 joints these are the (up to
        two) elbow solutions; with more, a spread of the many that exist."""
        target = np.asarray(target_cm, float)
        lo = np.array([r[0] for r in self.ranges], float)
        hi = np.array([r[1] for r in self.ranges], float)
        g = np.random.default_rng(0)
        seeds = [(lo + hi) / 2] + [g.uniform(lo, hi) for _ in range(n_seeds)]
        if near is not None:
            seeds.insert(0, np.asarray(near, float))
        good = []
        for err, e in self._solve(target, seeds, lo, hi):
            if err <= IK_TOL_CM and not any(np.abs(e - o).max() < 2.0 for o in good):
                good.append(e)
        if good:
            ref = np.asarray(near if near is not None else np.zeros(self.n), float)
            good.sort(key=lambda e: float(np.abs(e - ref).max()))
            return [[float(v) for v in e] for e in good[:max_out]], ""
        # why not: out of reach altogether, or only outside the joint ranges?
        wide = 360.0 / np.maximum(np.abs(np.asarray(self.slope)), 1e-3)
        free = self._solve(target, [g.uniform(-wide, wide) for _ in range(n_seeds)], -wide, wide)
        ok = [e for err, e in free if err <= IK_TOL_CM]
        if not ok:
            d = float(np.linalg.norm(target - np.asarray(self.base)))
            best = min(err for err, _ in free)
            return [], "out of reach: {:.1f} cm from the base, the grab point gets within {:.1f} cm of it at best".format(d, best)

        def over(e):
            return np.maximum(np.maximum(lo - e, e - hi), 0.0)
        near_e = min(ok, key=lambda e: over(e).sum())
        why = ["motor {} {:+.0f} (allowed {:.0f}..{:.0f})".format(p, v, a, b)
               for p, v, a, b, o in zip(self.joints, near_e, lo, hi, over(near_e)) if o > 0]
        return [], "outside the joint ranges: would need " + " and ".join(why)

    def stalls_hit(self, enc):
        """Recorded stall spots the poses `enc` (N, n) pass through: the other joints within
        STALL_WINDOW_DEG of where they were, the stalled joint at or past the stop."""
        e = np.atleast_2d(np.asarray(enc, float))
        hits = []
        for s in self.stalls or []:
            if s["port"] not in self.joints or len(s["stopped_at"]) != self.n:
                continue
            k = self.joints.index(s["port"])
            stop, target = s["stopped_at"], s["target"]
            way = 1.0 if target[k] > stop[k] else -1.0
            others = np.ones(len(e), bool)
            for o in range(self.n):
                if o != k:
                    others &= np.abs(e[:, o] - stop[o]) <= STALL_WINDOW_DEG
            if np.any(others & (way * (e[:, k] - stop[k]) >= -STALL_MARGIN_DEG)):
                hits.append(s)
        return hits

    # -- URDF / misc --------------------------------------------------------------------------
    def joint_values(self, enc):
        """Encoder degrees -> URDF joint values {name: rad} (|slope| * encoder)."""
        return {n: abs(float(s)) * float(e) * DEG for n, s, e in zip(self.names, self.slope, enc)}

    def pose_str(self, enc):
        return ", ".join("{} {:+.0f}".format(p, float(v)) for p, v in zip(self.joints, enc))

    def as_dict(self):
        d = asdict(self)
        d["ports"] = list(self.joints)            # (older solution files called them ports)
        return d

    def describe(self):
        lengths = self.link_lengths()
        lines = [
            "model     {}{}".format(self.source, "" if self.kind == "chain" else "  ({}: converted)".format(self.kind)),
            "learned   {}".format(self.saved or "?"),
            "joints    {}: {}".format(self.n, ", ".join("{} = motor {} (marker {})".format(
                self.label(k).split(" (")[0], p, m) for k, (p, m) in enumerate(zip(self.joints, self.markers)))),
            "gripper   motor {}".format(self.gripper or "? (no config/gripper.json)"),
            "base      ({:.1f}, {:.1f}) cm on the table".format(*self.base),
            "links     {} cm{}".format(" / ".join("{:.1f}".format(v) for v in lengths),
                                       "" if self.tool is not None else " (grab point NOT taught: using the last marker)"),
            "grab      ({:.1f}, {:+.1f}) cm in marker {}'s frame{}".format(
                *(self.tool if self.tool is not None else (0, 0)), self.markers[-1],
                "  ({})".format(self.tool_source) if self.tool_source else ""),
            "reach     up to {:.1f} cm from the base".format(sum(lengths)),
            "ranges    {} encoder deg".format(", ".join("{} {:.0f}..{:.0f}".format(p, *r) for p, r in zip(self.joints, self.ranges))),
            "gearing   {} joint deg per motor deg".format(" / ".join("{:+.2f}".format(s) for s in self.slope)),
            "slop      {}".format(" / ".join("{:.0f}".format(v) for v in self.slop_deg) + " deg wide: the outline is widened by +/- half"
                                  if self.slop_deg else "not measured (outline not widened)"),
            "stalls    {}".format("{} recorded (caution spots)".format(len(self.stalls)) if self.stalls else "none recorded"),
        ]
        if self.gripper and self.gripper in self.joints:
            lines.append("WARNING   the gripper motor {} is also listed as a joint: this arm file is from before "
                         "the gripper moved there".format(self.gripper))
        return "\n".join(lines)


# ----------------------------------------------------------------------------------------
# Finding and loading the arm
# ----------------------------------------------------------------------------------------
def _saved_key(path):
    try:
        return json.loads(Path(path).read_text()).get("saved") or ""
    except (OSError, ValueError):
        return ""


def learned_arms(folder=None):
    """Per-arm self-model files, newest learned first."""
    dirs = [Path(folder)] if folder else [CONFIG, GENERATED]
    for d in dirs:
        files = sorted(d.glob("chain_model_*.json"), key=_saved_key, reverse=True)
        if files:
            return files
    return []


def model_path(model=None):
    """--model FILE / --model 10-11-30, else the arm learned most recently."""
    if model:
        p = Path(model)
        if p.exists():
            return p
        if re.fullmatch(r"\d+(-\d+)*", str(model)):
            for d in (CONFIG, GENERATED):
                q = d / "chain_model_{}.json".format(model)
                if q.exists():
                    return q
        raise FileNotFoundError("no arm '{}': not a file, and no chain_model_{}.json in config/ or "
                                "simulator/generated/ (see --list)".format(model, model))
    files = learned_arms()
    if files:
        return files[0]
    raise FileNotFoundError("no learned arm: no config/chain_model_*.json (let the arm learn itself with "
                            "lab/chain_pick_place.py) and no copies in simulator/generated/ (--sync)")


def _config_file(name):
    for d in (CONFIG, GENERATED):
        if (d / name).exists():
            return d / name
    return None


def gripper_port():
    f = _config_file("gripper.json")
    try:
        return json.loads(f.read_text()).get("port") if f else None
    except (OSError, ValueError):
        return None


def _grab_point(markers, fallback):
    """config/grab_point.json if it is on this arm's last marker, else the arm file's."""
    f = _config_file("grab_point.json")
    if f:
        d = json.loads(f.read_text())
        if int(d.get("marker", -1)) == int(markers[-1]):
            return [float(v) for v in d["uv"]], "{} (taught {})".format(f.name, d.get("saved"))
    if fallback is not None:
        return [float(v) for v in fallback], "arm file"
    return None, ""


def _from_arm_model(d):
    """lab/camera_pick_place.py's 2-joint arm file -> chain form. Link frames at the joints
    (link 2's at the tip marker, 10); angles a1 = s1 g1 e1 + phi1, a2 - a1 = s2 g2 e2 + phi2."""
    b = d["body"]
    if abs(b.get("beta", 0.0)) > 1e-6:
        print("note: the model's link-2 bend (beta) is ignored, as in knowthyself.arm_model", file=sys.stderr)
    L1, L2 = float(b["L1"]), float(b["L2"])
    s = [int(d.get("s1", 1)) * float(b.get("g1", 1.0)), int(d.get("s2", 1)) * float(b.get("g2", 1.0))]
    uv = d.get("tool_uv")
    tool = None if uv is None else [float(uv[0]) - L2, float(uv[1])]
    return dict(joints=list(d.get("joints") or ["D", "C"]), markers=[11, 10],
                base=[float(b["x0"]), float(b["y0"])], pivots=[None, [L1, 0.0]],
                centres=[[0.0, 0.0], [-L2, 0.0]], slope=s, offset=[float(b["phi1"]), float(b["phi2"])],
                tool=tool, kind="arm_model")


def load_arm(model=None, geometry=None, ranges=None):
    """The arm (see model_path) -> ChainArm. ranges: {port: (lo, hi)} overrides the stored ones."""
    path = model_path(model)
    d = json.loads(path.read_text())
    info = d.get("info") or {}
    if "markers" in d:
        p = dict(joints=list(d["joints"]), markers=[int(m) for m in d["markers"]],
                 base=[float(v) for v in d["base"]],
                 pivots=[None if v is None else [float(x) for x in v] for v in d["pivots"]],
                 centres=[[float(x) for x in v] for v in d["centres"]],
                 slope=[float(v) for v in d["slope"]], offset=[float(v) for v in d["offset"]],
                 tool=d.get("tool"), kind="chain")
        rng = d.get("ranges")
    elif "body" in d:
        p = _from_arm_model(d)
        rng = info.get("ranges")
    else:
        raise ValueError("{} is not an arm file (no 'markers' or 'body')".format(path))
    if rng is None:
        raise ValueError("{} has no joint ranges: pass --range PORT LO HI for each joint".format(path))
    rng = [[float(lo), float(hi)] for lo, hi in rng]
    for port, (lo, hi) in (ranges or {}).items():
        if port not in p["joints"]:
            raise ValueError("--range {}: not a joint of this arm (joints: {})".format(port, p["joints"]))
        rng[p["joints"].index(port)] = [float(lo), float(hi)]
    if p["kind"] == "chain":
        p["tool"], tool_source = _grab_point(p["markers"], p["tool"])
    else:
        tool_source = "arm file" if p["tool"] is not None else ""
    geo = dict(GEOMETRY)
    gpath = Path(geometry) if geometry else GEOMETRY_FILE
    if gpath.exists():
        extra = json.loads(gpath.read_text())
        for k, v in extra.items():
            if k in GEOMETRY or re.fullmatch(r"link\d+_width_cm", k):
                geo[k] = float(v)
            else:
                print("note: {} ignores unknown key {}".format(gpath, k), file=sys.stderr)
    return ChainArm(ranges=rng, tool_source=tool_source, slop_deg=info.get("slop_deg"),
                    stalls=info["stalls"] if "stalls" in info else find_stalls(d),
                    gripper=gripper_port(), geometry=geo, source=str(path), saved=d.get("saved"),
                    fit_cm=info.get("pivot_fit_cm"), **p)


# ----------------------------------------------------------------------------------------
# What the robot's logs say (data/): stalls, and how the arm was calibrated
# ----------------------------------------------------------------------------------------
_STALL = re.compile(r"joint ([A-D](?:,[A-D])*) STALLED on the way to \[([^\]]*)\]\s*\(stopped at \[([^\]]*)\]")
_LOGS = ("camera_pick_place_*.json", "chain_pick_place_*.json")


def _stamp(f):
    """data/camera_pick_place_20261210_193004.json -> '20261210_193004' (sorts by time)."""
    return Path(f).stem.rsplit("_", 2)[-2] + "_" + Path(f).stem.rsplit("_", 1)[-1]


def _saved_stamp(model):
    return (model.get("saved") or "9999").replace("-", "").replace(":", "").replace(" ", "_")


def _logs(data_dir=DATA):
    files = [f for pat in _LOGS for f in Path(data_dir).glob(pat)]
    out = []
    for f in sorted(files, key=_stamp):
        try:
            out.append((f, json.loads(f.read_text())))
        except (OSError, ValueError):
            continue
    return out


def _learned_here(rec, model):
    """Did this log learn THIS arm: the same motors and markers? (In any order: learning
    may correct the order discovery found, knowthyself.chain.learn_best.)"""
    learn = rec.get("learn") or {}
    if not (learn.get("poses") or learn.get("rows")):
        return False
    disc = rec.get("discover") or {}
    joints = disc.get("joints") or (rec.get("args") or {}).get("joints")
    if joints is not None and sorted(joints) != sorted(model.get("joints") or joints):
        return False
    if disc.get("markers") is not None and model.get("markers") is not None:
        return sorted(int(m) for m in disc["markers"]) == sorted(int(m) for m in model["markers"])
    return True


def _numbers(s):
    return [float(v) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?", s)]


def find_stalls(model, data_dir=DATA):
    """Joint stalls in the recorded runs that used this arm: from the run in which it was
    learned (the last learning run of it before model["saved"]) until the next learning run."""
    recs = _logs(data_dir)
    if not recs or not model.get("saved"):
        return []
    saved = _saved_stamp(model)
    mine = [i for i, (f, r) in enumerate(recs) if _stamp(f) <= saved and _learned_here(r, model)]
    if not mine:
        return []
    n = len(model.get("joints") or [])
    stalls = []
    for i, (f, r) in enumerate(recs[mine[-1]:], mine[-1]):
        if i > mine[-1] and (r.get("learn") or {}):
            break                                    # learned again from here on
        for run in r.get("runs") or []:
            m = _STALL.search(str(run.get("blocked") or ""))
            if not m:
                continue
            target, stopped = _numbers(m.group(2)), _numbers(m.group(3))
            if len(target) != n or len(stopped) != n:
                continue
            for port in m.group(1).split(","):
                stalls.append({"file": f.name, "port": port, "target": target, "stopped_at": stopped})
    return stalls


def find_calibration(model, data_dir=DATA):
    """How this arm was calibrated, from the logs (the arm file only keeps the result).
    model: the arm file as a dict. -> {
      "discover": {"joints", "markers", "still", "turned_by": {port: {marker: deg}}} or None,
      "learn": [{"enc": [..], "seen": {marker id: [x, y(, heading)]}}], "learn_file",
      "sweeps": {port: {"min", "min_is_limit", "max", "max_is_limit"}}, "sweeps_file"}
    discover / learn: from the run that learned this arm (lab/chain_pick_place.py, or
    lab/camera_pick_place.py for the older 2-joint file); sweeps: the newest range
    measurement of the same motors (lab/robot_test.py stage 1, or simulator/live_calibration.py)."""
    out = {"discover": None, "learn": [], "learn_file": None, "blocked": [], "sweeps": {}, "sweeps_file": None}
    saved = _saved_stamp(model)
    joints = list(model.get("joints") or [])
    for f, r in reversed(_logs(data_dir)):
        if _stamp(f) > saved or not _learned_here(r, model):
            continue
        learn = r["learn"]
        if learn.get("rows"):                         # chain: [encoders, {marker: [x, y, th]}, directions]
            # logged in the order discovery found; the arm file may have a corrected order
            logged = list((r.get("discover") or {}).get("joints") or joints)
            order = [logged.index(p) for p in joints] if sorted(logged) == sorted(joints) else list(range(len(joints)))
            out["learn"] = [{"enc": [row[0][i] for i in order], "seen": row[1]} for row in learn["rows"]]
        else:
            out["learn"] = learn["poses"]
        out["learn_file"] = f.name
        out["blocked"] = (learn.get("info") or {}).get("blocked") or []
        out["discover"] = r.get("discover")
        break
    sweep_logs = [(f, "robot_test") for f in Path(data_dir).glob("robot_test_*.json")]
    sweep_logs += [(f, "live") for f in (SIM / "runs").glob("live_ranges_*.json") if not f.stem.endswith("_fake")]
    for f, kind in sorted(sweep_logs, key=lambda x: "_".join(x[0].stem.split("_")[-2:]), reverse=True):
        stamp = "_".join(f.stem.split("_")[-2:])
        if stamp > saved:
            continue
        r = json.loads(f.read_text())
        rng = (r.get("stages") or {}).get("range") if kind == "robot_test" else r.get("range")
        if rng and set(rng) == set(joints):
            out["sweeps"], out["sweeps_file"] = rng, f.name
            break
    return out


def sync_from_robot(out_dir=GENERATED):
    """Copy every learned arm (+ its recorded stalls), the grab point and the gripper's port
    into simulator/generated/, so the container simulates the same arms."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for f in learned_arms(CONFIG):
        model = json.loads(f.read_text())
        model.setdefault("info", {})["stalls"] = find_stalls(model)
        model["info"]["synced_from"] = str(f.relative_to(ROOT))
        (out_dir / f.name).write_text(json.dumps(model, indent=1))
        done.append((f.name, model))
    for name in ("grab_point.json", "gripper.json"):
        if (CONFIG / name).exists():
            shutil.copy(CONFIG / name, out_dir / name)
    return done


# ----------------------------------------------------------------------------------------
# URDF
# ----------------------------------------------------------------------------------------
def _box(vec, width, height, material):
    """A box from the frame origin to vec (m)."""
    length = math.hypot(*vec)
    yaw = math.atan2(vec[1], vec[0])
    origin = '<origin xyz="{:.4f} {:.4f} 0" rpy="0 0 {:.4f}"/>'.format(vec[0] / 2, vec[1] / 2, yaw)
    geom = '<geometry><box size="{:.4f} {:.4f} {:.4f}"/></geometry>'.format(max(length, 1e-3), width, height)
    return ('    <visual>{o}{g}<material name="{m}"/></visual>\n'
            '    <collision>{o}{g}</collision>\n').format(o=origin, g=geom, m=material)


def to_urdf(arm, table_z="down", show_links=None):
    """ChainArm -> URDF text (metres, radians). Links base_link, link1 .. linkN, joints
    joint1 .. jointN, frames tool0 (grab point) and marker_<id> (each link's marker).
    Link k's frame sits on joint k's pivot, turned with link k (its marker's heading).
    show_links: draw only links 1 .. show_links (the rest keep their joints and frames,
    but no shape: RViz shows the arm as far as it has been found)."""
    g = arm.geometry
    m = 0.01
    h, z = g["link_height_cm"] * m, g["arm_height_cm"] * m
    down = table_z == "down"
    up_sign = -1.0 if down else 1.0          # "up" along the table frame's z
    tool = np.asarray(arm.tool if arm.tool is not None else [0.0, 0.0], float)
    parts = ["""<?xml version="1.0"?>
<!-- Generated by simulator/URDF_translator.py from {src} (learned {saved}). Do not edit: regenerate.
     {n} joints on motors {ports}. Joint value = |slope| * encoder angle (rad); the slope's sign is
     the sign of the axis. world = corner marker 0, z up. table = camera frame (cm -> m), z {tz}. -->
<robot name="ev3_arm">
  <material name="lego_white"><color rgba="0.92 0.92 0.90 1"/></material>
  <material name="lego_grey"><color rgba="0.55 0.57 0.60 1"/></material>
  <material name="lego_red"><color rgba="0.80 0.10 0.10 1"/></material>

  <link name="world"/>
  <link name="table"/>
  <joint name="world_to_table" type="fixed">
    <parent link="world"/><child link="table"/>
    <origin xyz="0 0 0" rpy="{roll:.6f} 0 0"/>
  </joint>
  <link name="base_link">
    <visual><origin xyz="0 0 {bcz:.4f}"/><geometry><cylinder radius="{br:.4f}" length="{z:.4f}"/></geometry><material name="lego_grey"/></visual>
  </link>
  <joint name="table_to_base" type="fixed">
    <parent link="table"/><child link="base_link"/>
    <origin xyz="{x0:.4f} {y0:.4f} {bz:.4f}"/>
  </joint>
""".format(src=Path(arm.source).name, saved=arm.saved, n=arm.n, ports=", ".join(arm.joints),
           tz="down (camera image not mirrored)" if down else "up", roll=math.pi if down else 0.0,
           br=g["base_radius_cm"] * m, z=z, bcz=-up_sign * z / 2,
           x0=arm.base[0] * m, y0=arm.base[1] * m, bz=up_sign * z)]
    for k in range(arm.n):
        shown = show_links is None or k < show_links
        c = np.asarray(arm.centres[k], float)
        if k + 1 < arm.n:
            nxt = np.asarray(arm.pivots[k + 1], float) - c
        else:
            gp = tool - c
            nxt = gp + g["tool_extra_cm"] * gp / max(np.linalg.norm(gp), 1e-9)
        origin = "0 0 0" if k == 0 else "{:.4f} {:.4f} 0".format(*((np.asarray(arm.pivots[k]) - np.asarray(arm.centres[k - 1])) * m))
        s = arm.slope[k]
        a, b = sorted((abs(s) * arm.ranges[k][0] * DEG, abs(s) * arm.ranges[k][1] * DEG))
        parts.append("""
  <link name="link{i}">
{box}{hub_visual}  </link>
  <joint name="joint{i}" type="revolute">
    <!-- motor {port}, marker {mid}, {slope:+.3f} joint deg per motor deg -->
    <parent link="{parent}"/><child link="link{i}"/>
    <origin xyz="{origin}" rpy="0 0 {off:.6f}"/>
    <axis xyz="0 0 {sign}"/>
    <limit lower="{lo:.5f}" upper="{hi:.5f}" effort="1.0" velocity="1.0"/>
  </joint>
  <link name="marker_{mid}"/>
  <joint name="marker_{mid}_joint" type="fixed">
    <parent link="link{i}"/><child link="marker_{mid}"/>
    <origin xyz="{mx:.4f} {my:.4f} 0"/>
  </joint>
""".format(i=k + 1, box=_box(nxt * m, arm.width(k) * m, h, "lego_white") if shown else "",
           port=arm.joints[k], mid=arm.markers[k], slope=s,
           parent="base_link" if k == 0 else "link{}".format(k), origin=origin, off=arm.offset[k],
           sign=1 if s >= 0 else -1, lo=a, hi=b, mx=-c[0] * m, my=-c[1] * m,
           hub_visual='    <visual><geometry><cylinder radius="{:.4f}" length="{:.4f}"/></geometry><material name="{}"/></visual>\n'.format(
               0.6 * arm.width(k) * m, h, "lego_red" if k else "lego_grey") if shown else ""))
    gp = tool - np.asarray(arm.centres[-1], float)
    parts.append("""
  <!-- grab point (between the open jaws) -->
  <link name="tool0"/>
  <joint name="tool_joint" type="fixed">
    <parent link="link{n}"/><child link="tool0"/>
    <origin xyz="{x:.4f} {y:.4f} 0" rpy="0 0 {yaw:.6f}"/>
  </joint>
</robot>
""".format(n=arm.n, x=gp[0] * m, y=gp[1] * m, yaw=math.atan2(gp[1], gp[0])))
    return "".join(parts)


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------
def add_arm_args(ap):
    """Command-line options every simulator script shares for loading the arm."""
    ap.add_argument("--model", help="arm file, or an arm's markers (e.g. 10-11-30); default: the arm learned most recently")
    ap.add_argument("--geometry", help="sizes the camera can't see (default config/arm_geometry.json if present)")
    ap.add_argument("--range", nargs=3, action="append", default=[], metavar=("PORT", "LO", "HI"),
                    help="override a joint's range, encoder deg (repeatable)")


def arm_from_args(args):
    ranges = {p.upper(): (float(lo), float(hi)) for p, lo, hi in getattr(args, "range", None) or []}
    try:
        return load_arm(args.model, args.geometry, ranges)
    except (FileNotFoundError, ValueError, KeyError) as e:
        raise SystemExit("error: {}".format(e))


def quiet_scipy():
    """The container's apt SciPy warns about its NumPy (1.26 instead of < 1.25) but works."""
    warnings.filterwarnings("ignore", message="A NumPy version")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_arm_args(ap)
    ap.add_argument("-o", "--output", default=str(URDF_OUT))
    ap.add_argument("--table-z", choices=("down", "up"), default="down",
                    help="direction of the table frame's z (down unless the camera image is mirrored)")
    ap.add_argument("--check", action="store_true", help="only print the arm")
    ap.add_argument("--list", action="store_true", help="list the arms the robot has learned")
    ap.add_argument("--sync", action="store_true",
                    help="copy the learned arms (+ recorded stalls, grab point, gripper port) into simulator/generated/")
    args = ap.parse_args()
    if args.list:
        files = learned_arms()
        for i, f in enumerate(files):
            d = json.loads(f.read_text())
            print("{} {:<28} {} joint(s) on motors {}, markers {}, learned {}".format(
                "*" if i == 0 else " ", f.name, len(d["joints"]), ",".join(d["joints"]),
                "-".join(str(m) for m in d["markers"]), d.get("saved")))
        print("(* = used unless --model says otherwise)" if files else "no learned arms")
        return
    if args.sync:
        for name, model in sync_from_robot():
            print("synced {} (learned {}, {} stall(s))".format(name, model.get("saved"), len(model["info"]["stalls"])))
        print("-> {}".format(GENERATED))
    arm = arm_from_args(args)
    print(arm.describe())
    if args.check:
        return
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_urdf(arm, args.table_z))
    print("wrote", out)


if __name__ == "__main__":
    main()
