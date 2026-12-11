#!/usr/bin/env python3
"""The learned body (config/arm_model.json) -> a URDF for RViz / MoveIt, plus the arm
geometry that mission_translator.py, simulate_solve.py and simulate_export.py share.

    python simulator/URDF_translator.py                      # -> simulator/generated/ev3_arm.urdf
    python simulator/URDF_translator.py --sync               # copy the robot's arm into simulator/generated/
    python simulator/URDF_translator.py --check              # print the body, write nothing
    python simulator/URDF_translator.py --model data/arm_model_bad_fit_20261204_1621.json -o /tmp/arm.urdf

Where the arm's parameters come from (first one found):
  1. --model FILE
  2. config/arm_model.json: the arm as it is now, written by lab/camera_pick_place.py each
     time the arm learns its body (Dec 10: shoulder D, elbow B, links 14.3 / 14.4 cm)
  3. simulator/generated/arm_model.json: the simulator's copy of 2, made by --sync, so the
     Docker container (which only sees simulator/) simulates the same arm. Re-run --sync
     after the arm learns again.
Besides the body, the simulator uses two things the robot measured:
  - slop (info.slop_deg): how far each link can sit from where its encoder says (dead band
    between motor and link; Dec 10: 18 / 17 deg wide). The arm's outline is widened by what
    half of that band can move each part, so plans keep clear even when the links are off.
  - stalls: where a joint stalled in the runs that used this body (data/camera_pick_place_*).
    A stall is a caution spot, not a new joint limit (Dec 4: the elbow stalled at ~122 with
    the shoulder at -9 three times, then got through on the 4th try, and reached 126-150 at
    other shoulder angles): simulate_solve.py warns when a route passes one.
The joint ranges come from that file too (info.ranges); --shoulder / --elbow override them.
Sizes the camera cannot see (link widths, how far the jaws stick out) are in GEOMETRY below;
override any of them in config/arm_geometry.json, e.g. {"link2_width_cm": 7.0}.

Conventions used by all the simulator scripts:
  - positions: TABLE cm, the camera's frame (from corner marker 0: x towards 1, y towards 2)
  - joints:    ENCODER degrees from home, [shoulder, elbow], as in knowthyself.arm_model
  - URDF:      joint value = g * encoder angle; the motor direction s sits in the joint
               axis, so a URDF joint value maps straight back to an encoder target.
               "world" is corner marker 0 with z up; "table" is the camera frame. Seen from
               above, image-x right / image-y down turns CLOCKWISE, so the table frame's z
               points DOWN into the table (--table-z up if your camera image is mirrored).
"""
import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
ROOT = SIM.parent
MODEL_FILE = ROOT / "config" / "arm_model.json"
GENERATED_MODEL = SIM / "generated" / "arm_model.json"
DATA = ROOT / "data"
GEOMETRY_FILE = ROOT / "config" / "arm_geometry.json"
URDF_OUT = SIM / "generated" / "ev3_arm.urdf"
STALL_WINDOW_DEG = 10.0  # a recorded stall covers the other joint within this many degrees...
STALL_MARGIN_DEG = 2.0   # ...and the stalled joint from this short of where it stopped onwards
SLOP_SHARE = 0.5         # a link sits up to this share of its measured slop band to either side
JOINT_NAMES = ["joint1", "joint2"]   # same names as the MoveIt config / ev3/main.py

GEOMETRY = {
    "link1_width_cm": 6.0,    # beam + elbow motor, seen from above
    "link2_width_cm": 6.0,    # beam + open gripper jaws
    "tool_extra_cm": 4.0,     # the jaws reach this far past the grab point
    "link_height_cm": 3.0,    # visual only
    "arm_height_cm": 5.0,     # link centre-line above the table (visual only)
    "base_radius_cm": 4.0,    # shoulder motor (visual only)
}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class SimArm:
    x0: float               # shoulder axis on the table (cm)
    y0: float
    L1: float               # shoulder -> elbow (cm)
    L2: float               # elbow -> tip marker (cm)
    phi1: float             # joint offsets (rad), as fitted
    phi2: float
    s1: int = 1             # motor directions
    s2: int = 1
    g1: float = 1.0         # joint / motor gear ratios
    g2: float = 1.0
    tool_uv: list = None    # grab point in link 2's frame (cm); None = not taught
    ranges: list = None     # [[lo, hi], [lo, hi]] allowed encoder degrees
    ports: list = None      # real motor ports, shoulder first
    stalls: list = None     # where the real arm stalled: [{"port", "target", "stopped_at", "file"}]
    slop_deg: list = None   # measured dead band per joint, deg (full width)
    geometry: dict = field(default_factory=lambda: dict(GEOMETRY))
    source: str = ""
    saved: str = None       # when the robot learned this body
    rms_cm: float = None

    # -- forward model (same equations as knowthyself.arm_model / selfmodel) --------------
    @property
    def uv(self):
        return np.array(self.tool_uv if self.tool_uv is not None else (self.L2, 0.0), float)

    def angles(self, enc):
        e = np.atleast_2d(np.asarray(enc, float))
        a1 = self.s1 * self.g1 * np.radians(e[:, 0]) + self.phi1
        a2 = a1 + self.s2 * self.g2 * np.radians(e[:, 1]) + self.phi2
        return a1, a2

    def points(self, enc):
        """Encoder degrees (N,2) -> base (2,), elbow / tip marker / grab point (N,2) in cm."""
        a1, a2 = self.angles(enc)
        base = np.array([self.x0, self.y0])
        elbow = base + self.L1 * np.c_[np.cos(a1), np.sin(a1)]
        u, v = self.uv
        grab = elbow + np.c_[u * np.cos(a2) - v * np.sin(a2), u * np.sin(a2) + v * np.cos(a2)]
        tip = elbow + self.L2 * np.c_[np.cos(a2), np.sin(a2)]
        return {"base": base, "elbow": elbow, "tip": tip, "grab": grab, "a1": a1, "a2": a2}

    def slop_rad(self):
        """How far each joint can be off its encoder reading, either way (rad)."""
        return [math.radians(SLOP_SHARE * v) for v in (self.slop_deg or [0.0, 0.0])]

    def capsules(self, enc, carrying=False, object_radius_cm=0.0, slop=True):
        """The arm's outline seen from above: list of (start (N,2), end (N,2), radius cm (N,)).
        slop: widen each part by how far the joints' slop can move it (a point at distance r
        from a joint moves r * angle): link 1 by L1 * d1, link 2 by its far end's distance from
        the shoulder * d1 + its length * d2, the carried object likewise."""
        p = self.points(enc)
        g = self.geometry
        n = len(p["elbow"])
        uv = self.uv
        reach = float(np.hypot(*uv)) + g["tool_extra_cm"]
        th = p["a2"] + math.atan2(uv[1], uv[0])
        end = p["elbow"] + reach * np.c_[np.cos(th), np.sin(th)]
        base = np.broadcast_to(p["base"], (n, 2))
        d1, d2 = self.slop_rad() if slop else (0.0, 0.0)
        r1 = np.full(n, g["link1_width_cm"] / 2 + self.L1 * d1)
        r2 = g["link2_width_cm"] / 2 + np.maximum(self.L1 * d1, np.hypot(*(end - base).T) * d1 + reach * d2)
        caps = [(base, p["elbow"], r1), (p["elbow"], end, r2)]
        if carrying and object_radius_cm > 0:
            r3 = object_radius_cm + np.hypot(*(p["grab"] - base).T) * d1 + float(np.hypot(*uv)) * d2
            caps.append((p["grab"], p["grab"], r3))
        return caps

    # -- inverse --------------------------------------------------------------------------
    def in_range(self, enc, eps=1e-6):
        return all(lo - eps <= v <= hi + eps for v, (lo, hi) in zip(enc, self.ranges))

    def ik(self, target_cm):
        """Encoder [shoulder, elbow] poses putting the grab point on target_cm, inside the
        ranges: ([pose, ...], "") or ([], reason). Both elbow solutions, whole turns tried."""
        uv = self.uv
        base = np.array([self.x0, self.y0])
        target = np.asarray(target_cm, float)
        d = target - base
        r = float(np.hypot(*d))
        L1, Lt = self.L1, float(np.hypot(*uv))
        if not abs(L1 - Lt) <= r <= L1 + Lt:
            return [], "out of reach: {:.1f} cm from the shoulder, the grab point reaches {:.1f}..{:.1f} cm".format(
                r, abs(L1 - Lt), L1 + Lt)
        c = (L1 ** 2 + r ** 2 - Lt ** 2) / (2 * L1 * r)
        alpha = math.acos(max(-1.0, min(1.0, c)))
        heading = math.atan2(d[1], d[0])
        tool_off = math.atan2(uv[1], uv[0])
        raw = []
        for sgn in (1, -1):
            a1 = heading + sgn * alpha
            elbow = base + L1 * np.array([math.cos(a1), math.sin(a1)])
            g = target - elbow
            a2 = math.atan2(g[1], g[0]) - tool_off
            e1 = math.degrees(wrap(a1 - self.phi1)) / (self.s1 * self.g1)
            e2 = math.degrees(wrap(a2 - a1 - self.phi2)) / (self.s2 * self.g2)
            for k1 in (-1, 0, 1):
                for k2 in (-1, 0, 1):
                    raw.append([e1 + k1 * 360.0 / self.g1, e2 + k2 * 360.0 / self.g2])
        ok = []
        for cand in raw:
            if self.in_range(cand) and not any(np.allclose(cand, o, atol=1e-6) for o in ok):
                ok.append(cand)
        if ok:
            return ok, ""

        def over(c):
            return [max(lo - v, v - hi, 0.0) for v, (lo, hi) in zip(c, self.ranges)]
        near = min(raw, key=lambda c: sum(over(c)))
        why = ["{} {:+.0f} (allowed {:.0f}..{:.0f})".format(name, v, lo, hi)
               for name, v, (lo, hi), o in zip(("shoulder", "elbow"), near, self.ranges, over(near)) if o > 0]
        return [], "outside the joint ranges: would need " + " and ".join(why)

    def stalls_hit(self, enc):
        """Recorded stall spots the poses `enc` (N,2) pass through: the other joint within
        STALL_WINDOW_DEG of where it was, the stalled joint at or past the stop."""
        e = np.atleast_2d(np.asarray(enc, float))
        hits = []
        for s in self.stalls or []:
            if s["port"] not in self.ports:
                continue
            k = self.ports.index(s["port"])
            o = 1 - k
            stop, target = s["stopped_at"], s["target"]
            way = 1.0 if target[k] > stop[k] else -1.0
            if np.any((np.abs(e[:, o] - stop[o]) <= STALL_WINDOW_DEG)
                      & (way * (e[:, k] - stop[k]) >= -STALL_MARGIN_DEG)):
                hits.append(s)
        return hits

    def joint_values(self, enc):
        """Encoder degrees [shoulder, elbow] -> URDF joint values {name: rad} (g * encoder)."""
        return {n: math.radians(g * float(e)) for n, g, e in zip(JOINT_NAMES, (self.g1, self.g2), enc)}

    # -- misc -----------------------------------------------------------------------------
    def as_dict(self):
        return asdict(self)

    def describe(self):
        uv = self.uv
        lines = [
            "model     {}{}".format(self.source, "" if self.rms_cm is None else "  (fit RMS {:.1f} cm)".format(self.rms_cm)),
            "shoulder  ({:.1f}, {:.1f}) cm on the table, ports {} (shoulder, elbow)".format(self.x0, self.y0, self.ports),
            "links     shoulder->elbow {:.1f} cm, elbow->tip marker {:.1f} cm".format(self.L1, self.L2),
            "grab      ({:.1f}, {:+.1f}) cm in link 2's frame{}".format(
                uv[0], uv[1], "" if self.tool_uv is not None else "  (NOT taught: using the tip marker)"),
            "reach     {:.1f}..{:.1f} cm from the shoulder".format(abs(self.L1 - np.hypot(*uv)), self.L1 + np.hypot(*uv)),
            "ranges    shoulder {:.0f}..{:.0f}, elbow {:.0f}..{:.0f} encoder deg".format(*self.ranges[0], *self.ranges[1]),
            "motors    directions {:+d}/{:+d}, gears {:g}/{:g}".format(self.s1, self.s2, self.g1, self.g2),
            "slop      {}".format("shoulder {:.0f}, elbow {:.0f} deg wide: the outline is widened by +/- half".format(
                *self.slop_deg) if self.slop_deg else "not measured (outline not widened)"),
            "stalls    {}".format("{} recorded (caution spots)".format(len(self.stalls)) if self.stalls else "none recorded"),
        ]
        if self.saved:
            lines.insert(1, "learned   {}".format(self.saved))
        return "\n".join(lines)


def model_path(model=None):
    """The arm parameters to use: --model, else config/arm_model.json, else the simulator's copy."""
    if model:
        return Path(model)
    for p in (MODEL_FILE, GENERATED_MODEL):
        if p.exists():
            return p
    raise FileNotFoundError("no arm parameters: neither {} nor {} exists. Run "
                            "lab/camera_pick_place.py (the arm learns its body), then "
                            "'python simulator/URDF_translator.py --sync', "
                            "or pass --model".format(MODEL_FILE, GENERATED_MODEL))


def load_arm(model=None, geometry=None, ranges=None):
    """Arm parameters (see model_path) -> SimArm. ranges [[lo, hi], [lo, hi]] overrides
    the ranges stored in the model."""
    path = model_path(model)
    if not path.exists():
        raise FileNotFoundError("no arm parameters at {}".format(path))
    d = json.loads(path.read_text())
    b = d["body"]
    info = d.get("info") or {}
    rng = ranges or info.get("ranges")
    if rng is None:
        raise ValueError("{} has no joint ranges (info.ranges): pass --shoulder LO HI --elbow LO HI".format(path))
    if abs(b.get("beta", 0.0)) > 1e-6:
        print("note: the model's link-2 bend (beta) is ignored, as in knowthyself.arm_model", file=sys.stderr)
    geo = dict(GEOMETRY)
    gpath = Path(geometry) if geometry else GEOMETRY_FILE
    if gpath.exists():
        extra = json.loads(gpath.read_text())
        unknown = sorted(set(extra) - set(GEOMETRY))
        if unknown:
            print("note: {} ignores unknown keys {}".format(gpath, unknown), file=sys.stderr)
        geo.update({k: float(v) for k, v in extra.items() if k in GEOMETRY})
    return SimArm(x0=float(b["x0"]), y0=float(b["y0"]), L1=float(b["L1"]), L2=float(b["L2"]),
                  phi1=float(b["phi1"]), phi2=float(b["phi2"]),
                  s1=int(d.get("s1", 1)), s2=int(d.get("s2", 1)),
                  g1=float(b.get("g1", 1.0)), g2=float(b.get("g2", 1.0)),
                  tool_uv=d.get("tool_uv"), ranges=[[float(lo), float(hi)] for lo, hi in rng],
                  ports=list(d.get("joints") or ["D", "C"]),
                  stalls=info["stalls"] if "stalls" in info else find_stalls(d),
                  slop_deg=info.get("slop_deg"), geometry=geo,
                  source=str(path), saved=d.get("saved"), rms_cm=info.get("rms_cm"))


# ----------------------------------------------------------------------------------------
# Arm parameters from the recorded runs in data/
# ----------------------------------------------------------------------------------------
_STALL = re.compile(r"joint ([A-D](?:,[A-D])*) STALLED on the way to \[([-\d.e]+), ([-\d.e]+)\] "
                    r"\(stopped at \[(-?[\d.]+), (-?[\d.]+)\]")


def _stamp(f):
    """data/camera_pick_place_20261210_193004.json -> '20261210_193004' (sorts by time)."""
    return Path(f).stem.rsplit("_", 2)[-2] + "_" + Path(f).stem.rsplit("_", 1)[-1]


def find_stalls(model, data_dir=DATA):
    """Joint stalls in the recorded runs that used this body: from the run in which it was
    learned (the last learning run before model["saved"]) until the next learning run."""
    files = sorted(Path(data_dir).glob("camera_pick_place_*.json"), key=_stamp)
    if not files or not model.get("saved"):
        return []
    saved = model["saved"].replace("-", "").replace(":", "").replace(" ", "_")
    recs = [(f, json.loads(f.read_text())) for f in files]
    learned = [i for i, (f, r) in enumerate(recs) if (r.get("learn") or {}).get("poses") and _stamp(f) <= saved]
    first = learned[-1] if learned else next((i for i, (f, _) in enumerate(recs) if _stamp(f) >= saved), len(recs))
    joints = model.get("joints")
    stalls = []
    for i, (f, r) in enumerate(recs[first:], first):
        if i > first and (r.get("learn") or {}).get("poses"):
            break                                    # a new body from here on
        if joints and (r.get("args") or {}).get("joints", joints) != joints:
            continue
        for run in r.get("runs") or []:
            m = _STALL.search(run.get("blocked") or "")
            if not m:
                continue
            target = [float(m.group(2)), float(m.group(3))]
            stopped = [float(m.group(4)), float(m.group(5))]
            for port in m.group(1).split(","):
                stalls.append({"file": f.name, "port": port, "target": target, "stopped_at": stopped})
    return stalls


def find_calibration(model, data_dir=DATA):
    """What the robot's logs say about how this body was calibrated (the config file only
    keeps the end result). model: the arm file as a dict (needs "joints", "saved").
    -> {"sweeps": {port: {"min", "min_is_limit", "max", "max_is_limit"}}, "sweeps_file",
        "learn": [{"enc": [..], "seen": {marker id: [x, y] cm}}], "learn_file", "blocked"}
    sweeps: the newest range measurement (lab/robot_test.py stage 1) of the same motors made
    before the body was saved; learn: the poses the arm visited while learning this body
    (lab/camera_pick_place.py), with the markers the camera saw at each."""
    out = {"sweeps": {}, "sweeps_file": None, "learn": [], "learn_file": None, "blocked": []}
    data_dir = Path(data_dir)
    saved = (model.get("saved") or "9999").replace("-", "").replace(":", "").replace(" ", "_")
    joints = model.get("joints") or []
    for f in sorted(data_dir.glob("robot_test_*.json"), key=_stamp, reverse=True):
        if _stamp(f) > saved:
            continue
        r = json.loads(f.read_text())
        rng = (r.get("stages") or {}).get("range")
        if rng and set(rng) == set(joints):
            out["sweeps"], out["sweeps_file"] = rng, f.name
            break
    for f in sorted(data_dir.glob("camera_pick_place_*.json"), key=_stamp, reverse=True):
        if _stamp(f) > saved:
            continue
        r = json.loads(f.read_text())
        learn = r.get("learn") or {}
        if learn.get("poses") and (r.get("args") or {}).get("joints", joints) == joints:
            out["learn"], out["learn_file"] = learn["poses"], f.name
            out["blocked"] = (learn.get("info") or {}).get("blocked") or []
            break
    return out


def sync_from_robot(config=MODEL_FILE, out=GENERATED_MODEL):
    """Copy the robot's arm (config/arm_model.json) + its recorded stalls into the simulator."""
    config = Path(config)
    if not config.exists():
        raise FileNotFoundError("{} does not exist: let the arm learn its body with lab/camera_pick_place.py".format(config))
    model = json.loads(config.read_text())
    model.setdefault("info", {})["stalls"] = find_stalls(model)
    model["info"]["synced_from"] = str(config.relative_to(ROOT) if config.is_relative_to(ROOT) else config)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=2))
    return model, out


# ----------------------------------------------------------------------------------------
# URDF
# ----------------------------------------------------------------------------------------
def _box(length, width, height, yaw, material):
    origin = '<origin xyz="{:.4f} {:.4f} 0" rpy="0 0 {:.4f}"/>'.format(
        0.5 * length * math.cos(yaw), 0.5 * length * math.sin(yaw), yaw)
    geom = '<geometry><box size="{:.4f} {:.4f} {:.4f}"/></geometry>'.format(length, width, height)
    return ('    <visual>{o}{g}<material name="{m}"/></visual>\n'
            '    <collision>{o}{g}</collision>\n').format(o=origin, g=geom, m=material)


def to_urdf(arm, table_z="down"):
    """SimArm -> URDF text (metres, radians). Link and joint names match the existing
    MoveIt config (base_link, link1, link2, tool0, joint1, joint2), so its SRDF still fits."""
    g = arm.geometry
    m = 0.01
    L1, L2 = arm.L1 * m, arm.L2 * m
    u, v = (float(x) * m for x in arm.uv)
    tool_yaw = math.atan2(v, u)
    reach = math.hypot(u, v) + g["tool_extra_cm"] * m
    h, z = g["link_height_cm"] * m, g["arm_height_cm"] * m
    down = table_z == "down"
    up_sign = -1.0 if down else 1.0          # "up" along the table frame's z
    lims = []
    for gi, (lo, hi) in zip((arm.g1, arm.g2), arm.ranges):
        a, b = sorted((gi * lo, gi * hi))
        lims.append((math.radians(a), math.radians(b)))
    return """<?xml version="1.0"?>
<!-- Generated by simulator/URDF_translator.py from {src}. Do not edit: regenerate.
     Joint value = g * encoder angle (rad); the motor direction is the sign of the axis.
     world = corner marker 0, z up. table = camera frame (cm -> m), z {tz}. -->
<robot name="ev3_arm">
  <material name="lego_white"><color rgba="0.92 0.92 0.90 1"/></material>
  <material name="lego_grey"><color rgba="0.55 0.57 0.60 1"/></material>
  <material name="lego_red"><color rgba="0.80 0.10 0.10 1"/></material>

  <link name="world"/>
  <link name="table"/>
  <joint name="world_to_table" type="fixed">
    <parent link="world"/><child link="table"/>
    <origin xyz="0 0 0" rpy="{table_roll:.6f} 0 0"/>
  </joint>

  <link name="base_link">
    <visual><origin xyz="0 0 {base_cz:.4f}"/><geometry><cylinder radius="{base_r:.4f}" length="{z:.4f}"/></geometry><material name="lego_grey"/></visual>
    <collision><origin xyz="0 0 {base_cz:.4f}"/><geometry><cylinder radius="{base_r:.4f}" length="{z:.4f}"/></geometry></collision>
  </link>
  <joint name="table_to_base" type="fixed">
    <parent link="table"/><child link="base_link"/>
    <origin xyz="{x0:.4f} {y0:.4f} {bz:.4f}" rpy="0 0 {phi1:.6f}"/>
  </joint>

  <link name="link1">
{link1}  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0"/>
    <axis xyz="0 0 {s1}"/>
    <limit lower="{lo1:.5f}" upper="{hi1:.5f}" effort="1.0" velocity="1.0"/>
  </joint>

  <link name="link2">
{link2}    <visual><geometry><cylinder radius="{hub:.4f}" length="{h:.4f}"/></geometry><material name="lego_red"/></visual>
  </link>
  <joint name="joint2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="{L1:.4f} 0 0" rpy="0 0 {phi2:.6f}"/>
    <axis xyz="0 0 {s2}"/>
    <limit lower="{lo2:.5f}" upper="{hi2:.5f}" effort="1.0" velocity="1.0"/>
  </joint>

  <!-- grab point (between the open jaws) and the tip marker (ArUco 10) -->
  <link name="tool0"/>
  <joint name="tool_joint" type="fixed">
    <parent link="link2"/><child link="tool0"/>
    <origin xyz="{u:.4f} {v:.4f} 0" rpy="0 0 {tool_yaw:.6f}"/>
  </joint>
  <link name="tip_marker"/>
  <joint name="tip_marker_joint" type="fixed">
    <parent link="link2"/><child link="tip_marker"/>
    <origin xyz="{L2:.4f} 0 0"/>
  </joint>
</robot>
""".format(src=Path(arm.source).name, tz="down (camera image not mirrored)" if down else "up",
           table_roll=math.pi if down else 0.0,
           base_r=g["base_radius_cm"] * m, z=z, base_cz=-up_sign * z / 2,
           x0=arm.x0 * m, y0=arm.y0 * m, bz=up_sign * z, phi1=arm.phi1,
           link1=_box(L1, g["link1_width_cm"] * m, h, 0.0, "lego_white"),
           link2=_box(reach, g["link2_width_cm"] * m, h, tool_yaw, "lego_white"),
           hub=0.6 * g["link2_width_cm"] * m, h=h,
           s1=arm.s1, s2=arm.s2, lo1=lims[0][0], hi1=lims[0][1], lo2=lims[1][0], hi2=lims[1][1],
           L1=L1, L2=L2, phi2=arm.phi2, u=u, v=v, tool_yaw=tool_yaw)


def add_arm_args(ap):
    """Command-line options every simulator script shares for loading the arm."""
    ap.add_argument("--model", help="learned body (default config/arm_model.json)")
    ap.add_argument("--geometry", help="sizes the camera can't see (default config/arm_geometry.json if present)")
    ap.add_argument("--shoulder", nargs=2, type=float, metavar=("LO", "HI"), help="override shoulder range, encoder deg")
    ap.add_argument("--elbow", nargs=2, type=float, metavar=("LO", "HI"), help="override elbow range, encoder deg")


def arm_from_args(args):
    ranges = None
    if args.shoulder or args.elbow:
        if not (args.shoulder and args.elbow):
            raise SystemExit("give both --shoulder and --elbow")
        ranges = [args.shoulder, args.elbow]
    try:
        return load_arm(args.model, args.geometry, ranges)
    except (FileNotFoundError, ValueError, KeyError) as e:
        raise SystemExit("error: {}".format(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_arm_args(ap)
    ap.add_argument("-o", "--output", default=str(URDF_OUT))
    ap.add_argument("--table-z", choices=("down", "up"), default="down",
                    help="direction of the table frame's z (down unless the camera image is mirrored)")
    ap.add_argument("--check", action="store_true", help="only print the body")
    ap.add_argument("--sync", action="store_true",
                    help="copy the robot's arm (config/arm_model.json) and its recorded stalls into "
                         "simulator/generated/arm_model.json, then use that copy")
    args = ap.parse_args()
    if args.sync:
        try:
            model, out = sync_from_robot(args.model or MODEL_FILE)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit("error: {}".format(e))
        print("synced the arm learned {} -> {}".format(model.get("saved"), out))
        for st in model["info"]["stalls"]:
            print("  stall in {}: joint {} stopped at {} on the way to [{:.0f}, {:.0f}] (caution spot)".format(
                st["file"], st["port"], st["stopped_at"], *st["target"]))
        args.model = str(out)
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
