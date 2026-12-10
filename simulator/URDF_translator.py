#!/usr/bin/env python3
"""The learned body (config/arm_model.json) -> a URDF for RViz / MoveIt, plus the arm
geometry that mission_translator.py, simulate_solve.py and simulate_export.py share.

    python simulator/URDF_translator.py                      # -> simulator/generated/ev3_arm.urdf
    python simulator/URDF_translator.py --check              # print the body, write nothing
    python simulator/URDF_translator.py --model data/arm_model_bad_fit_20261204_1621.json -o /tmp/arm.urdf

config/arm_model.json is written by lab/camera_pick_place.py (knowthyself.arm_model.Arm.save).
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
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
ROOT = SIM.parent
MODEL_FILE = ROOT / "config" / "arm_model.json"
GEOMETRY_FILE = ROOT / "config" / "arm_geometry.json"
URDF_OUT = SIM / "generated" / "ev3_arm.urdf"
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
    geometry: dict = field(default_factory=lambda: dict(GEOMETRY))
    source: str = ""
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

    def capsules(self, enc, carrying=False, object_radius_cm=0.0):
        """The arm's outline seen from above: list of (start (N,2), end (N,2), radius cm)."""
        p = self.points(enc)
        g = self.geometry
        n = len(p["elbow"])
        uv = self.uv
        reach = float(np.hypot(*uv)) + g["tool_extra_cm"]
        th = p["a2"] + math.atan2(uv[1], uv[0])
        end = p["elbow"] + reach * np.c_[np.cos(th), np.sin(th)]
        caps = [(np.broadcast_to(p["base"], (n, 2)), p["elbow"], g["link1_width_cm"] / 2),
                (p["elbow"], end, g["link2_width_cm"] / 2)]
        if carrying and object_radius_cm > 0:
            caps.append((p["grab"], p["grab"], object_radius_cm))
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
        ]
        return "\n".join(lines)


def load_arm(model=None, geometry=None, ranges=None):
    """config/arm_model.json (or `model`) -> SimArm. ranges [[lo, hi], [lo, hi]] overrides
    the ranges stored in the model."""
    path = Path(model) if model else MODEL_FILE
    if not path.exists():
        raise FileNotFoundError("no learned body at {}: run lab/camera_pick_place.py first "
                                "(it saves config/arm_model.json), or pass --model".format(path))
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
                  ports=list(d.get("joints") or ["D", "C"]), geometry=geo,
                  source=str(path), rms_cm=info.get("rms_cm"))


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
    args = ap.parse_args()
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
