#!/usr/bin/env python3
"""The simulator on the robot's own collision avoidance and reach map.

knowthyself/collide.py is what lab/chain_pick_place.py plans with on the real arm (the arm
as capsules round its learned skeleton, obstacles as capsules, joint-space grid search,
the joint ranges less the slop); knowthyself/reachmap.py is where it says the object can
go (green: reachable and clear of the obstacles from where the arm is; amber: in reach,
but not clear). This module hands the simulator's arm (URDF_translator.ChainArm) and
mission obstacles to them, so the simulation finds the same path, refuses for the same
reason, and shows the same map as the camera window does.

    python simulator/collide_bridge.py MISSION [--model 10-30]   # obstacles as capsules + the reach map

cv2: knowthyself.chain imports it (for the camera, not used here) and reachmap closes the
gaps in its map with it. Without OpenCV (the Mac's python) those few calls are done with
scipy.ndimage instead: pixel for pixel what OpenCV gives (checked against OpenCV 4.5).
"""
import argparse
import contextlib
import math
import sys
import types

import numpy as np

import URDF_translator as ut

DEG = math.pi / 180
# chain_pick_place's --jaw-cm, --gripper-width; its --link-radius is collide.LINK_R (4.3 since Dec 18)
BODY = {"jaw_cm": 3.0, "gripper_width_cm": 8.3}
MARKER_OBSTACLE = {"length_cm": 16.5, "depth_cm": 3.0, "height_cm": 12.0, "across": False}   # its --obstacle-*


# ----------------------------------------------------------------------------------------
# Importing knowthyself
# ----------------------------------------------------------------------------------------
def _cv2_shim():
    """The cv2 calls knowthyself needs off the camera, on scipy.ndimage."""
    from scipy import ndimage

    def getStructuringElement(shape, size):
        """MORPH_ELLIPSE, row by row as OpenCV builds it."""
        w, h = size
        r, c = h // 2, w // 2
        k = np.zeros((h, w), np.uint8)
        for i in range(h):
            dy = i - r
            if abs(dy) <= r:
                dx = int(np.rint(c * math.sqrt((r * r - dy * dy) / (r * r)))) if r else c
                k[i, max(c - dx, 0):min(c + dx + 1, w)] = 1
        return k

    def _out(mask, like):
        return np.where(mask, max(int(np.max(like)), 1), 0).astype(np.uint8)

    def dilate(img, kernel):
        return _out(ndimage.binary_dilation(np.asarray(img) > 0, structure=kernel > 0), img)

    def morphologyEx(img, op, kernel):
        if op != 3:
            raise NotImplementedError("cv2 shim: only MORPH_CLOSE")
        p = max(kernel.shape)                       # pad: cv2 does not erode in from the border
        m = np.pad(np.asarray(img) > 0, p)
        m = ndimage.binary_erosion(ndimage.binary_dilation(m, structure=kernel > 0), structure=kernel > 0)
        return _out(m[p:-p, p:-p], img)

    return types.SimpleNamespace(aruco=types.SimpleNamespace(), MORPH_ELLIPSE=2, MORPH_CLOSE=3,
                                 getStructuringElement=getStructuringElement, dilate=dilate,
                                 morphologyEx=morphologyEx, __shim__=True)


def knowthyself():
    """-> (chain, collide, reachmap) modules from the repo's knowthyself package."""
    if str(ut.ROOT) not in sys.path:
        sys.path.insert(0, str(ut.ROOT))
    try:
        import cv2  # noqa: F401
    except ImportError:
        sys.modules["cv2"] = _cv2_shim()
    from knowthyself import chain, collide, reachmap
    return chain, collide, reachmap


CH, COLLIDE, REACHMAP = knowthyself()


# ----------------------------------------------------------------------------------------
# Arm and obstacles
# ----------------------------------------------------------------------------------------
def chain_of(arm):
    """URDF_translator.ChainArm -> knowthyself.chain.Chain (same numbers, same ranges)."""
    slop = arm.slop_deg or [0.0] * arm.n
    return CH.Chain(arm.joints, arm.markers, arm.base, arm.pivots, arm.centres, arm.slope, arm.offset,
                    [tuple(r) for r in arm.ranges], arm.tool,
                    {"half_slop_rad": [0.5 * v * DEG for v in slop], "slop_deg": list(slop)})


def body_of(arm, mission):
    """The arm's body as chain_pick_place sees it; the carried object is the mission's."""
    b = dict(BODY, **(mission.get("body") or {}))
    return COLLIDE.Body(chain_of(arm), link_r=b.get("link_radius_cm", COLLIDE.LINK_R), jaw_cm=b["jaw_cm"],
                        grip_r=b["gripper_width_cm"] / 2,
                        object_r=mission["object_radius_cm"])


def _box_capsules(ob):
    """A box exactly: its 4 sides (capsules of radius 0) and a core along its long axis
    (so a link wholly inside it still counts as hitting it)."""
    c = np.asarray(ob["center_cm"], float)
    yaw = math.radians(ob["yaw_deg"])
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    hx, hy = (0.5 * s for s in ob["size_cm"])
    corners = [c + sx * hx * u + sy * hy * v for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    out = [COLLIDE.Obstacle(corners[i], corners[(i + 1) % 4], 0.0) for i in range(4)]
    if hx >= hy:
        out.append(COLLIDE.Obstacle(c - (hx - hy) * u, c + (hx - hy) * u, hy))
    else:
        out.append(COLLIDE.Obstacle(c - (hy - hx) * v, c + (hy - hx) * v, hx))
    return out


def capsules_of(ob):
    """One mission obstacle -> [collide.Obstacle]."""
    if ob["type"] == "box":
        return _box_capsules(ob)
    if ob["type"] == "circle":
        c = np.asarray(ob["center_cm"], float)
        return [COLLIDE.Obstacle(c, c, ob["radius_cm"])]
    if ob["type"] == "capsule":
        return [COLLIDE.Obstacle(ob["a_cm"], ob["b_cm"], ob["radius_cm"])]
    if ob["type"] == "markers":        # as chain_pick_place makes them from the markers it sees
        poses = {int(m["id"]): np.array([*m["xy_cm"], math.radians(m["heading_deg"])]) for m in ob["markers"]}
        return COLLIDE.obstacles_from_markers(poses, sorted(poses), ob["length_cm"], ob["depth_cm"], ob["across"])
    raise ValueError("obstacle type {!r}".format(ob["type"]))


def obstacles_of(mission):
    """Every mission obstacle as collide.Obstacle capsules. Also notes the capsules in each
    obstacle (ob["capsules"]: [{a_cm, b_cm, radius_cm, markers}]) for drawing and the
    solution file."""
    out = []
    for ob in mission["obstacles"]:
        caps = capsules_of(ob)
        if ob["type"] in ("markers", "capsule"):
            ob["capsules"] = [{"a_cm": [round(float(v), 3) for v in c.a], "b_cm": [round(float(v), 3) for v in c.b],
                               "radius_cm": round(c.r, 3), "markers": list(c.ids)} for c in caps]
        out += caps
    return out


def capsule_outline(a, b, r, n=32):
    """Points round a capsule (closed), r may be 0 (a line)."""
    ob = COLLIDE.Obstacle(a, b, max(r, 1e-6))
    pts = ob.outline(n)
    return np.vstack([pts, pts[:1]])


# ----------------------------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------------------------
@contextlib.contextmanager
def _goals(qs):
    """collide.plan finds its goal poses from a table point (goal_poses); for a joint
    goal (home, joints_deg) hand it that pose instead, and everything else -- the straight
    move first, the grid, the lazy checks, the shortcut -- is the planner's own."""
    keep = COLLIDE.goal_poses
    COLLIDE.goal_poses = lambda chain, target, q_near, *a, **k: [np.asarray(q, float) for q in qs]
    try:
        yield
    finally:
        COLLIDE.goal_poses = keep


def plan(body, obstacles, q_start, margin, carrying, point=None, q_goal=None, res_deg=2.0):
    """collide.plan to a table point, or to a joint pose. -> (waypoints [q], why)."""
    if q_goal is None:
        return COLLIDE.plan(body, obstacles, q_start, np.asarray(point, float), margin, carrying, res_deg)
    with _goals([q_goal]):
        return COLLIDE.plan(body, obstacles, q_start, None, margin, carrying, res_deg)


def refine(body, obstacles, path, carrying):
    """collide.steps on every move: close to an obstacle a move is cut into small steps,
    so the joints not arriving together cannot cut a corner (what the robot runs)."""
    out = [np.asarray(path[0], float)]
    for a, b in zip(path, path[1:]):
        out += COLLIDE.steps(body, obstacles, a, b, carrying)
    return out


def free_map(body, obstacles, margin, carrying=False, res_deg=2.0):
    """The planner's grid over the joint ranges less the slop: (axes in rad, free)."""
    lo, hi = COLLIDE.bounds(body.chain)
    g = COLLIDE.Grid(body, obstacles, lo, hi, margin, carrying, res_deg)
    return g.axes, g.free


# ----------------------------------------------------------------------------------------
# Reach map
# ----------------------------------------------------------------------------------------
def region(arm, obstacles=(), q_now=None, body=None, margin=1.5, cell_cm=1.0):
    """reachmap.Region of the arm (with obstacles: green and amber parts)."""
    body = body or COLLIDE.Body(chain_of(arm))
    return REACHMAP.Region(body.chain, obstacles, q_now=q_now, body=body, margin=margin, cell_cm=cell_cm)


def region_cells(reg):
    """Region -> {"clear": centres, "blocked": centres} (cm); without obstacles all is clear."""
    def centres(mask):
        rows, cols = np.nonzero(mask)
        return np.c_[cols, rows] * reg.cell + reg.lo_cm
    reach = reg.masks["reach"]
    clear = reg.masks.get("clear", reach)
    return {"clear": centres(clear), "blocked": centres(reach & ~clear)}


def region_summary(reg, arm):
    a = reg.area
    s = "{:.0f} cm2 in reach".format(a["reach"])
    if "clear" in a:
        s += ", {:.0f} cm2 clear of the obstacles from here (green), {:.0f} cm2 in reach but not clear (amber)".format(
            a["clear"], a["reach"] - a["clear"])
    return s + " ({})".format(", ".join("{} {:.0f}..{:.0f}".format(p, *r) for p, r in zip(arm.joints, arm.ranges)))


def main():
    import mission_translator as mt
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mission")
    ap.add_argument("--obstacles", action="append", default=[])
    ut.add_arm_args(ap)
    args = ap.parse_args()
    arm = ut.arm_from_args(args)
    mission = mt.load_mission(args.mission, args.obstacles)
    print("cv2:", "scipy shim" if getattr(sys.modules["cv2"], "__shim__", False) else "OpenCV")
    obs = obstacles_of(mission)
    for o in obs:
        print("  ", o)
    body = body_of(arm, mission)
    q0 = body.chain.q_from_enc(np.zeros(arm.n))
    reg = region(arm, obs, q0, body, mission["padding_cm"])
    print("reach map ({:.1f} s): {}".format(reg.seconds, region_summary(reg, arm)))


if __name__ == "__main__":
    main()
