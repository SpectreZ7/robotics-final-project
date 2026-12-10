"""Pick and place with an arm of ANY number of joints: the arm finds out for itself how
many joints it has, which motor drives which, how far each turns, and its shape.

    python lab/chain_pick_place.py <brick-addr> --camera 1
    python lab/chain_pick_place.py <brick-addr> --camera 1 --relearn --reteach
    python lab/chain_pick_place.py <brick-addr> --camera 1 --range B 0 140   (skip measuring B)

Needs: both camera calibrations (table + arm plane), the gripper calibration
(lab/gripper_jog.py: that motor is the gripper, every other motor may be a joint), and ONE
MARKER ON EACH LINK, flat, any id below 20 except the corner ids (heights in
config/workspace.json marker_heights_cm; unknown ids are taken to be at arm_plane_cm).

Steps (model saved to config/chain_model.json; lab/camera_pick_place.py is untouched):
  1. home       arm limp, you put it in its home pose, every motor count := 0
  2. discover   each motor in turn turns a little (--wiggle deg) and back; the camera sees
                which markers moved -> number of joints, their order, marker per link
  3. ranges     each joint, slowly, each way until it stops (robot_test's sweep)
  4. learn      each joint alone through its range; pivots, gearing, offsets, slop
  5. teach      (once; --reteach) jog the OPEN jaws around the object, Enter
  6. fetch      object (marker 31) -> destination (marker 12), corrected by the camera
Ctrl-C brakes everything. Results: data/chain_pick_place_<time>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))
from knowthyself import vision  # noqa: E402  (before cv2: sets a camera option)
from knowthyself import arm_model as am  # noqa: E402
from knowthyself import chain as ch  # noqa: E402
from knowthyself import gripper as gripper_mod  # noqa: E402
from knowthyself.brick_client import Brick  # noqa: E402
import robot_test as rt  # noqa: E402
import camera_pick_place as cpp  # noqa: E402  (Camera window, constants)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

APPROACH_CM = 6.0
GOOD_CM = 1.0
HELD_CM = 6.0
CORRECTIONS = 4
LEARN_POSES = 5        # per joint: up through the range at these, then back down through them
MAX_PIVOT_FIT_CM = 1.0
RETRIES, PROGRESS_DEG = 3, 3


class PoseCamera(cpp.Camera):
    """cpp.Camera plus each marker's heading, not just its centre."""

    def __init__(self, index, planes, corner_ids=(0, 1, 2, 3)):
        super().__init__(index, planes)
        self.corner_ids = set(corner_ids)

    def look_poses(self, n=8, heights=None):
        """{id: (x, y, heading)} in table cm / rad, from the median corners over n frames."""
        for _ in range(3):
            self.cap.read()
        seen = {}
        for _ in range(n):
            ok, frame = self.cap.read()
            if not ok:
                continue
            self.frame = frame
            _, corners, ids = vision.detect(self.det, frame)
            if ids is None or not len(ids):
                continue
            for c, i in zip(corners, ids.flatten()):
                seen.setdefault(int(i), []).append(np.asarray(c, float).reshape(4, 2))
            cv2.aruco.drawDetectedMarkers(self.frame, corners, ids)
        out = {}
        for mid, cs in seen.items():
            if len(cs) < max(2, n // 3):
                continue
            h = (heights or {}).get(mid)
            if h is None:
                h = 0.0 if mid in self.corner_ids else self.planes.heights.get(mid, self.planes.h1)
            out[mid] = ch.marker_pose(self.planes, np.median(np.array(cs), axis=0), h)
        return out


def encoders(brick, joints):
    pos = brick.positions(joints)
    return [pos[p] for p in joints]


def move_enc(brick, joints, target, dps, ranges=None):
    """Move joints to encoder targets (clipped to ranges); retry a stick-slip stall while
    it keeps gaining ground, raise rt.Stop when blocked."""
    target = [float(v) for v in target]
    if ranges is not None:
        target = [min(max(v, lo), hi) for v, (lo, hi) in zip(target, ranges)]
    last_gap = max(abs(t - n) for t, n in zip(target, encoders(brick, joints)))
    for attempt in range(RETRIES + 1):
        try:
            return rt.move_joints(brick, joints, target, dps)
        except rt.Stop:
            gap = max(abs(t - n) for t, n in zip(target, encoders(brick, joints)))
            if attempt == RETRIES or last_gap - gap < PROGRESS_DEG:
                raise
            last_gap = gap


def arm_ids(poses, skip):
    return {i for i in poses if i not in skip}


# ----------------------------------------------------------------------------
# 2-4: discover, ranges, learn
# ----------------------------------------------------------------------------
def discover_arm(brick, cam, ports, dps, wiggle, skip_ids):
    """Turn each motor alone by `wiggle` deg (the other way if blocked) and back."""
    moved_by = {}
    for p in ports:
        before = cam.look_poses()
        start = encoders(brick, [p])[0]
        went = 0
        for d in (1, -1):
            try:
                move_enc(brick, [p], [start + d * wiggle], dps)
                went = d
                break
            except rt.Stop:
                brick.stop()
                move_enc(brick, [p], [start], dps)
        after = cam.look_poses() if went else before
        if went:
            move_enc(brick, [p], [start], dps)
        moved_by[p] = ch.moved(before, after, min_cm=4.0, min_deg=8.0) & (arm_ids(before, skip_ids))
        print("   motor {}: {}".format(p, "blocked both ways" if not went else
                                       "moved markers {}".format(sorted(moved_by[p])) if moved_by[p]
                                       else "moved no marker"))
    return ch.discover(moved_by)


def measure_ranges(brick, joints, given):
    out = []
    for p in joints:
        if p in given:
            out.append(given[p])
            print("   {}: {:+.0f} .. {:+.0f} (given)".format(p, *given[p]))
            continue
        lo, lo_hit = rt.sweep(brick, p, -1)
        hi, hi_hit = rt.sweep(brick, p, +1)
        r = (min(lo + rt.MARGIN if lo_hit else lo, 0), max(hi - rt.MARGIN if hi_hit else hi, 0))
        print("   {}: stopped at {:+d}{} / {:+d}{} -> uses {:+.0f} .. {:+.0f}".format(
            p, lo, " (limit)" if lo_hit else "", hi, " (limit)" if hi_hit else "", *r))
        out.append(tuple(float(v) for v in r))
    return out


def learn_arm(brick, cam, joints, markers, ranges, dps, n_poses=LEARN_POSES):
    """Each joint alone up through its range and back down (the others at home), looking
    at every pose. Both directions, so the fit can tell gearing from slop."""
    rows, blocked = [], []
    last_dir = [0] * len(joints)
    for k, p in enumerate(joints):
        lo, hi = ranges[k]
        up = np.linspace(lo, hi, n_poses)
        down = up[:-1][::-1]      # same spots coming back: full steps, so the link turns back too
        for v in np.r_[up, down]:
            pose = [0.0] * len(joints)
            pose[k] = float(v)
            before = encoders(brick, joints)
            try:
                move_enc(brick, joints, pose, dps)
            except rt.Stop:
                brick.stop()
                blocked.append(pose)
                print("   {}: BLOCKED, skipped".format(rt.pose_str(joints, pose)))
                continue
            for j, (t, b) in enumerate(zip(pose, before)):
                if abs(t - b) >= 1:
                    last_dir[j] = 1 if t > b else -1
            time.sleep(0.4)
            poses = cam.look_poses()
            enc = encoders(brick, joints)
            rows.append((enc, {m: poses[m] for m in markers if m in poses}, list(last_dir)))
            hidden = [m for m in markers if m not in poses]
            print("   {}{}".format(rt.pose_str(joints, enc), "   NOT SEEN: {}".format(hidden) if hidden else ""))
            cam.show(text="learning joint {} ({})".format(k + 1, p))
        before = encoders(brick, joints)
        move_enc(brick, joints, [0.0] * len(joints), dps)
        for j, b in enumerate(before):
            if abs(b) >= 1:
                last_dir[j] = 1 if b < 0 else -1
    model = ch.learn(joints, markers, rows, ranges)
    model.info["blocked"] = blocked
    return model, rows


# ----------------------------------------------------------------------------
# 5-6: teach, go
# ----------------------------------------------------------------------------
JOG_KEYS = ["ad", "jl", "zc", "uo", "fh", "vn"]


def jog(brick, joints, ranges, name):
    """Jog any number of joints: per joint a key pair (- / +), a number = step size,
    one number per joint = go there, Enter = done."""
    keys = {}
    for k, p in enumerate(joints[:len(JOG_KEYS)]):
        keys[JOG_KEYS[k][0]] = (k, -1)
        keys[JOG_KEYS[k][1]] = (k, 1)
    step = 5
    print("   Jog to the {} spot: {}; a number = step (now {}); {} numbers = go there; Enter = done".format(
        name, ", ".join("{}/{} = {} -/+".format(JOG_KEYS[k][0], JOG_KEYS[k][1], p) for k, p in enumerate(joints)),
        step, len(joints)))
    while True:
        here = encoders(brick, joints)
        raw = input("   {} at {} > ".format(name, rt.pose_str(joints, here))).strip().lower()
        if not raw:
            return here
        nums = raw.replace(",", " ").split()
        target = list(here)
        try:
            if len(nums) == 1 and nums[0].lstrip("+-").isdigit():
                step = max(1, abs(int(nums[0])))
                continue
            if len(nums) == len(joints):
                target = [float(v) for v in nums]
            elif all(c in keys for c in raw):
                for c in raw:
                    k, s = keys[c]
                    target[k] += s * step
            else:
                print("   unknown command")
                continue
        except ValueError:
            print("   unknown command")
            continue
        try:
            move_enc(brick, joints, target, rt.JOG_DPS, ranges)
        except rt.Stop as e:
            print("   {} -- stopped, carry on".format(e))


def go(brick, cam, model, target, dps, label, correct=True, carrying=None, heights=None, log=None):
    """Grab point to target (cm), then check with the camera and correct. Returns the
    measured error (cm) or None if it could not be checked."""
    joints = model.joints
    target = np.asarray(target, float)
    tgt, why = model.reach(target, encoders(brick, joints))
    if tgt is None:
        raise rt.Stop("{}: {}".format(label, why))
    move_enc(brick, joints, tgt, dps, model.ranges)
    err = None
    for k in range(CORRECTIONS + 1):
        time.sleep(0.3)
        poses = cam.look_poses(heights=heights)
        enc = encoders(brick, joints)
        grab = model.grab_seen(poses)
        if grab is None:
            print("   ({}: marker {} not seen, cannot check the position)".format(label, model.markers[-1]))
            return err
        point, aim, what = grab, target, "grab point"
        if carrying is not None and carrying in poses and np.hypot(*(poses[carrying][:2] - grab)) < HELD_CM:
            point, what = np.asarray(poses[carrying][:2]), "object"
            aim = target + (grab - point)
        err = float(np.hypot(*(target - point)))
        cam.show(extra=[(label, target, 0, (0, 0, 255)), ("grab (seen)", grab, 0, (255, 0, 255))],
                 text="{}: {} {:.1f} cm off".format(label, what, err))
        row = {"label": label, "try": k, "enc": list(enc), "what": what, "seen_cm": point.tolist(),
               "target_cm": target.tolist(), "err_cm": err}
        if log is not None:
            log.append(row)
        if not correct or err <= GOOD_CM or k == CORRECTIONS:
            break
        new, slip, why = model.correction(enc, poses, aim)
        row["slip_deg"] = None if slip is None else list(slip)
        if new is None:
            print("   ({}: correction not possible: {})".format(label, why))
            break
        print("   {}: {} {:.1f} cm off{}, correcting".format(
            label, what, err, "" if slip is None else " (joints {} deg from their encoders)".format(
                " / ".join("{:+.0f}".format(s) for s in slip))))
        move_enc(brick, joints, new, dps, model.ranges)
    return err


def behind(model, brick, target):
    """A point APPROACH_CM back from target along the line last joint -> grab point."""
    tgt, _ = model.reach(target, encoders(brick, model.joints))
    if tgt is None:
        return None
    q = model.q_from_enc(tgt)
    d = np.asarray(target, float) - model.pivots_world(q)[-1]
    return np.asarray(target, float) - APPROACH_CM * d / max(np.hypot(*d), 1e-9)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--object", type=int, default=31)
    ap.add_argument("--dest", type=int, default=12)
    ap.add_argument("--object-height", type=float, default=11.0)
    ap.add_argument("--dps", type=float, default=30)
    ap.add_argument("--grip-duty", type=int, default=50)
    ap.add_argument("--wiggle", type=float, default=35,
                    help="deg each motor turns to discover what it moves (must beat the slop, ~18 deg Dec 4)")
    ap.add_argument("--range", nargs=3, action="append", default=[], metavar=("PORT", "LO", "HI"),
                    help="a joint's range instead of measuring it (repeat per joint)")
    ap.add_argument("--relearn", action="store_true")
    ap.add_argument("--reteach", action="store_true")
    args = ap.parse_args()
    rt.STALL_S = 1.0
    given = {p.upper(): (float(lo), float(hi)) for p, lo, hi in args.range}
    heights = {args.object: args.object_height, args.dest: 0.0}
    ws = vision.load_workspace()
    corner_ids = [int(k) for k in ws["corners_cm"]]
    skip_ids = set(corner_ids) | {args.object, args.dest}
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "runs": []}
    out = ROOT / "data" / "chain_pick_place_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))

    cam = PoseCamera(args.camera, am.Planes(ws), corner_ids)
    try:
        with Brick(args.host, args.port) as brick:
            found = brick.scan()
            grip = gripper_mod.Gripper(brick, duty=args.grip_duty)
            if grip.port not in found:
                raise SystemExit("gripper motor {} (config/gripper.json) not found: {}".format(grip.port, found))
            ports = sorted(p for p in found if p != grip.port)
            print("Motors: {}. Gripper: {}. Possible joints: {}".format(found, grip.port, ports))
            model = None if args.relearn else ch.Chain.load()
            try:
                if model is not None and not set(model.joints) <= set(ports):
                    print("The saved arm used motors {}, not all plugged in now: learning again.".format(model.joints))
                    model = None
                if model is not None:
                    print("Saved arm ({}):\n{}".format(model.info.get("saved"), model.describe()))
                    if input("Arm NOT re-homed and brick NOT rebooted since then? [y/N] ").strip().lower() != "y":
                        tool, model = model.tool, None
                    else:
                        tool = model.tool
                else:
                    old = ch.Chain.load()
                    tool = None if old is None or args.reteach else old.tool
                if model is None:
                    brick.coast()
                    input("\n1) Put the arm in its HOME pose, clear the table around it, then Enter ")
                    brick.reset(ports)
                    print("\n2) Finding my joints: each motor turns {:.0f} deg and back".format(args.wiggle))
                    try:
                        joints, markers, still = discover_arm(brick, cam, ports, args.dps, args.wiggle, skip_ids)
                    except ValueError as e:
                        raise rt.Stop("could not work out the arm: {}".format(e))
                    print("   {} joint(s), shoulder first: {}; their link markers: {}{}".format(
                        len(joints), joints, markers,
                        "; motors {} moved nothing (not joints)".format(still) if still else ""))
                    record["discover"] = {"joints": joints, "markers": markers, "still": still}
                    print("\n3) Joint ranges (slowly, each way until it stops)")
                    ranges = measure_ranges(brick, joints, given)
                    print("\n4) Learning my shape: each joint alone through its range")
                    try:
                        model, rows = learn_arm(brick, cam, joints, markers, ranges, args.dps)
                    except ValueError as e:
                        raise rt.Stop("could not learn the shape: {}".format(e))
                    model.tool = tool
                    record["learn"] = {"rows": [[r[0], {str(k): v for k, v in r[1].items()}, r[2]] for r in rows],
                                       "info": model.info}
                    print(model.describe())
                    print("   pivot fit (cm): {}   slop (deg): {}".format(
                        " / ".join("{:.2f}".format(v) for v in model.info["pivot_fit_cm"]),
                        " / ".join("{:.0f}".format(v) for v in model.info["slop_deg"])))
                    if max(model.info["pivot_fit_cm"]) > MAX_PIVOT_FIT_CM:
                        print("   A joint does not turn about one point (want under {} cm): a loose or "
                              "tilted marker, or a wrong marker height?".format(MAX_PIVOT_FIT_CM))
                        if input("   Use it anyway? [y/N] ").strip().lower() != "y":
                            raise rt.Stop("shape fit too rough: not saved")
                    model.save()

                # 5. Teach -----------------------------------------------------------------------
                if model.tool is None or args.reteach:
                    grip.open()
                    move_enc(brick, model.joints, [0.0] * model.n, args.dps)
                    input("\n5) Put the object (marker {} on top) where the arm can reach, then Enter ".format(args.object))
                    poses = cam.look_poses(heights=heights)
                    if args.object not in poses:
                        raise rt.Stop("object marker {} not seen".format(args.object))
                    obj = poses[args.object][:2]
                    print("   object at ({:.1f}, {:.1f}) cm. Jog the OPEN jaws around it.".format(*obj))
                    jog(brick, model.joints, model.ranges, "GRAB")
                    time.sleep(0.3)
                    poses = cam.look_poses(heights=heights)
                    last = poses.get(model.markers[-1])
                    if last is None:
                        raise rt.Stop("marker {} (last link) not seen at the grab pose".format(model.markers[-1]))
                    model.tool = ch.to_local(last, obj)
                    if np.hypot(*model.tool) > 30:
                        raise rt.Stop("the object is {:.0f} cm from the last link's marker: not between the jaws?".format(
                            np.hypot(*model.tool)))
                    model.save()
                    print("   grab point taught: ({:.1f}, {:.1f}) cm in marker {}'s frame".format(
                        *model.tool, model.markers[-1]))
                    record["teach"] = {"object_cm": list(obj), "tool": model.tool.tolist()}
                    move_enc(brick, model.joints, [0.0] * model.n, args.dps)

                # 6. Fetch -----------------------------------------------------------------------
                while True:
                    cam.look_poses()
                    cam.show(text="ready")
                    cmd = input("\n6) Put the object (marker {}) and the destination marker ({}) down, "
                                "then Enter (q = quit) ".format(args.object, args.dest)).strip().lower()
                    if cmd == "q":
                        break
                    poses = cam.look_poses(heights=heights)
                    missing = [str(m) for m in (args.object, args.dest) if m not in poses]
                    if missing:
                        print("   not seen: marker " + ", ".join(missing))
                        continue
                    obj, dest = poses[args.object][:2], poses[args.dest][:2]
                    run = {"object_cm": obj.tolist(), "dest_cm": dest.tolist(), "steps": [], "checks": []}
                    record["runs"].append(run)
                    enc0 = encoders(brick, model.joints)
                    refused = [(name, model.reach(p, enc0)[1]) for name, p in (("object", obj), ("destination", dest))
                               if model.reach(p, enc0)[0] is None]
                    if refused:
                        run["refused"] = "; ".join("{}: {}".format(*r) for r in refused)
                        print("   REFUSED: " + run["refused"])
                        continue
                    kw = dict(heights=heights, log=run["checks"])
                    try:
                        grip.open()
                        pre = behind(model, brick, obj)
                        if pre is not None and model.reach(pre, encoders(brick, model.joints))[0] is not None:
                            go(brick, cam, model, pre, args.dps, "approach", **kw)
                        err = go(brick, cam, model, obj, args.dps, "object", **kw)
                        run["steps"].append(["at object", err])
                        c = grip.close()
                        held = ("DID NOT MOVE (raise --grip-duty)" if c["did_not_move"]
                                else "holding something" if c["gripped"] else "closed fully: missed it?")
                        run["steps"].append(["grip", held])
                        print("   gripper: " + held)
                        err = go(brick, cam, model, dest, args.dps, "destination", carrying=args.object, **kw)
                        run["steps"].append(["at destination", err])
                        grip.open()
                        back = behind(model, brick, dest)
                        if back is not None and model.reach(back, encoders(brick, model.joints))[0] is not None:
                            go(brick, cam, model, back, args.dps, "back off", correct=False, **kw)
                        move_enc(brick, model.joints, [0.0] * model.n, args.dps)
                        poses = cam.look_poses(heights=heights)
                        if args.object in poses:
                            run["placed_off_cm"] = float(np.hypot(*(poses[args.object][:2] - dest)))
                            print("   DONE: object is {:.1f} cm from the destination marker".format(run["placed_off_cm"]))
                    except rt.Stop as e:
                        brick.stop()
                        print("   BLOCKED: {} -- going home".format(e))
                        run["blocked"] = str(e)
                        move_enc(brick, model.joints, [0.0] * model.n, args.dps)
            except rt.Stop as e:
                brick.stop()
                print("\nSTOPPED: {}".format(e))
                record["stopped"] = str(e)
            except KeyboardInterrupt:
                brick.stop()
                print("\nStopped (Ctrl-C).")
            brick.coast()
    finally:
        cam.close()
        out.write_text(json.dumps(record, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print("Saved {}".format(out.relative_to(ROOT)))


if __name__ == "__main__":
    main()
