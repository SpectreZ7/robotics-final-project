"""Camera-guided pick and place: the arm learns its own body from the camera, then
fetches an object (marker 31 on top) and brings it to a destination (marker 12, flat).

    python lab/camera_pick_place.py <brick-addr> --camera 1 --object-height 13
    python lab/camera_pick_place.py <brick-addr> --camera 1 --relearn --reteach

Needs: both camera calibrations (lab/calibrate_table.py, and --name arm), the gripper
calibration (lab/gripper_jog.py), markers 11 on the elbow and 10 at the tip.

Steps:
  1. home      (skipped if the saved model's encoder zero is still valid) arm limp, you
               put it in its home pose, both joint counts := 0
  2. learn     the arm visits ~15 poses; at each the camera sees the elbow and tip markers;
               arm_model.learn_seen fits the body's SHAPE from the camera alone (circles),
               then the encoder offsets, and prints the SLOP: how far each link sits from
               its encoder (Dec 4: ~17 deg shoulder, ~19 deg elbow = 5-10 cm at the grab
               point, the cause of the misses) -> config/arm_model.json.
  3. teach     (once; --reteach to redo) the grab point: the arm stays still with its jaws
               open, you set the object between them, Enter (--teach-by-jog: jog the jaws
               around the object instead). Stored relative to link 2, so it survives
               re-homing; refined from the camera after every successful grip.
  4. fetch     put the object and the destination marker anywhere; Enter. The arm opens,
               comes in from behind the object, checks itself with the camera (up to 4
               corrections, from the SEEN link angles, never the encoders), closes, carries
               the object to the destination -- now steering by the object's own marker --
               opens, backs off. Repeats until you type q. Every check is saved per run.

A spot the arm cannot reach (or only outside the allowed joint ranges) is refused with
the reason. Ctrl-C brakes everything. Results: data/camera_pick_place_<time>.json.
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
from knowthyself import gripper as gripper_mod  # noqa: E402
from knowthyself.brick_client import Brick  # noqa: E402
import robot_test as rt  # noqa: E402  (move_joints, teach, Stop)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

APPROACH_CM = 6.0      # come in towards the object from this far behind it
GOOD_CM = 1.0          # grab point within this of the target: no correction needed
HELD_CM = 6.0          # object marker this close to the grab point while carrying = it is held
CORRECTIONS = 4        # camera check + correct, up to this many times (dead band: a turn back
                       # may first only take up the slack)
WINDOW = "Know Thyself: camera (q in the terminal to stop)"


class Camera:
    """Webcam + marker detection in table cm, with a live window."""

    def __init__(self, index, planes):
        ws = vision.load_workspace()
        self.cap = vision.open_camera(index)
        self.det = vision.make_detector(ws["aruco_dict"])
        self.planes = planes
        self.frame = None

    def look(self, n=8, heights=None):
        """Median marker centres over n frames -> {id: cm}. heights: {id: cm} overrides."""
        for _ in range(3):           # drop buffered frames from before the arm stopped
            self.cap.read()
        seen = {}
        for _ in range(n):
            ok, frame = self.cap.read()
            if not ok:
                continue
            self.frame = frame
            centres, corners, ids = vision.detect(self.det, frame)
            for mid, px in centres.items():
                seen.setdefault(int(mid), []).append(px)
            if ids is not None and len(ids):
                cv2.aruco.drawDetectedMarkers(self.frame, corners, ids)
        out = {}
        for mid, pts in seen.items():
            if len(pts) >= max(2, n // 3):
                px = np.median(np.array(pts), axis=0)
                h = (heights or {}).get(mid)
                out[mid] = (self.planes.to_cm(px, h) if h is not None
                            else self.planes.marker_cm(mid, px))
        return out

    def show(self, arm=None, enc=None, extra=(), text="", dots=()):
        """Draw the model's idea of the arm (and any extra labelled points) on the frame.
        dots: table points (cm) drawn small, e.g. everywhere the grab point can reach."""
        if self.frame is None:
            return
        img = self.frame.copy()
        for cm in dots:
            c = tuple(int(round(v)) for v in self.planes.to_px(cm, 0.0))
            cv2.circle(img, c, 3, (0, 255, 0), -1)
        pts = []
        if arm is not None and enc is not None:
            p = arm.points(enc)
            hs = self.planes.heights
            pts += [("11?", p["m11"], hs.get(am.ELBOW, 5), (0, 200, 255)),
                    ("10?", p["tip"], hs.get(am.TIP, 5), (0, 200, 255)),
                    ("elbow joint", p["joint"], hs.get(am.ELBOW, 5), (255, 120, 0)),
                    ("shoulder", p["base"], hs.get(am.ELBOW, 5), (255, 120, 0))]
            if "grab" in p:
                pts.append(("grab?", p["grab"], hs.get(am.TIP, 5), (255, 0, 255)))
        pts += list(extra)
        for label, cm, h, colour in pts:
            px = self.planes.to_px(cm, h)
            c = tuple(int(round(v)) for v in px)
            cv2.circle(img, c, 9, colour, 2)
            cv2.putText(img, label, (c[0] + 10, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        if text:
            cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(WINDOW, img)
        cv2.waitKey(1)

    def close(self):
        self.cap.release()
        cv2.destroyAllWindows()


RETRIES = 3          # a stalled move is tried again while it keeps gaining ground
PROGRESS_DEG = 3     # ...at least this much closer to the target than the last attempt


def move(brick, joints, target, dps):
    """rt.move_joints, but a stall is retried while the arm is still getting closer.

    The arm drags on the table and moves in stops and starts (stick-slip); stretched out it
    can average under half the commanded speed, which the stall check calls a stall
    (Dec 4 16:5x: going home from shoulder +58 it stopped at +41). A real block -- the arm
    against the brick -- makes no headway on a retry, and is raised as before."""
    start = encoders(brick, joints)
    for j, (t, s) in enumerate(zip(target, start)):
        if abs(t - s) >= 1:
            LAST_DIR[j] = 1 if t > s else -1
    last_gap = max(abs(t - n) for t, n in zip(target, start))
    for attempt in range(RETRIES + 1):
        try:
            return rt.move_joints(brick, joints, target, dps)
        except rt.Stop:
            now = encoders(brick, joints)
            gap = max(abs(t - n) for t, n in zip(target, now))
            if attempt == RETRIES or last_gap - gap < PROGRESS_DEG:
                raise
            print("      (slow going at {}: {:.0f} deg to go, trying again)".format(rt.pose_str(joints, now), gap))
            last_gap = gap


LAST_DIR = [0, 0]    # which way each joint's motor last turned (+1 / -1, 0 = unknown)
SLOP_COMP = 0.0      # set from --slop-comp: how much of the learned dead band to allow for
                     # (tests/sim_pick_place.py: the camera corrections cope as well without it)


def move_link(brick, joints, target, ranges, dps, arm, measured):
    """Move so the LINKS end up at the encoder target, allowing for the dead band
    (slop) between each motor and its link. The link trails its motor by about half the
    dead band, h, in the direction the motor last turned:
      - measured=False (target straight from the model, which assumes the middle of the
        dead band): go h further in the direction of travel.
      - measured=True (target already allows for where the camera saw the link): only a
        joint that has to turn BACK needs extra -- the whole dead band, 2h.
    SLOP_COMP < 1 keeps it from overshooting when loads already pushed the link across."""
    slop = (arm.info or {}).get("slop_deg") or [0.0, 0.0]
    cur = encoders(brick, joints)
    cmd = []
    for j, (t, c) in enumerate(zip(target, cur)):
        h = SLOP_COMP * slop[j] / 2
        new_dir = 0 if abs(t - c) < 1 else (1 if t > c else -1)
        last = LAST_DIR[j] if measured else 0
        v = t + h * (new_dir - last) if new_dir else t
        lo, hi = ranges[j]
        cmd.append(float(min(max(v, lo), hi)))
    move(brick, joints, cmd, dps)
    return cmd


def reach_cloud(arm, ranges, n=16):
    """Where the grab point can go: a grid over the allowed joint ranges."""
    if arm.tool_uv is None:
        return []
    return [arm.points([a, b])["grab"] for a in np.linspace(ranges[0][0], ranges[0][1], n)
            for b in np.linspace(ranges[1][0], ranges[1][1], n)]


def encoders(brick, joints):
    pos = brick.positions(joints)
    return [pos[p] for p in joints]


MAX_FIT_CM = 1.0   # camera-only shape fit worse than this: a marker is loose/tilted or misread
                   # (Dec 4 data: 0.22 cm)


def look_arm(cam, tries=3, heights=None):
    """Look until both arm markers are seen (someone leaning in, a glare flicker)."""
    for k in range(tries):
        seen = cam.look(heights=heights)
        if am.ELBOW in seen and am.TIP in seen:
            break
        time.sleep(0.5)
    return seen


def learn_body(brick, cam, joints, ranges, dps):
    """Visit a grid of poses, see marker 11 + tip at each, fit the body."""
    sh = np.linspace(ranges[0][0], ranges[0][1], 4)
    el = np.linspace(ranges[1][0], ranges[1][1], 4)
    poses = [[float(a), float(b)] for i, a in enumerate(sh)
             for b in (el if i % 2 == 0 else el[::-1])]        # snake: short moves
    enc, elbow, tip, rows, blocked = [], [], [], [], []
    last_ok = [0.0, 0.0]
    for k, pose in enumerate(poses):
        # Each joint's range was measured with the OTHER joint at home; some combinations
        # run the arm into itself (Dec 4: shoulder +59 with the elbow folded to 150 stalled
        # every time). A blocked pose is skipped -- knowing where it cannot go is useful too.
        try:
            move(brick, joints, pose, dps)
        except rt.Stop as e:
            brick.stop()
            stuck = encoders(brick, joints)
            blocked.append({"target": pose, "stopped_at": stuck})
            print("   pose {:2d}/{}: {} BLOCKED (stopped at {}) -- skipped, backing off".format(
                k + 1, len(poses), rt.pose_str(joints, pose), rt.pose_str(joints, stuck)))
            move(brick, joints, last_ok, dps)
            continue
        last_ok = pose
        time.sleep(0.4)
        seen = look_arm(cam)
        e = encoders(brick, joints)
        enc.append(e)
        elbow.append(seen.get(am.ELBOW, [np.nan, np.nan]))
        tip.append(seen.get(am.TIP, [np.nan, np.nan]))
        rows.append({"enc": e, "seen": {str(k_): list(map(float, v)) for k_, v in seen.items()}})
        missing = [n for n, m in (("elbow 11", am.ELBOW), ("tip 10", am.TIP)) if m not in seen]
        corners_gone = [str(c) for c in range(4) if c not in seen]
        print("   pose {:2d}/{}: {}{}{}".format(
            k + 1, len(poses), rt.pose_str(joints, e),
            "   NOT SEEN: " + ", ".join(missing) if missing else "",
            "  (corner markers {} hidden too: is someone blocking the camera?)".format(",".join(corners_gone))
            if missing and corners_gone else ""))
        cam.show(text="learning my body: pose {}/{}".format(k + 1, len(poses)))
    move(brick, joints, [0, 0], dps)
    enc, elbow, tip = np.array(enc, float), np.array(elbow, float), np.array(tip, float)
    both = (~np.isnan(elbow).any(1)) & (~np.isnan(tip).any(1))
    if both.sum() < 6:
        raise rt.Stop("the camera saw both arm markers in only {} poses: check markers 10 and 11 "
                      "are visible and flat".format(int(both.sum())))
    print("   fitting (shape from the camera alone, then the encoders)...")
    try:
        arm = am.learn_seen(enc, elbow, tip, joints)
    except ValueError as e:
        raise rt.Stop("cannot learn the body: {}".format(e))
    arm.info["ranges"] = ranges
    arm.info["blocked"] = blocked
    errs = arm.info["per_pose_cm"]   # per pose [marker 11, tip]: encoder model vs camera
    slip = arm.info["slip_deg"]
    print("   per pose: where the encoders put the markers vs the camera (cm), and how far each")
    print("   link sat from its encoder (deg):                     marker 11 / tip    shoulder / elbow")
    for e, (a, b), (s1, s2) in zip(enc[both], errs, slip):
        print("      {}: {:5.1f} / {:5.1f}      {:+6.1f} / {:+6.1f}".format(rt.pose_str(joints, e), a, b, s1, s2))
    sl = arm.info["slop_deg"]
    reach = arm.body.L1 + (np.hypot(*arm.tool_uv) if arm.tool_uv is not None else arm.body.L2 + 6)
    print("   SLOP (dead band between motor and link): shoulder {:.0f} deg, elbow {:.0f} deg".format(*sl))
    print("   -> moving blind, the grab point can land up to ~{:.0f} cm off; the camera corrections"
          " fix that,\n      but less slop = fewer corrections. Under ~3 deg each is a good arm.".format(
              (math.radians(sl[0]) * reach + math.radians(sl[1]) * (reach - arm.body.L1)) / 2))
    return arm, rows, errs


def go(brick, cam, arm, joints, target, ranges, dps, label, correct=True, carrying=None, heights=None, log=None):
    """Bring the grab point to target (cm), then check with the camera and correct.

    The check uses only what the camera sees (seen link angles -> grab point), never the
    encoders: the links can sit ~10 deg off them. When carrying, and the object's own
    marker is seen, the OBJECT is what has to land on the target, so that is measured.
    Returns the measured error (cm) or None if it could not be checked."""
    target = np.asarray(target, float)
    sol, why = arm.reach(target, ranges, encoders(brick, joints))
    if sol is None:
        raise rt.Stop("{}: {}".format(label, why))
    move_link(brick, joints, sol, ranges, dps, arm, measured=False)
    err = None
    for k in range(CORRECTIONS + 1):
        time.sleep(0.3)
        seen = look_arm(cam, heights=heights)
        enc = encoders(brick, joints)
        if am.ELBOW not in seen or am.TIP not in seen:
            cam.show(arm, enc, [(label, target, 0, (0, 0, 255))], text=label)
            print("   ({}: arm markers not seen, cannot check the position)".format(label))
            return err
        grab = arm.grab_seen(seen[am.ELBOW], seen[am.TIP])
        point, aim, what = grab, target, "grab point"
        if (carrying is not None and carrying in seen
                and np.hypot(*(np.asarray(seen[carrying]) - grab)) < HELD_CM):
            # it is in the jaws: put the grab point wherever puts the OBJECT on the target
            point, what = np.asarray(seen[carrying], float), "object"
            aim = target + (grab - point)
        miss = target - point
        err = float(np.hypot(*miss))
        cam.show(arm, enc, [(label, target, 0, (0, 0, 255)), ("grab (seen)", grab, 0, (255, 0, 255))],
                 text="{}: {} {:.1f} cm off".format(label, what, err))
        row = {"label": label, "try": k, "enc": enc, "what": what, "seen_cm": point.tolist(),
               "target_cm": target.tolist(), "err_cm": err}
        if not correct or err <= GOOD_CM or k == CORRECTIONS:
            if log is not None:
                log.append(row)
            break
        new, slip, why = arm.correction(enc, seen[am.ELBOW], seen[am.TIP], aim, ranges)
        row["slip_deg"] = slip
        if log is not None:
            log.append(row)
        if new is None:
            print("   ({}: correction not reachable: {})".format(label, why))
            break
        print("   {}: {} {:.1f} cm off (links {:+.0f} / {:+.0f} deg from their encoders), correcting".format(
            label, what, err, slip[0], slip[1]))
        move_link(brick, joints, new, ranges, dps, arm, measured=True)
    return err


def refine_grab(arm, cam, heights, obj_id, blend=0.5):
    """Holding the object: it sits between the jaws, i.e. AT the grab point. Where the camera
    sees it, in link 2's frame, is a fresh measurement of the grab point: move the stored
    one towards it (every successful grip makes the next one better). Saved."""
    time.sleep(0.3)
    seen = look_arm(cam, heights=heights)
    if obj_id not in seen or am.ELBOW not in seen or am.TIP not in seen or arm.tool_uv is None:
        return
    _, a2, joint = arm.seen_angles(seen[am.ELBOW], seen[am.TIP])
    uv = am.rot(-a2) @ (np.asarray(seen[obj_id], float) - joint)
    off = float(np.hypot(*(uv - arm.tool_uv)))
    if off > HELD_CM:
        print("   (object seen {:.1f} cm from the grab point: not learning from this grip)".format(off))
        return
    arm.tool_uv = (1 - blend) * arm.tool_uv + blend * uv
    arm.save()
    print("   grab point refined by {:.1f} cm from this grip".format(off * blend))


def behind(arm, brick, joints, target, ranges):
    """A point APPROACH_CM behind target along the direction the gripper will point there."""
    sol, _ = arm.reach(target, ranges, encoders(brick, joints))
    if sol is None:
        return None
    _, a2 = arm.angles(sol)
    return np.asarray(target) - APPROACH_CM * np.array([math.cos(a2[0]), math.sin(a2[0])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--joints", nargs=2, default=["D", "B"],
                    help="shoulder, elbow ports (Dec 10 wiring: shoulder D, elbow B, gripper C)")
    ap.add_argument("--shoulder", nargs=2, type=float, default=[-30, 0], metavar=("LO", "HI"),
                    help="allowed shoulder range, encoder deg from home (Dec 4: the shoulder did not follow its motor above ~0, cable)")
    ap.add_argument("--elbow", nargs=2, type=float, default=[0, 140], metavar=("LO", "HI"))
    ap.add_argument("--object", type=int, default=31, help="marker id on top of the object (Dec 10: 31)")
    ap.add_argument("--dest", type=int, default=12, help="marker id lying at the destination (Dec 10: 12)")
    ap.add_argument("--object-height", type=float, default=11.0,
                    help="height of the object's marker above the table, cm (Dec 10 object: 11)")
    ap.add_argument("--dps", type=float, default=30)
    ap.add_argument("--grip-duty", type=int, default=50)
    ap.add_argument("--relearn", action="store_true", help="home + learn even if a model is saved")
    ap.add_argument("--reteach", action="store_true", help="teach the grab point again")
    ap.add_argument("--teach-by-jog", action="store_true",
                    help="teach the grab point by jogging the jaws around the object (default: you set the "
                         "object between the open jaws)")
    ap.add_argument("--slop-comp", type=float, default=0.0,
                    help="how much of the learned motor-to-link dead band to allow for on each move "
                         "(0 = none, 1 = all of it)")
    args = ap.parse_args()
    rt.STALL_S = 1.0
    global SLOP_COMP
    SLOP_COMP = args.slop_comp
    joints = args.joints
    ranges = [tuple(args.shoulder), tuple(args.elbow)]
    heights = {args.object: args.object_height, args.dest: 0.0}
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "runs": []}
    out = ROOT / "data" / "camera_pick_place_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))

    planes = am.Planes()
    cam = Camera(args.camera, planes)
    try:
        with Brick(args.host, args.port) as brick:
            found = brick.scan()
            if any(p not in found for p in joints):
                raise SystemExit("joint motors {} not found (motors: {})".format(joints, found))
            grip = gripper_mod.Gripper(brick, duty=args.grip_duty)
            arm = None if args.relearn else am.Arm.load()
            if arm is not None and arm.info.get("method") != "camera":
                print("The saved body was fitted the old way (from the encoders, which the slop bends):\n"
                      "learning again from the camera, and the grab point has to be taught again.")
                arm = None
                args.reteach = True
            try:
                # 1-2. Home + learn ------------------------------------------------------
                if arm is not None and arm.joints == joints:
                    ok = input("Saved body from {} (shape fit {:.2f} cm, slop {:.0f} / {:.0f} deg). Arm NOT "
                               "re-homed and brick NOT rebooted since then? [y/N] ".format(
                                   arm.info.get("saved"), arm.info.get("geometry_rms_cm", float("nan")),
                                   *arm.info.get("slop_deg", [float("nan")] * 2))).strip().lower()
                    if ok != "y":
                        tool_uv, arm = arm.tool_uv, None
                    else:
                        tool_uv = arm.tool_uv
                else:
                    old = am.Arm.load()
                    tool_uv = None if old is None or args.reteach else old.tool_uv
                    arm = None
                if arm is None:
                    brick.coast()
                    input("\n1) Put the arm in its HOME pose (both links straight out), then Enter ")
                    brick.reset(joints)
                    cam.look()
                    cam.show(text="home")
                    input("\n2) I will move through 16 poses and watch myself. Clear the table "
                          "around the arm, then Enter ")
                    arm, rows, errs = learn_body(brick, cam, joints, ranges, args.dps)
                    arm.tool_uv = tool_uv
                    print("   learned: " + arm.describe())
                    print("   shape fit {:.2f} cm over {} poses (camera only); encoder model off by {:.1f} cm rms".format(
                        arm.info["geometry_rms_cm"], arm.info["poses"], arm.info["rms_cm"]))
                    record["learn"] = {"poses": rows, "errors_cm": errs, "body": arm.describe(), "info": arm.info}
                    if arm.info["geometry_rms_cm"] > MAX_FIT_CM:
                        print("   The markers do not move like two rigid links (want under {} cm). Usual causes:\n"
                              "   a loose or tilted marker (10 or 11), a link that bends, a wrong marker height.".format(
                                  MAX_FIT_CM))
                        if input("   Use it anyway? [y/N] ").strip().lower() != "y":
                            raise rt.Stop("body fit too rough ({:.1f} cm): not saved".format(
                                arm.info["geometry_rms_cm"]))
                    arm.save()
                cam.look()
                cam.show(arm, encoders(brick, joints), text="me, as I think I am (circles)")

                # 3. Teach the grab point -------------------------------------------------
                if arm.tool_uv is None or args.reteach:
                    grip.open()
                    move(brick, joints, [0, 0], args.dps)
                    if args.teach_by_jog:
                        input("\n3) Put the object (marker {} on top) where the arm can reach, then Enter ".format(
                            args.object))
                        seen = cam.look(heights=heights)
                        if args.object not in seen:
                            raise rt.Stop("object marker {} not seen".format(args.object))
                        obj = seen[args.object]
                        print("   object at ({:.1f}, {:.1f}) cm. Now jog so the OPEN jaws surround it "
                              "(as if about to grab), then Enter.".format(*obj))
                        pose = rt.teach(brick, joints, ranges, "GRAB")
                        time.sleep(0.3)
                        seen = look_arm(cam)
                    else:
                        # no jogging: the arm stays put, you set the object in its open jaws
                        input("\n3) Where do I grab? (once) My jaws are open and I stay still: set the object "
                              "(marker {} on top)\n   between my jaws, where it should be gripped, hands clear "
                              "of the markers, then Enter ".format(args.object))
                        time.sleep(0.3)
                        seen = look_arm(cam, heights=heights)
                        pose = encoders(brick, joints)
                        if args.object not in seen:
                            raise rt.Stop("object marker {} not seen".format(args.object))
                        obj = seen[args.object]
                    if am.ELBOW not in seen or am.TIP not in seen:
                        raise rt.Stop("grab point not taught: arm markers 10 / 11 not seen at the grab pose")
                    try:
                        uv = arm.teach_tool_seen(seen[am.ELBOW], seen[am.TIP], obj)
                    except ValueError as e:
                        raise rt.Stop("grab point not taught: {}".format(e))
                    arm.save()
                    print("   grab point: {:.1f} cm along link 2 from the elbow, {:+.1f} cm to the side".format(*uv))
                    record["teach"] = {"object_cm": list(map(float, obj)), "pose": pose, "tool_uv": uv.tolist()}
                    move(brick, joints, [0, 0], args.dps)

                # 4. Fetch -------------------------------------------------------------------
                cloud = reach_cloud(arm, ranges)
                while True:
                    cam.look()
                    cam.show(arm, encoders(brick, joints), dots=cloud,
                             text="green dots: where I can put my grab point")
                    cmd = input("\n4) Put the object (marker {}) and the destination marker ({}) down, both ON "
                                "the green dots in the camera window, then Enter (q = quit) ".format(
                                    args.object, args.dest)).strip().lower()
                    if cmd == "q":
                        break
                    seen = cam.look(heights=heights)
                    missing = [str(m) for m in (args.object, args.dest) if m not in seen]
                    if missing:
                        print("   not seen: marker " + ", ".join(missing))
                        continue
                    obj, dest = seen[args.object], seen[args.dest]
                    cam.show(arm, encoders(brick, joints),
                             [("object", obj, args.object_height, (0, 0, 255)), ("dest", dest, 0, (0, 255, 0))])
                    run = {"object_cm": list(map(float, obj)), "dest_cm": list(map(float, dest)), "steps": [],
                           "checks": []}
                    kw = dict(heights=heights, log=run["checks"])
                    record["runs"].append(run)
                    for name, p in (("object", obj), ("destination", dest)):
                        if arm.reach(p, ranges)[0] is None:
                            print("   REFUSED: the {} at ({:.0f}, {:.0f}) cm {} -- put it on the green dots".format(
                                name, p[0], p[1], arm.reach(p, ranges)[1]))
                            run["refused"] = "{}: {}".format(name, arm.reach(p, ranges)[1])
                            break
                    if "refused" in run:
                        continue
                    try:
                        grip.open()
                        pre = behind(arm, brick, joints, obj, ranges)
                        if pre is not None and arm.reach(pre, ranges)[0] is not None:
                            go(brick, cam, arm, joints, pre, ranges, args.dps, "approach", **kw)
                        err = go(brick, cam, arm, joints, obj, ranges, args.dps, "object", **kw)
                        run["steps"].append(["at object", err])
                        print("   at the object" + ("" if err is None else ", grab point {:.1f} cm off".format(err)))
                        c = grip.close()
                        held = ("DID NOT MOVE (raise --grip-duty)" if c["did_not_move"]
                                else "holding something" if c["gripped"] else "closed fully: missed it?")
                        run["steps"].append(["grip", held])
                        print("   gripper: " + held)
                        if c["gripped"]:
                            refine_grab(arm, cam, heights, args.object)
                        err = go(brick, cam, arm, joints, dest, ranges, args.dps, "destination",
                                 carrying=args.object, **kw)
                        run["steps"].append(["at destination", err])
                        print("   at the destination" + ("" if err is None else ", {:.1f} cm off".format(err)))
                        grip.open()
                        back = behind(arm, brick, joints, dest, ranges)
                        if back is not None and arm.reach(back, ranges)[0] is not None:
                            go(brick, cam, arm, joints, back, ranges, args.dps, "back off", correct=False, **kw)
                        move(brick, joints, [0, 0], args.dps)
                        seen = cam.look(heights=heights)
                        if args.object in seen:
                            miss = float(np.hypot(*(np.asarray(seen[args.object]) - dest)))
                            run["placed_off_cm"] = miss
                            print("   DONE: object is {:.1f} cm from the destination marker".format(miss))
                        else:
                            print("   DONE (object marker not visible to check the placement)")
                        cam.show(arm, encoders(brick, joints), [("dest", dest, 0, (0, 255, 0))], text="done")
                    except rt.Stop as e:
                        # a move ran into something (the arm itself, an obstacle, a cable): give up on
                        # this one, go home, and wait for the next -- not the end of the session
                        brick.stop()
                        print("   BLOCKED: {} -- going home".format(e))
                        run["blocked"] = str(e)
                        move(brick, joints, [0, 0], args.dps)
            except rt.Stop as e:
                brick.stop()
                print("\nSTOPPED: {}".format(e))
                if e.trace:
                    rt.print_trace(e.trace, joints)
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
