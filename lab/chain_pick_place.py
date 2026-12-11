"""Pick and place with an arm of ANY number of joints: the arm finds out for itself how
many joints it has, which motor drives which, how far each turns, and its shape.

    python lab/chain_pick_place.py <brick-addr> --camera 0              (learns the arm, then fetches)
    python lab/chain_pick_place.py <brick-addr> --camera 0 --reteach      (teach the grab point again)
    python lab/chain_pick_place.py <brick-addr> --camera 0 --range B 0 140   (skip measuring B)

Needs: both camera calibrations (table + arm plane), the gripper calibration
(lab/gripper_jog.py: that motor is the gripper, every other motor may be a joint), and ONE
MARKER ON EACH LINK, flat, any id below 20 except the corner ids (heights in
config/workspace.json marker_heights_cm; unknown ids are taken to be at arm_plane_cm).

The arm learns its body on every run: how many joints, which motor drives which, ranges,
link lengths, gearing, slop. Before each fetch it checks it can reach both the object and
the destination inside its ranges, and refuses (saying why) if not. The grab point is the
GRIPPER's (config/grab_point.json, in its marker's frame): taught once, it holds for any arm.
--reuse: skip learning for an arm learned before, if the camera confirms the same body.
lab/camera_pick_place.py (2 joints only) is untouched.

Steps:
  1. home       arm limp, you put it in its home pose, every motor count := 0
  2. discover   each motor in turn turns --wiggle deg each way and back; the camera sees
                how far each marker turned -> number of joints, their order, marker per link
  3. ranges     each joint, slowly, each way until it really stops (pushes again after a
                stick-slip stall)
  4. learn      each joint alone through its range; pivots, gearing, offsets, slop; the
                joint order is checked again here and corrected if discovery got it wrong
  5. teach      (once; --reteach) set the object between the OPEN jaws, Enter
  6. fetch      object (marker 31) -> destination (marker 12), corrected by the camera; a
                stuck joint is planned round; after closing it pulls back and the camera
                checks the object came along (else tries again)
Obstacles: any other marker on the table is on top of an obstacle (--obstacle-height 12,
footprint --obstacle-length 16.5 x --obstacle-depth 3 cm; markers within one length of each
other are one obstacle). The arm plans round it in joint space with its whole learned body
(links --link-radius 3.5 cm either side of the line through its joints, jaws --jaw-cm 3 past
the grab point, the carried object --object-radius 3.5), --margin 1.5 cm clear, and
refuses if there is no way. --no-avoid: ignore obstacles.
The camera window is live all the time. At "6)" it shows where the object can go for the
arm just learned (green; amber: in reach but not clear of the obstacle from where the arm
is), saved in data/reach_<arm>_<time>_camera.png / _top.png; s in the window saves it.
lab/reach_map.py shows the same for every arm learned so far, side by side.
Ctrl-C brakes everything. Results: data/chain_pick_place_<time>.json.
"""
import argparse
import json
import math
import sys
import threading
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
from knowthyself.covered import CoveredFinder  # noqa: E402
from knowthyself import collide  # noqa: E402
from knowthyself import reachmap  # noqa: E402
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
BODY_CHANGED_CM = 1.5   # --reuse: markers further than this from the saved body -> learn again
RETRIES, PROGRESS_DEG = 3, 3


class PoseCamera(cpp.Camera):
    """cpp.Camera plus each marker's heading, not just its centre; and the arm's own markers
    found even with a cable lying across them (knowthyself/covered.py), where ArUco sees
    nothing. It looks that way for every marker it has seen this run (expect), except the
    ones in ignore (corners, object, destination): an arm marker covered at home still
    joins as soon as any pose shows it (Dec 10 20:30: marker 11 hidden in 18 of 27 poses)."""

    def __init__(self, index, planes, corner_ids=(0, 1, 2, 3), table_cm=((0, 0), (75, 58.5))):
        super().__init__(index, planes)
        self.corner_ids = set(corner_ids)
        self.finder = CoveredFinder(self.det.getDictionary(), planes, table_cm=table_cm)
        self.expect = set()
        self.ignore = set(corner_ids)
        self.on_table = set(corner_ids)     # every id seen this run: what a covered one could be
        self.last = {}                      # last pose of each marker (where to look first)
        self.covered = set()                # ids found under a cable in the last look
        self.find_covered = False           # off by default: it slows every look (--find-covered)
        # The window is LIVE: a thread reads every frame and draws it with whatever was last
        # asked for (it used to be drawn only when the code looked, so it froze at every
        # prompt -- "laggy", "Not Responding"). Looks take the newest frames from it.
        self.overlay = self.overlay_mask = None     # e.g. where the object can go: made once
        self.overlay_lines, self.legend = [], []
        self.obstacles = []
        self._obstacle_px = (None, [])
        self._annot = {"extra": [], "text": "", "dots": [], "path": None}
        self._marks = (None, None, [])              # last look: marker corners, ids, covered quads
        self.keys = []                              # keys pressed in the window
        self.shown = None
        self._cond = threading.Condition()
        self._latest, self._count = None, 0
        self._running = True
        self._thread = threading.Thread(target=self._live, daemon=True)
        self._thread.start()

    # the live window --------------------------------------------------------------
    def _live(self):
        drawn = 0.0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            with self._cond:
                self._latest, self._count = frame, self._count + 1
                self._cond.notify_all()
            if time.time() - drawn < 0.05:          # draw at most 20 times a second
                continue
            drawn = time.time()
            try:
                img = self.compose(frame)
            except Exception as e:                  # never let a drawing slip stop the camera
                img = frame
                cv2.putText(img, "(drawing: {})".format(e)[:90], (10, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            self.shown = img
            cv2.imshow(cpp.WINDOW, img)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("s"):
                path = ROOT / "data" / time.strftime("snap_%Y%m%d_%H%M%S.png")
                cv2.imwrite(str(path), img)
                print("\n   (window saved: {})".format(path.relative_to(ROOT)))
            elif k != 255:
                self.keys.append(chr(k))
        cv2.destroyAllWindows()

    def frames(self, n, skip=1):
        """The next n frames from the camera, after skip more (the one being taken when
        asked may have started before the arm stopped)."""
        out = []
        deadline = time.time() + 3.0 + 0.2 * n
        with self._cond:
            seen = self._count
            while len(out) < n and time.time() < deadline:
                self._cond.wait(timeout=0.5)
                if self._count == seen:
                    continue
                seen = self._count
                if skip > 0:
                    skip -= 1
                    continue
                out.append(self._latest)
        return out

    def compose(self, frame):
        img = frame.copy()
        if self.overlay is not None and self.overlay.shape == img.shape:
            blend = cv2.addWeighted(img, 0.55, self.overlay, 0.45, 0)
            np.copyto(img, blend, where=self.overlay_mask[..., None])
            for c, colour in self.overlay_lines:
                cv2.drawContours(img, [c], -1, colour, 2)
        corners, ids, quads = self._marks
        if ids is not None and len(ids):
            cv2.aruco.drawDetectedMarkers(img, corners, ids)
        for quad, label in quads:
            cv2.polylines(img, [quad], True, (0, 165, 255), 2)
            cv2.putText(img, label, tuple(int(v) for v in quad[0, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        if self._obstacle_px[0] is not self.obstacles:        # projected once per change
            self._obstacle_px = (self.obstacles, [np.array([self.planes.to_px(c, self.planes.h1) for c in ob.outline()],
                                                           np.int32) for ob in self.obstacles])
        for poly in self._obstacle_px[1]:
            cv2.polylines(img, [poly], True, (0, 0, 255), 2)
        a = self._annot
        if a["path"] is not None:
            cv2.polylines(img, [a["path"]], False, (0, 255, 255), 2)
        for c in a["dots"]:
            cv2.circle(img, c, 3, (0, 255, 0), -1)
        for label, c, colour in a["extra"]:
            cv2.circle(img, c, 9, colour, 2)
            cv2.putText(img, label, (c[0] + 10, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        y = 28
        for line, colour in ([(a["text"], (0, 255, 0))] if a["text"] else []) + [(t, (255, 255, 255)) for t in self.legend]:
            cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
            y += 30
        return img

    def show(self, extra=(), text="", dots=(), path=None, **_):
        """What the live window draws from now on: a planned path (yellow), labelled
        points, a line of text; obstacles (red) and self.overlay always."""
        px = lambda cm, h: tuple(int(round(v)) for v in self.planes.to_px(cm, h))  # noqa: E731
        self._annot = {
            "extra": [(label, px(cm, hh), colour) for label, cm, hh, colour in extra],
            "text": text,
            "dots": [px(cm, 0.0) for cm in dots],
            "path": (np.array([px(c, self.planes.h1) for c in path], np.int32)
                     if path is not None and len(path) > 1 else None)}

    def set_reach(self, region):
        """Where the object can go (knowthyself/reachmap.Region), on the table in the window."""
        if region is None:
            self.overlay = self.overlay_mask = None
            self.overlay_lines, self.legend = [], []
            return
        shape = self._latest.shape if self._latest is not None else (720, 1280, 3)
        img, mask, lines = reachmap.overlay(region, self.planes, size=(shape[1], shape[0]))
        self.overlay_mask, self.overlay_lines = mask, lines
        self.overlay = img
        self.legend = reachmap.legend(region)

    def look(self, n=8, heights=None):
        return {i: p[:2] for i, p in self.look_poses(n, heights).items()}

    def close(self):
        self._running = False
        self._thread.join(timeout=2)
        self.cap.release()

    def height(self, mid, heights=None):
        h = (heights or {}).get(mid)
        if h is None:
            h = 0.0 if mid in self.corner_ids else self.planes.heights.get(mid, self.planes.h1)
        return h

    def look_poses(self, n=8, heights=None):
        """{id: (x, y, heading)} in table cm / rad, from the median corners over n frames."""
        seen, frame_ids = {}, {}
        drawn = (None, None)
        for frame in self.frames(n):
            self.frame = frame
            _, corners, ids = vision.detect(self.det, frame)
            frame_ids = {}
            if ids is None or not len(ids):
                continue
            for c, i in zip(corners, ids.flatten()):
                c = np.asarray(c, float).reshape(4, 2)
                seen.setdefault(int(i), []).append(c)
                frame_ids[int(i)] = c
            drawn = (corners, ids)
        quads = []
        out = {}
        for mid, cs in seen.items():
            if len(cs) < max(2, n // 3):
                continue
            out[mid] = ch.marker_pose(self.planes, np.median(np.array(cs), axis=0), self.height(mid, heights))
        self.on_table |= set(out)
        self.expect |= set(out) - self.ignore
        # the arm's markers ArUco missed: look for them as partly covered
        self.covered = set()
        if self.find_covered and self.frame is not None:
            gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
            avoid = [c.mean(0) for c in frame_ids.values()]
            for mid in sorted(self.expect - set(out)):
                h = self.height(mid, heights)
                pose, _ = self.finder.find(gray, mid, h, avoid_px=avoid, guess=self.last.get(mid),
                                           rivals=self.on_table | self.expect)
                if pose is not None:
                    out[mid] = pose
                    self.covered.add(mid)
                    quad = cv2.perspectiveTransform(np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], np.float32) *
                                                    self.finder.template(mid)[0].shape[0],
                                                    self.finder.warp(mid, pose, h).astype(np.float32))
                    quads.append((quad.astype(np.int32), "{} (covered)".format(mid)))
        self._marks = (drawn[0], drawn[1], quads)
        self.last.update(out)
        return out


def encoders(brick, joints):
    pos = brick.positions(joints)
    return [pos[p] for p in joints]


LAST_DIR = {}     # port -> which way that motor last turned (+1 / -1): which side of its slop the link is


def move_enc(brick, joints, target, dps, ranges=None):
    """Move joints to encoder targets (clipped to ranges); retry a stick-slip stall while
    it keeps gaining ground, raise rt.Stop when blocked."""
    target = [float(v) for v in target]
    if ranges is not None:
        target = [min(max(v, lo), hi) for v, (lo, hi) in zip(target, ranges)]
    for p, t, n in zip(joints, target, encoders(brick, joints)):
        if abs(t - n) >= 1:
            LAST_DIR[p] = 1 if t > n else -1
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
def discover_arm(brick, cam, ports, dps, wiggle, skip_ids, record=None):
    """Turn each motor alone `wiggle` deg one way, then the other way, then back; how far
    each marker TURNED from one end to the other tells which links that motor moves
    (ch.discover). Both ends, not start -> one end: the links beyond the joint turn twice
    as far, while a link BEFORE it only gets kicked round inside its slop either way."""
    turned_by = {}
    for p in ports:
        looks = [cam.look_poses()]
        start = encoders(brick, [p])[0]
        for d in (1, -1):
            try:
                move_enc(brick, [p], [start + d * wiggle], dps)
                looks.append(cam.look_poses())
            except rt.Stop:
                brick.stop()
        move_enc(brick, [p], [start], dps)
        went = len(looks) > 1
        # each marker: across the widest pair of looks it was seen in (the two ends first)
        pairs = [(looks[1], looks[2])] if len(looks) == 3 else []
        pairs += [(looks[0], lk) for lk in looks[1:]]
        turned_by[p] = {}
        for i in set().union(*looks) - set(skip_ids):
            turned_by[p][i] = next((ch.turned(a, b)[i] for a, b in pairs if i in a and i in b), None)
        seen = {i: v for i, v in turned_by[p].items() if v is not None}
        hidden = sorted(i for i, v in turned_by[p].items() if v is None)
        print("   motor {}: {}{}".format(p, "blocked both ways" if not went else
                                        "markers turned " + ", ".join("{} {:.0f} deg".format(i, v) for i, v in sorted(seen.items())),
                                        "; not seen: {}".format(hidden) if hidden else ""))
    if record is not None:
        record["turned_by"] = turned_by
    return ch.discover(turned_by)


SWEEP_TRIES = 6
SWEEP_PEAK = {}      # (port, direction) -> most power (duty %) used pushing that way


def sweep(brick, port, direction):
    """Slowly towards direction * RANGE_MAX until it really stops: a stall that a fresh push
    gets past (stick-slip: the loaded arm moves in stops and starts) is not the limit.
    Dec 10: one push stopped at -40 on a joint that goes much further. Ends back at home.
    Returns (where it stopped, hit a limit?)."""
    goal = direction * rt.RANGE_MAX
    last, hit = encoders(brick, [port])[0], False
    for _ in range(SWEEP_TRIES):
        brick.move_to(port, goal, rt.RANGE_DPS)
        w = brick.wait([port], timeout=rt.RANGE_MAX * 2 / rt.RANGE_DPS + 5, stall_s=rt.RANGE_STALL_S)
        now = encoders(brick, [port])[0]
        pk = (w.get("peak_duty") or {}).get(port)
        if pk is not None:
            SWEEP_PEAK[port, direction] = max(SWEEP_PEAK.get((port, direction), 0), pk)
        if not (w["stalled"] or w["timed_out"]):
            break
        brick.stop()
        if abs(now - last) < PROGRESS_DEG:     # a fresh push got nowhere: the limit
            hit = True
            break
        last = now
    else:
        hit = True
    brick.move(port, -direction * rt.BACK_OFF, rt.RANGE_DPS)
    brick.wait([port], timeout=5, stall_s=rt.RANGE_STALL_S)
    try:
        move_enc(brick, [port], [0.0], rt.RANGE_DPS)
    except rt.Stop as e:
        raise rt.Stop("joint {} could not get back to home after the range sweep: {}".format(port, e))
    return now, hit


def measure_ranges(brick, joints, given):
    out = []
    for p in joints:
        if p in given:
            out.append(given[p])
            print("   {}: {:+.0f} .. {:+.0f} (given)".format(p, *given[p]))
            continue
        lo, lo_hit = sweep(brick, p, -1)
        hi, hi_hit = sweep(brick, p, +1)
        r = (min(lo + rt.MARGIN if lo_hit else lo, 0), max(hi - rt.MARGIN if hi_hit else hi, 0))
        pw = lambda d: ("" if (p, d) not in SWEEP_PEAK  # noqa: E731
                        else ", power {}%{}".format(SWEEP_PEAK[p, d], " = ALL IT HAS" if SWEEP_PEAK[p, d] >= 95 else ""))
        print("   {}: stopped at {:+d}{} / {:+d}{} -> uses {:+.0f} .. {:+.0f}".format(
            p, lo, " (limit{})".format(pw(-1)) if lo_hit else "", hi, " (limit{})".format(pw(1)) if hi_hit else "", *r))
        out.append(tuple(float(v) for v in r))
    return out


def learn_arm(brick, cam, joints, markers, ranges, dps, n_poses=LEARN_POSES):
    """Each joint alone up through its range and back down (the others at home), looking
    at every pose. Both directions, so the fit can tell gearing from slop."""
    rows, blocked = [], []
    ranges = [list(r) for r in ranges]
    last_dir = [0] * len(joints)
    for k, p in enumerate(joints):
        lo, hi = ranges[k]
        up = np.linspace(lo, hi, n_poses)
        down = up[:-1][::-1]      # same spots coming back: full steps, so the link turns back too
        for v in np.r_[up, down]:
            pose = [0.0] * len(joints)
            pose[k] = float(min(max(v, ranges[k][0]), ranges[k][1]))
            before = encoders(brick, joints)
            try:
                move_enc(brick, joints, pose, dps)
            except rt.Stop:
                # Blocked (something in the way, or the range was wrong): the pose where it
                # stopped is still a pose to learn from, and the range ends there.
                brick.stop()
                blocked.append(pose)
                got = encoders(brick, joints)[k]
                d = 1 if pose[k] > before[k] else -1
                if d * (got - before[k]) < 1:
                    print("   {}: BLOCKED straight away, skipped".format(rt.pose_str(joints, pose)))
                    continue
                if d > 0:
                    ranges[k][1] = max(got - rt.MARGIN, 0.0)
                else:
                    ranges[k][0] = min(got + rt.MARGIN, 0.0)
                print("   {}: BLOCKED at {:+.0f}: {}'s range is now {:+.0f}..{:+.0f}".format(
                    rt.pose_str(joints, pose), got, p, *ranges[k]))
            for j, (t, b) in enumerate(zip(encoders(brick, joints), before)):
                if abs(t - b) >= 1:
                    last_dir[j] = 1 if t > b else -1
            time.sleep(0.4)
            poses = cam.look_poses()
            enc = encoders(brick, joints)
            rows.append((enc, {m: poses[m] for m in markers if m in poses}, list(last_dir)))
            hidden = [m for m in markers if m not in poses]
            under = sorted(set(getattr(cam, "covered", ())) & set(markers))
            print("   {}{}{}".format(rt.pose_str(joints, enc), "   NOT SEEN: {}".format(hidden) if hidden else "",
                                     "   (found under a cable: {})".format(under) if under else ""))
            cam.show(text="learning joint {} ({})".format(k + 1, p))
        before = encoders(brick, joints)
        move_enc(brick, joints, [0.0] * len(joints), dps)
        for j, b in enumerate(before):
            if abs(b) >= 1:
                last_dir[j] = 1 if b < 0 else -1
    model, changed = ch.learn_best(joints, markers, rows, [tuple(r) for r in ranges])
    if changed:
        print("   " + changed)
    model.info["blocked"] = blocked
    model.info["order_corrected"] = changed
    return model, rows


# ----------------------------------------------------------------------------
# 5-6: teach, go
# ----------------------------------------------------------------------------
JOG_KEYS = ["ad", "jl", "zc", "uo", "fh", "vn"]


def rezero_arm(brick, cam, model, dps):
    """Just re-homed a known arm: each joint out towards its roomier side and back, further
    than its dead band (or the link would not get pushed over to the far side of it), so
    every link sits at a known side of its band; then one look re-zeroes the model
    (model.rezero) instead of learning it again."""
    side = [1 if hi >= -lo else -1 for lo, hi in model.ranges]
    slop = model.info.get("slop_deg") or [20.0] * model.n
    out = [float(np.clip(1.3 * sl / abs(a) + 5, 20, 60)) for sl, a in zip(slop, model.slope)]
    move_enc(brick, model.joints, [o * s for o, s in zip(out, side)], dps)
    move_enc(brick, model.joints, [0.0] * model.n, dps)
    time.sleep(0.4)
    return model.rezero(cam.look_poses(), [-s for s in side])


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


REPLANS = 2


def move_replan(brick, model, tgt, dps, replan=None):
    """Move to encoder targets. If a joint gets stuck on the way (Dec 10: twice, and the
    fetch gave up and went home), that joint goes no further that way this run
    (model.block) and replan() gives new targets round it, up to REPLANS times. With
    replan=None it just stops where it got to (the caller looks and corrects from there)."""
    for attempt in range(REPLANS + 1):
        start = encoders(brick, model.joints)
        use = [min(max(v, lo), hi) for v, (lo, hi) in zip(tgt, model.usable_ranges())]
        try:
            return move_enc(brick, model.joints, use, dps)
        except rt.Stop as e:
            brick.stop()
            now = encoders(brick, model.joints)
            stuck = [k for k in range(model.n) if abs(use[k] - now[k]) > 2 * PROGRESS_DEG]
            if not stuck or attempt == REPLANS:
                raise
            for k in stuck:
                model.block(k, now[k], 1 if use[k] > start[k] else -1)
                print("   joint {} stuck at {:+.0f} (wanted {:+.0f}): not going past that this run".format(
                    model.joints[k], now[k], use[k]))
            if replan is None:
                return
            tgt = replan()
            if tgt is None:
                raise rt.Stop("{} -- and no way round it".format(e))
            print("   found a way round it")


def go(brick, cam, model, target, dps, label, correct=True, carrying=None, heights=None, log=None):
    """Grab point to target (cm), then check with the camera and correct. Returns the
    measured error (cm) or None if it could not be checked."""
    joints = model.joints
    target = np.asarray(target, float)
    if AVOID["obstacles"]:
        travel(brick, cam, model, target, dps, label, carrying is not None, heights)
    else:
        tgt, why = model.reach(target, encoders(brick, joints))
        if tgt is None:
            raise rt.Stop("{}: {}".format(label, why))
        move_replan(brick, model, tgt, dps, replan=lambda: model.reach(target, encoders(brick, joints))[0])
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
        under = sorted(set(getattr(cam, "covered", ())) & set(model.markers))
        if under:
            print("   ({}: marker {} found under a cable)".format(label, ", ".join(map(str, under))))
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
        q_now = q_new = None
        if AVOID["obstacles"]:
            q_now = seen_q(model, poses, enc)
            q_new = q_now + (np.asarray(new, float) - np.asarray(enc, float)) * model.slope * ch.DEG
            if not AVOID["body"].segment_clear(q_now, q_new, AVOID["obstacles"], AVOID["margin"] / 2,
                                               carrying is not None):
                print("   ({}: {:.1f} cm off, but correcting would go too near the obstacle)".format(label, err))
                break
        print("   {}: {} {:.1f} cm off{}, correcting{}".format(
            label, what, err, "" if slip is None else " (joints {} deg from their encoders)".format(
                " / ".join("{:+.0f}".format(s) for s in slip)),
            " as far as it goes: " + why if why else ""))
        if q_now is None:
            move_replan(brick, model, new, dps)
        else:
            # near an obstacle: in steps, slop taken up, watched (one plain move: the
            # joints' slop and kick-back took the Dec 10-like sim arm 0.9 cm into the wall)
            why = follow(brick, cam, model, q_now, q_new, dps, carrying is not None, heights,
                         AVOID["margin"] / 2)
            if why:
                print("   ({}: stopped correcting: {})".format(label, why))
                break
    return err


# ----------------------------------------------------------------------------
# Obstacles: plan round them, move waypoint by waypoint, look at each one
# ----------------------------------------------------------------------------
AVOID = {"obstacles": [], "body": None, "margin": 1.5}
REPLANS_AROUND = 6


def update_obstacles(cam, heights, not_obstacles, known, args):
    """Every marker that is not a corner, the object, the destination or on the arm is on
    an obstacle (at --obstacle-height). Positions are remembered: one hidden behind the arm
    is still there."""
    poses = cam.look_poses(heights=heights)
    new = sorted(set(poses) - not_obstacles)
    if any(heights.get(i) != args.obstacle_height for i in new):
        for i in new:
            heights[i] = args.obstacle_height
        poses = cam.look_poses(heights=heights)     # again, at the right height
    known.update({i: poses[i] for i in new if i in poses})
    obs = collide.obstacles_from_markers(known, sorted(known), args.obstacle_length, args.obstacle_depth,
                                         args.obstacle_across)
    if [o.ids for o in obs] != [o.ids for o in AVOID["obstacles"]]:
        for o in obs:
            print("   obstacle: {}".format(o))
    AVOID["obstacles"] = obs
    cam.obstacles = obs
    return obs


def clear_way(cam, brick, model, obj, dest, heights):
    """Before moving at all: is there a way, clear of the obstacles, to the object and on
    from there (carrying it) to the destination? [(what, why not)] if not."""
    body, obs, margin = AVOID["body"], AVOID["obstacles"], AVOID["margin"]
    enc = encoders(brick, model.joints)
    q = seen_q(model, cam.look_poses(heights=heights), enc)
    p1, why = collide.plan(body, obs, q, obj, margin, False)
    if p1 is None:
        return [("object", why)]
    p2, why = collide.plan(body, obs, p1[-1], dest, margin, True)
    if p2 is None:
        return [("destination (carrying the object)", why)]
    print("   clear of the obstacle: {} waypoint(s) to the object, {} on to the destination".format(
        len(p1) - 2, len(p2) - 2))
    return []


class ReachView:
    """Keeps the window's "where the object can go" up to date for this arm: worked out
    again, in the background (with an obstacle a 3-joint arm takes several seconds), when
    the obstacles move; each new one also saved for slides, as seen by the camera and from
    above (data/reach_<arm>_<time>_camera.png, _top.png)."""

    def __init__(self, cam, table_cm):
        self.cam, self.table = cam, table_cm
        self.key = None
        self.region = None

    def update(self, model, obstacles, q_now, body, margin):
        key = (tuple(model.markers), tuple((o.ids, tuple(np.round(o.a)), tuple(np.round(o.b))) for o in obstacles))
        if key == self.key:
            return
        self.key = key
        if obstacles:
            print("   (working out where the object can go now, round the obstacle: a few seconds)")

        def work():
            region = reachmap.Region(model, obstacles, q_now=q_now, body=body, margin=margin)
            if self.key != key:          # the obstacles moved again meanwhile
                return
            self.region = region
            self.cam.set_reach(region)
            stem = ROOT / "data" / "reach_{}_{}".format("-".join(map(str, model.markers)), time.strftime("%Y%m%d_%H%M%S"))
            try:
                time.sleep(0.2)
                if self.cam._latest is not None:
                    cv2.imwrite(str(stem) + "_camera.png", self.cam.compose(self.cam._latest))
                cv2.imwrite(str(stem) + "_top.png", reachmap.top_view([region], table=self.table, obstacles=obstacles))
                saved = ", saved as {}_camera.png / _top.png".format(stem.relative_to(ROOT))
            except Exception as e:      # a picture not saved is no reason to stop
                saved = " (pictures not saved: {})".format(e)
            print("\n   where the object can go: {}{}".format(reachmap.legend(region)[0], saved))

        threading.Thread(target=work, daemon=True).start()


def seen_q(model, poses, enc):
    """Joint angles as the camera sees them (hidden middle links from their encoders);
    the encoder model's if the last link's marker is hidden too."""
    qm = model.q_from_enc(enc)
    if model.markers[-1] not in poses:
        return qm
    return model.q_seen(poses, near=qm, fill=qm)


def take_up_slop(model, dq, sits=None):
    """Motor degrees that turn the links by dq (rad), slop included: a joint turning back
    the way it came first has to cross its dead band before the link moves at all (the
    learned slop; angle = slope*enc + offset - h*direction). Without this, that link stays
    put while the others go on, and the arm leaves the planned path -- by up to the slop,
    far more than any margin (sim: into the wall).
    sits: where each link sits in its dead band, seen - q_from_enc(enc) (rad), from a look
    just now. Better than the way the motor last turned: a short move back leaves the link
    part way across (sim: LAST_DIR said "pushing", the shoulder sat mid-band and stayed put
    for 5 deg while the elbow swung into the wall)."""
    dq = np.asarray(dq, float)
    h = np.asarray(model.info.get("half_slop_rad") or [0.0] * model.n, float)
    moving = np.abs(dq) > 1e-5
    if sits is not None:
        # pushing up, the link trails the motor by |h|: the motor has |h| + sits to make up
        # first (0 if already pushing, 2|h| from the far side)
        p = np.clip(np.asarray(sits, float), -np.abs(h), np.abs(h))
        extra = np.where(moving, np.sign(dq) * np.abs(h) + p, 0.0)
        return (dq + extra) / (model.slope * ch.DEG)
    dm = np.where(moving, np.sign(dq / model.slope), 0.0)       # which way each motor turns
    last = np.array([LAST_DIR.get(p, 0) for p in model.joints], float)
    extra = np.where(dm == 0, 0.0, np.where(last == dm, 0.0, np.where(last == 0, h * dm, 2 * h * dm)))
    return (dq + extra) / (model.slope * ch.DEG)


WATCH_CM = 2.5     # a step planned within this much of the margin: the camera checks it


def follow(brick, cam, model, q_leg, w, dps, carrying, heights, keep):
    """One straight joint-space leg, q_leg (where the camera sees the links now) to w, in
    steps small enough near the obstacle that the joints not moving quite together (one done
    first, a stall and a retry) cannot cut a corner into it. Returns "" when there, else why
    it stopped (still clear: the caller plans again from what the camera sees).
    Targets count from the START of the leg (a joint's share of one small step can be under
    the 1 deg a move bothers with: counted from where it got to each time, it never moves
    at all -- sim: the elbow went on alone, into the wall); the slop is taken up once, on
    the first step, from where the camera saw each link sit in it."""
    body, obs, margin = AVOID["body"], AVOID["obstacles"], AVOID["margin"]
    enc_leg = np.asarray(encoders(brick, model.joints), float)
    sits = q_leg - model.q_from_enc(enc_leg)
    take_up = take_up_slop(model, w - q_leg, sits) - (w - q_leg) / (model.slope * ch.DEG)
    floor = min(keep, float(body.clearance(np.asarray(q_leg)[None], obs, carrying)[0]) - 0.3)
    for sq in collide.steps(body, obs, q_leg, w, carrying):
        tgt = enc_leg + (sq - q_leg) / (model.slope * ch.DEG) + take_up
        use = [min(max(v, lo), hi) for v, (lo, hi) in zip(tgt, model.usable_ranges())]
        if max(abs(t - u) for t, u in zip(tgt, use)) > 1.0:
            # that joint would stop at its end and the others go on without it, off the
            # plan (sim: the shoulder held at its end, the rest of the arm into the wall)
            return "a joint would run out of range"
        try:
            move_replan(brick, model, tgt, dps)     # a stuck joint: blocked there, stops
        except rt.Stop:
            brick.stop()
        got = encoders(brick, model.joints)
        if max(abs(u - g) for u, g in zip(use, got)) > 2 * PROGRESS_DEG:
            return "a joint did not get there"
        if float(body.clearance(sq[None], obs, carrying)[0]) < margin + WATCH_CM:
            # close: is the arm where the plan says? (a joint kicked round by the next one
            # turning -- Dec 10's shoulder -- or anything else the model does not know)
            seen = seen_q(model, cam.look_poses(n=2, heights=heights), got)
            c = float(body.clearance(seen[None], obs, carrying)[0])
            if c < floor:
                return "the camera sees it {:.1f} cm from the obstacle, closer than planned".format(c)
    return ""


def travel(brick, cam, model, target, dps, label, carrying, heights):
    """Grab point to (near) target without any part of the arm getting within the margin
    of an obstacle: plan in joint space from where the camera SEES the arm, go waypoint by
    waypoint, look at each, and plan again from where it really got to if the rest of the
    way is no longer clear (slop, a stuck joint)."""
    body, obs, margin = AVOID["body"], AVOID["obstacles"], AVOID["margin"]
    for attempt in range(REPLANS_AROUND):
        poses = cam.look_poses(heights=heights)
        enc = encoders(brick, model.joints)
        q = seen_q(model, poses, enc)
        path, why = collide.plan(body, obs, q, target, margin, carrying)
        if path is None:
            raise rt.Stop("{}: {}".format(label, why))
        if len(path) > 2:
            print("   {}: going round the obstacle ({} waypoints)".format(label, len(path) - 2))
        cam.show(extra=[("via", body.points(w)[0, model.n], 0, (0, 255, 255)) for w in path[1:-1]] +
                 [(label, target, 0, (0, 0, 255))], text="{}: planned round the obstacle".format(label),
                 path=[body.points(w)[0, model.n] for w in path])
        replan = False
        # Planned with the whole margin; on the way, half of it will do (each leg ends a
        # little off its waypoint -- slop, stick -- and the legs the shortcutting leaves
        # run right along the margin: held to all of it, every plan failed its own check).
        keep = margin / 2
        legs, backed = list(enumerate(path[1:], 1)), set()
        while legs:
            i, w = legs.pop(0)
            if i > 1:            # look where the last waypoint really put it
                poses = cam.look_poses(heights=heights)
                enc = encoders(brick, model.joints)
                q = seen_q(model, poses, enc)
                ok = lambda a, b: body.segment_clear(  # noqa: E731
                    a, b, obs, min(keep, float(body.clearance(a[None], obs, carrying)[0])) - 1e-6, carrying)
                if not ok(q, w):
                    back = path[i - 1]
                    if i - 1 not in backed and ok(q, back) and ok(back, w):
                        backed.add(i - 1)
                        print("   {}: off waypoint {}: back onto it first".format(label, i - 1))
                        legs.insert(0, (i, w))
                        w = back
                    else:
                        print("   {}: the arm is not quite where planned: planning again from here".format(label))
                        replan = True
                        break
            why = follow(brick, cam, model, q, w, dps, carrying, heights, keep)
            if why:
                print("   {}: on the way to waypoint {}: {}: planning again from here".format(label, i, why))
                replan = True
            if replan:
                break
            q = w
        if not replan:
            return
    raise rt.Stop("{}: could not get round the obstacle in {} tries".format(label, REPLANS_AROUND))


def behind(model, brick, target):
    """A point APPROACH_CM back from target along the line last joint -> grab point."""
    tgt, _ = model.reach(target, encoders(brick, model.joints))
    if tgt is None:
        return None
    q = model.q_from_enc(tgt)
    d = np.asarray(target, float) - model.pivots_world(q)[-1]
    return np.asarray(target, float) - APPROACH_CM * d / max(np.hypot(*d), 1e-9)


GRAB_TRIES = 2
CAME_ALONG = 0.5     # held if the object moves at least this share of the pull


def grab_and_check(brick, cam, grip, model, args, obj, pre, heights, run):
    """Close, then PULL back to the approach point and see whether the object came along.
    The camera decides, not the gripper: its "closed fully" came on every grip Dec 10,
    held or not. Held -> the object sits AT the grab point: refine the grab point."""
    before = cam.look_poses(heights=heights)
    g0 = model.grab_seen(before)
    o0 = before.get(args.object)
    c = grip.close()
    reading = ("DID NOT MOVE (raise --grip-duty)" if c["did_not_move"]
               else "holding something" if c["gripped"] else "closed fully")
    if c["did_not_move"]:
        print("   gripper: " + reading)
        run["steps"].append(["grip", reading])
        return False
    if pre is None or g0 is None or o0 is None:
        print("   gripper: {} (cannot check with the camera here: carrying on)".format(reading))
        run["steps"].append(["grip", reading + ", not checked"])
        return True
    go(brick, cam, model, pre, args.dps, "pull", correct=False, carrying=args.object, heights=heights,
       log=run["checks"])
    after = cam.look_poses(heights=heights)
    g1, o1 = model.grab_seen(after), after.get(args.object)
    if g1 is None or o1 is None:
        print("   gripper: {} (object or jaws hidden after the pull: carrying on)".format(reading))
        run["steps"].append(["grip", reading + ", hidden after pull"])
        return True
    pulled = float(np.hypot(*(g1 - g0)))
    came = float(np.hypot(*(o1[:2] - o0[:2])))
    if pulled < 2.0:
        held = True
        verdict = "the pull barely moved ({:.1f} cm): carrying on".format(pulled)
    else:
        held = came >= CAME_ALONG * pulled
        verdict = "object moved {:.1f} cm of my {:.1f} cm pull: {}".format(
            came, pulled, "HOLDING it" if held else "NOT holding it")
    print("   gripper: {}; {}".format(reading, verdict))
    run["steps"].append(["grip", "{}; {}".format(reading, verdict)])
    if held and after.get(model.markers[-1]) is not None:
        uv = ch.to_local(after[model.markers[-1]], o1[:2])
        if np.hypot(*(uv - model.tool)) < HELD_CM:
            old = model.tool.copy()
            model.tool = 0.5 * model.tool + 0.5 * uv
            model.save()
            print("   grab point refined by {:.1f} cm".format(float(np.hypot(*(model.tool - old)))))
    return held


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--object", type=int, default=31)
    ap.add_argument("--dest", type=int, default=12)
    ap.add_argument("--object-height", type=float, default=11.0)
    ap.add_argument("--dps", type=float, default=30)
    ap.add_argument("--grip-duty", type=int, default=50)
    ap.add_argument("--wiggle", type=float, default=35,
                    help="deg each motor turns to discover what it moves (must beat the slop, ~18 deg Dec 4)")
    ap.add_argument("--range", nargs=3, action="append", default=[], metavar=("PORT", "LO", "HI"),
                    help="a joint's range instead of measuring it (repeat per joint)")
    ap.add_argument("--speed-p", type=int, default=1500,
                    help="joint motors' speed-controller P gain (ev3dev default 1000)")
    ap.add_argument("--speed-i", type=int, default=180,
                    help="joint motors' speed-controller I gain (ev3dev default 60): higher = pushes "
                         "harder, sooner, against a heavy arm")
    ap.add_argument("--no-avoid", action="store_true", help="ignore obstacles")
    ap.add_argument("--obstacle-height", type=float, default=12.0, help="cm, the markers on top of it")
    ap.add_argument("--obstacle-length", type=float, default=16.5, help="cm, its long side")
    ap.add_argument("--obstacle-depth", type=float, default=3.0, help="cm, its short side")
    ap.add_argument("--obstacle-across", action="store_true",
                    help="one marker on it: the obstacle runs along the marker's y axis, not its x")
    ap.add_argument("--link-radius", type=float, default=3.5, help="cm, half a link's width (with its motor)")
    ap.add_argument("--jaw-cm", type=float, default=3.0, help="cm the jaw tips reach past the grab point")
    ap.add_argument("--object-radius", type=float, default=3.5, help="cm, the carried object's radius")
    ap.add_argument("--margin", type=float, default=1.5, help="cm the body keeps from obstacles")
    ap.add_argument("--find-covered", action="store_true",
                    help="also find arm markers a cable lies across (slower camera)")
    ap.add_argument("--reuse", action="store_true",
                    help="use the arm learned last time if the camera shows the same body (default: learn it now)")
    ap.add_argument("--relearn", action="store_true", help="(the default now; kept so old commands still work)")
    ap.add_argument("--sweep-max", type=float, default=rt.RANGE_MAX,
                    help="furthest a range sweep pushes each way, motor deg (Dec 10: A and B reached the "
                         "150 cap without a stop)")
    ap.add_argument("--reteach", action="store_true")
    ap.add_argument("--teach-by-jog", action="store_true", help="jog the jaws around the object to teach the grab point")
    args = ap.parse_args()
    rt.STALL_S = 1.0
    rt.RANGE_MAX = args.sweep_max
    given = {p.upper(): (float(lo), float(hi)) for p, lo, hi in args.range}
    heights = {args.object: args.object_height, args.dest: 0.0}
    ws = vision.load_workspace()
    corner_ids = [int(k) for k in ws["corners_cm"]]
    skip_ids = set(corner_ids) | {args.object, args.dest}
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "runs": []}
    out = ROOT / "data" / "chain_pick_place_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))

    table = np.array([ws["corners_cm"][k] for k in ws["corners_cm"]], float)
    cam = PoseCamera(args.camera, am.Planes(ws), corner_ids, table_cm=(table.min(0), table.max(0)))
    cam.ignore |= skip_ids
    cam.find_covered = args.find_covered
    try:
        with Brick(args.host, args.port) as brick:
            found = brick.scan()
            grip = gripper_mod.Gripper(brick, duty=args.grip_duty)
            if grip.port not in found:
                raise SystemExit("gripper motor {} (config/gripper.json) not found: {}".format(grip.port, found))
            ports = sorted(p for p in found if p != grip.port)
            print("Motors: {}. Gripper: {}. Possible joints: {}".format(found, grip.port, ports))
            try:
                g = brick.gains(ports, args.speed_p, args.speed_i)
                print("Joint motors push harder under load: speed gains {}".format(
                    ", ".join("{} P{} I{}".format(p, v["speed_p"], v["speed_i"]) for p, v in sorted(g.items()))))
            except Exception as e:      # an old server.py on the brick
                print("(could not set the motors' gains -- copy the new brick/server.py over: {})".format(e))
            # A self-model: by default the arm learns its body afresh on every run (any number
            # of joints, any link lengths). --reuse skips that for an arm it has learned before,
            # but only once the camera confirms it is still the same body.
            model = None
            try:
                if args.reuse:
                    here = sorted(set(cam.look_poses()) - skip_ids)
                    model = next((m for m in ch.saved_arms()
                                  if set(m.markers) == set(here) and set(m.joints) <= set(ports)), None)
                    if model is None:
                        print("--reuse: no saved arm with markers {}: learning it".format(here))
                    else:
                        print("--reuse: saved arm ({}):\n{}".format(model.info.get("saved"), model.describe()))
                        brick.coast()
                        input("\n1) Put the arm in its HOME pose, clear the table around it, then Enter ")
                        brick.reset(ports)
                        cam.expect |= set(model.markers)
                        shift = rezero_arm(brick, cam, model, args.dps)
                        err = None if shift is None else model.body_error(cam.look_poses())
                        if err is None:
                            print("   a link marker is hidden: learning the arm instead")
                            model = None
                        elif err > BODY_CHANGED_CM:
                            print("   my markers sit up to {:.1f} cm from where that body puts them: "
                                  "the arm has changed, learning it again".format(err))
                            model = None
                        else:
                            print("   same body (markers within {:.1f} cm); re-zeroed, home is {} motor deg "
                                  "from last time".format(err, " / ".join(
                                      "{} {:+.0f}".format(p, d) for p, d in zip(model.joints, shift))))
                            record["rezero_deg"] = list(shift)
                            model.save()
                if model is None:
                    brick.coast()
                    input("\n1) Put the arm in its HOME pose, clear the table around it, then Enter ")
                    brick.reset(ports)
                    cam.look_poses()
                    print("   arm markers in view: {}".format(sorted(cam.expect)))
                    print("\n2) Finding my joints: each motor turns {:.0f} deg and back".format(args.wiggle))
                    disc = {}
                    record["discover"] = disc
                    try:
                        joints, markers, still, note = discover_arm(brick, cam, ports, args.dps, args.wiggle,
                                                                    skip_ids, record=disc)
                    except ValueError as e:
                        raise rt.Stop("could not work out the arm: {}".format(e))
                    print("   {} joint(s), shoulder first: {}; their link markers: {}{}".format(
                        len(joints), joints, markers,
                        "; motors {} moved nothing (not joints)".format(still) if still else ""))
                    if note:
                        print("   " + note)
                    disc.update({"joints": joints, "markers": markers, "still": still, "note": note})
                    print("\n3) Joint ranges (slowly, each way until it stops)")
                    ranges = measure_ranges(brick, joints, given)
                    print("\n4) Learning my shape: each joint alone through its range")
                    try:
                        model, rows = learn_arm(brick, cam, joints, markers, ranges, args.dps)
                    except ValueError as e:
                        raise rt.Stop("could not learn the shape: {}".format(e))
                    model.tool = None if args.reteach else ch.saved_tool(model.markers)
                    cam.expect |= set(model.markers)
                    record["learn"] = {"rows": [[r[0], {str(k): v for k, v in r[1].items()}, r[2]] for r in rows],
                                       "info": model.info}
                    print(model.describe())
                    print("   pivot fit (cm): {}   slop (deg): {}".format(
                        " / ".join("{:.2f}".format(v) for v in model.info["pivot_fit_cm"]),
                        " / ".join("{:.0f}".format(v) for v in model.info["slop_deg"])))
                    if max(model.info["pivot_fit_cm"]) > MAX_PIVOT_FIT_CM:
                        print("   A joint does not turn about one point (want under {} cm): a loose or "
                              "tilted marker, or a wrong marker height?".format(MAX_PIVOT_FIT_CM))
                        for m in model.markers:
                            miss = sum(m not in r[1] for r in rows)
                            if miss > len(rows) // 4:
                                print("   marker {} was NOT SEEN in {} of {} poses: too little to learn its "
                                      "link from (cable over it? check with lab/covered_check.py)".format(
                                          m, miss, len(rows)))
                        if input("   Use it anyway? [y/N] ").strip().lower() != "y":
                            raise rt.Stop("shape fit too rough: not saved")
                    model.save()

                # Obstacles: any other marker on the table ---------------------------------------
                obstacle_poses = {}
                not_obstacles = set(corner_ids) | {args.object, args.dest} | set(model.markers)
                AVOID["body"] = collide.Body(model, args.link_radius, args.jaw_cm, args.object_radius)
                AVOID["margin"] = args.margin
                if not args.no_avoid:
                    update_obstacles(cam, heights, not_obstacles, obstacle_poses, args)

                # 5. Teach -----------------------------------------------------------------------
                if model.tool is None or args.reteach:
                    grip.open()
                    move_enc(brick, model.joints, [0.0] * model.n, args.dps)
                    if args.teach_by_jog:
                        input("\n5) Put the object (marker {} on top) where the arm can reach, then Enter ".format(args.object))
                        poses = cam.look_poses(heights=heights)
                        if args.object not in poses:
                            raise rt.Stop("object marker {} not seen".format(args.object))
                        obj = poses[args.object][:2]
                        print("   object at ({:.1f}, {:.1f}) cm. Jog the OPEN jaws around it.".format(*obj))
                        jog(brick, model.joints, model.ranges, "GRAB")
                    else:
                        input("\n5) Where do I grab? (once) My jaws are open and I stay still: set the object "
                              "(marker {} on top)\n   between my jaws, hands clear of the markers, then Enter ".format(args.object))
                    time.sleep(0.3)
                    poses = cam.look_poses(heights=heights)
                    if args.object not in poses:
                        raise rt.Stop("object marker {} not seen".format(args.object))
                    obj = poses[args.object][:2]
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
                reach = ReachView(cam, (table.min(0), table.max(0)))
                while True:
                    poses = cam.look_poses(heights=heights)
                    if not args.no_avoid:
                        update_obstacles(cam, heights, not_obstacles, obstacle_poses, args)
                    reach.update(model, AVOID["obstacles"], seen_q(model, poses, encoders(brick, model.joints)),
                                 AVOID["body"], AVOID["margin"])
                    cam.show(text="ready: put the object in the green area (s in this window: save a picture)")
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
                    if not refused and not args.no_avoid:
                        update_obstacles(cam, heights, not_obstacles, obstacle_poses, args)
                        if AVOID["obstacles"]:
                            refused = clear_way(cam, brick, model, obj, dest, heights)
                    if refused:
                        run["refused"] = "; ".join("{}: {}".format(*r) for r in refused)
                        print("   REFUSED: " + run["refused"])
                        continue
                    kw = dict(heights=heights, log=run["checks"])
                    try:
                        held = False
                        for attempt in range(GRAB_TRIES):
                            grip.open()
                            if attempt:
                                p0 = cam.look_poses(heights=heights)
                                if args.object not in p0:
                                    print("   object marker {} not seen any more".format(args.object))
                                    break
                                obj = p0[args.object][:2]
                                print("   try {}: object now at ({:.1f}, {:.1f})".format(attempt + 1, *obj))
                            pre = behind(model, brick, obj)
                            if pre is not None and model.reach(pre, encoders(brick, model.joints))[0] is None:
                                pre = None
                            if pre is not None:
                                go(brick, cam, model, pre, args.dps, "approach", **kw)
                            err = go(brick, cam, model, obj, args.dps, "object", **kw)
                            run["steps"].append(["at object", err])
                            held = grab_and_check(brick, cam, grip, model, args, obj, pre, heights, run)
                            if held:
                                break
                            print("   the object did not come with me: opening, trying again")
                        if not held:
                            grip.open()
                            raise rt.Stop("could not get hold of the object in {} tries".format(GRAB_TRIES))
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
