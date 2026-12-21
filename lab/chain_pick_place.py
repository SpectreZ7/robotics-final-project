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
  4. learn      each joint alone through its range; pivots, gearing, offsets, slop (the
                link followed through its dead band pose by pose, from its own sweep); the
                joint order is checked again here and corrected if discovery got it wrong
  5. teach      (once; --reteach) set the object between the OPEN jaws, Enter
  6. fetch      object (marker 31) -> destination (marker 12), corrected by the camera; a
                stuck joint is planned round; after closing it pulls back and the camera
                checks the object came along (else tries again)
Obstacles: any other marker on the table is on top of an obstacle (--obstacle-height 12,
footprint --obstacle-length 16.5 x --obstacle-depth 3 cm; markers within one length of each
other are one obstacle). The arm plans round it in joint space with its whole learned body
(links --link-radius 4.3 cm either side of the line through its joints, jaws --jaw-cm 3 past
the grab point, the gripper --gripper-width 8.3 cm across its jaws, the carried object
--object-radius 2.75), --margin 1.5 cm clear, and
refuses if there is no way. --no-avoid: ignore obstacles.
The camera window is live all the time. At "6)" it shows where the object can go for the
arm just learned (green; amber: in reach but not clear of the obstacle from where the arm
is -- or, with the destination marker in view, not on from there to the destination
carrying the object), saved in data/reach_<arm>_<time>_camera.png / _top.png; s in the
window saves it; m at the prompt looks again and redraws it (after moving the box or the
destination). Obstacle changes go in the run's record (obstacle_log).
lab/reach_map.py shows the same for every arm learned so far, side by side.
Ctrl-C brakes everything. Results: data/chain_pick_place_<time>.json.
--rviz (or EV3_RVIZ=1; --no-rviz overrides it): RViz follows the run as it happens
(simulator/rviz_mirror.py: the calibration step by step, the plan before the arm moves, the arm
as it moves). Off by default; it only watches and never talks to the brick or the camera.
--simulate (or EV3_SIMULATE=1; --no-simulate overrides it): before each fetch, the whole fetch
(pick, carry to the destination, home) is first simulated with the arm just learned and the
obstacles seen (simulator/sim_gate.py, the simulator with this script's own planner, body and
margin), and played in RViz if --rviz is on. The real arm moves only if the simulation finishes
without a collision; otherwise the fetch is refused, saying why. It can only stop a fetch,
never change how the arm moves.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = Path(__file__).resolve().parents[1] / "simulator"   # --rviz / --simulate (not moved with ROOT)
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


class _NoMirror:
    """Without --rviz: every RV.post() does nothing."""
    def post(self, kind, **data):
        pass

    def close(self):
        pass

    def wait_played(self, timeout=None):
        pass


# --rviz: RViz follows the run (simulator/rviz_mirror.py). It only gets values this script
# already has (encoders read, camera poses, results) and never talks to the brick or the
# camera, so the arm moves exactly as without it.
RV = _NoMirror()

APPROACH_CM = 6.0
GOOD_CM = 1.0
HELD_CM = 6.0
CORRECTIONS = 4
MORE_CORRECTIONS = 4   # after CORRECTIONS, up to this many more while each still gets it 0.3 cm nearer
GRIP_CM = 1.5          # at the object: corrections go on (up to all of the MORE) until this near
HOLD_NOISE_CM = 1.5    # the bottle's top marker and the grab point disagree by this much anyway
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
        self._marks_at = 0.0
        self.keys = []                              # keys pressed in the window
        self.shown = None
        self._cond = threading.Condition()
        self._latest, self._count = None, 0
        self._running = True
        self._thread = threading.Thread(target=self._live, daemon=True)
        self._thread.start()

    # the live window --------------------------------------------------------------
    def _live(self):
        drawn = detected = 0.0
        det = vision.make_detector(vision.load_workspace()["aruco_dict"])   # its own: not shared across threads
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
            if drawn - detected > 0.15:
                # the marker outlines from THIS moment's picture (from the last look they
                # stayed where things had been: "the red square was not on the object")
                detected = drawn
                _, corners, ids = vision.detect(det, frame)
                self._live_marks = (corners, ids)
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
        corners, ids = getattr(self, "_live_marks", (None, None))
        if ids is not None and len(ids):
            cv2.aruco.drawDetectedMarkers(img, corners, ids)
        _, _, quads = self._marks
        for quad, label in (quads if time.time() - self._marks_at < 1.0 else []):
            cv2.polylines(img, [quad], True, (0, 165, 255), 2)
            cv2.putText(img, label, tuple(int(v) for v in quad[0, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        if self._obstacle_px[0] is not self.obstacles:        # projected once per change
            h = 0.0     # drawn where it stands on the table, like the green map (Dec 17: drawn
                        # round its top, 12 cm up, it sat ~8 cm off the map and confused everyone)
            self._obstacle_px = (self.obstacles, [np.array([self.planes.to_px(c, h) for c in ob.outline()],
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
        # drawn at the object's top (its marker), not the table: seen at an angle, the
        # map on the table and the marker 11 cm up were ~8 cm apart in the picture, and the
        # box's outline (drawn at its top) sat over green (Dec 17: "I don't understand this")
        img, mask, lines = reachmap.overlay(region, self.planes, size=(shape[1], shape[0]),
                                            height_cm=getattr(self, "reach_h", 0.0))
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
        self._marks, self._marks_at = (drawn[0], drawn[1], quads), time.time()
        self.last.update(out)
        return out


def encoders(brick, joints):
    pos = brick.positions(joints)
    RV.post("enc", enc={p: pos[p] for p in joints})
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
            done = rt.move_joints(brick, joints, target, dps)
            # (--rviz) where the move ended: move_joints has just read it, no extra brick call
            RV.post("enc", enc={p: float(v) for p, v in zip(joints, done[0])})
            return done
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
        RV.post("discover_start", port=p, wiggle=wiggle)
        looks = [cam.look_poses()]
        start = encoders(brick, [p])[0]
        look_enc = [start]       # (--rviz) where the motor was sent for each look
        for d in (1, -1):
            try:
                move_enc(brick, [p], [start + d * wiggle], dps)
                looks.append(cam.look_poses())
                look_enc.append(start + d * wiggle)
            except rt.Stop:
                brick.stop()
        move_enc(brick, [p], [start], dps)
        RV.post("discover_looks", port=p, enc=[float(e) for e in look_enc], wiggle=float(wiggle),
                looks=[{int(i): [float(v) for v in pose[:3]] for i, pose in lk.items() if i not in skip_ids}
                       for lk in looks])
        went = len(looks) > 1
        if not went:
            # Dec 18: the shoulder (D) jammed after a rewire; it was taken for "not a joint"
            # and the arm learned with its shoulder limp, swinging as the others moved
            raise rt.Stop("motor {} could not turn either way: jammed, or its cable is on the wrong "
                          "motor. Free it (turn that joint by hand, motors limp) and run again".format(p))
        # each marker: across the widest pair of looks it was seen in (the two ends first)
        pairs = [(looks[1], looks[2])] if len(looks) == 3 else []
        pairs += [(looks[0], lk) for lk in looks[1:]]
        turned_by[p] = {}
        for i in set().union(*looks) - set(skip_ids):
            turned_by[p][i] = next((ch.turned(a, b)[i] for a, b in pairs if i in a and i in b), None)
        seen = {i: v for i, v in turned_by[p].items() if v is not None}
        RV.post("discover_motor", port=p, turned=dict(seen))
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
        RV.post("range_start", port=p)
        if p in given:
            out.append(given[p])
            RV.post("range", port=p, used=list(given[p]), given=True)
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
        RV.post("range", port=p, lo=float(lo), hi=float(hi), lo_hit=lo_hit, hi_hit=hi_hit, used=[float(v) for v in r])
    return out


def learn_arm(brick, cam, joints, markers, ranges, dps, n_poses=LEARN_POSES):
    """Each joint alone up through its range and back down (the others at home), looking
    at every pose. Both directions, so the fit can tell gearing from slop."""
    rows, blocked = [], []
    ranges = [list(r) for r in ranges]
    last_dir = [0] * len(joints)
    for k, p in enumerate(joints):
        RV.post("learn_joint", k=k, port=p)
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
            RV.post("learn_pose", i=len(rows), seen={m: list(poses[m][:2]) for m in markers if m in poses})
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
    # back home one joint at a time, the last link first and the shoulder last: a joint
    # turning shoves the link before it round inside that link's band (all at once, the
    # sim's Dec 10-like shoulder was left 7 deg from the side it was taken to be on, and
    # every slop take-up after that was 7 deg out -- into the wall)
    pose = [o * s for o, s in zip(out, side)]
    for k in reversed(range(model.n)):
        pose[k] = 0.0
        move_enc(brick, model.joints, pose, dps)
    time.sleep(0.4)
    return model.rezero(look_all(cam, model.markers), [-s for s in side])


def look_all(cam, markers, tries=5, **kw):
    """A look with every one of markers in it if one of a few has them (a hand or a cable
    over a marker for a moment), else the last look. (One look with a marker hidden and
    --reuse learned the whole arm again: the sim, and likely Dec 17's "reuse never works")"""
    poses = {}
    for i in range(tries):
        poses = cam.look_poses(**kw)
        if all(m in poses for m in markers):
            break
        time.sleep(0.3)
    return poses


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
OVER_RANGE_DEG = 5.0  # a leg's motor target may be clipped by this much at a range end (the camera corrects)
END_DEG = 8.0        # a stall this near a joint's range end is the end, not a block
STALL_RETRIES = 2     # a stalled move is pushed again from rest this often before the joint counts as blocked


def at_range_end(model, k, start, want, now):
    """Joint k, sent from start towards want, stopped at now: is that the end of its range
    (where the range sweep found the motor stalls, or the drive range past it), not
    something in the way?"""
    lo, hi = model.ranges[k]
    return (want > start and now >= hi - END_DEG) or (want < start and now <= lo + END_DEG)


def move_replan(brick, model, tgt, dps, replan=None):
    """Move to encoder targets. If a joint gets stuck on the way (Dec 10: twice, and the
    fetch gave up and went home), that joint goes no further that way this run
    (model.block) and replan() gives new targets round it, up to REPLANS times. With
    replan=None it just stops where it got to (the caller looks and corrects from there)."""
    for attempt in range(REPLANS + 1):
        start = encoders(brick, model.joints)
        use = [min(max(v, lo), hi) for v, (lo, hi) in zip(tgt, model.drive_ranges())]
        try:
            return move_enc(brick, model.joints, use, dps)
        except rt.Stop as e:
            brick.stop()
            # a stall is often just friction (Dec 17: the shoulder at 100% dragging the bottle
            # on a 58 cm arm stalled once and was blocked for the rest of the run): push again
            # from rest, twice, before believing something is in the way
            for _ in range(STALL_RETRIES):
                try:
                    return move_enc(brick, model.joints, use, dps)
                except rt.Stop as e2:
                    brick.stop()
                    e = e2
            now = encoders(brick, model.joints)
            short = [k for k in range(model.n) if abs(use[k] - now[k]) > 2 * PROGRESS_DEG]
            # stalled at the end of its range: that IS the end (where the range sweep found
            # the motor stalls), not something in the way. (Dec 17: the elbow stalled 2 deg
            # from its end, was "blocked" there, and the object went "out of reach".)
            at_end = [k for k in short if at_range_end(model, k, start[k], use[k], now[k])]
            stuck = [k for k in short if k not in at_end]
            if not stuck:
                for k in at_end:
                    print("   (joint {} at the end of its range, {:+.0f}: as far as it goes)".format(
                        model.joints[k], now[k]))
                return      # near enough: the camera looks and corrects from here
            if attempt == REPLANS:
                raise e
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


def go(brick, cam, model, target, dps, label, correct=True, carrying=None, heights=None, log=None,
       need_cm=None):
    """Grab point to target (cm), then check with the camera and correct. Returns the
    measured error (cm) or None if it could not be checked. need_cm: past CORRECTIONS, go
    on correcting while further off than this, getting nearer each time or not."""
    joints = model.joints
    target = np.asarray(target, float)
    if AVOID["obstacles"]:
        travel(brick, cam, model, target, dps, label, carrying is not None, heights)
    else:
        enc = encoders(brick, joints)
        tgt, why = model.reach(target, enc)
        if tgt is None:
            raise rt.Stop("{}: {}".format(label, why))
        # from where the camera sees the links, their slop taken up (the encoders alone put
        # the Dec 11 shoulder anywhere in its 20 deg band: the first move landed 4-10 cm off)
        poses = cam.look_poses(n=3, heights=heights)
        if model.markers[-1] in poses:
            q_aim, q_s, _, _ = model.correction_q(enc, poses, target, fill=enc_guess(model, enc))
            tgt = model.motor_targets(enc, q_s, q_aim)
        else:
            q_aim = model.q_from_enc(tgt)
            tgt = np.asarray(enc, float) + take_up_slop(model, q_aim - model.q_from_enc(enc))
        move_replan(brick, model, tgt, dps, replan=lambda: model.reach(target, encoders(brick, joints))[0])
    err, best = None, np.inf
    for k in range(CORRECTIONS + MORE_CORRECTIONS + 1):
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
        gained, best = best - err, min(best, err)
        # past CORRECTIONS only while it is still getting there (Dec 17: let go of the bottle
        # 5 cm short after 4 corrections, the last few getting it nearer) -- or, with need_cm
        # (at the object), while too far off for the jaws: with the shoulder's play each
        # correction lands 1-3 cm either way, and closing on the fourth whatever it was
        # missed the bottle (rehearsal, Dec 17 arm: closed 2-3 cm off, twice, BLOCKED)
        if need_cm is None:
            done = k >= CORRECTIONS and (gained < 0.3 or err <= 2 * GOOD_CM)
        else:
            done = k >= CORRECTIONS and err <= need_cm
        if not correct or err <= GOOD_CM or k == CORRECTIONS + MORE_CORRECTIONS or done:
            break
        q_new, q_now, slip, why = model.correction_q(enc, poses, aim, fill=enc_guess(model, enc))
        row["slip_deg"] = None if slip is None else list(slip)
        if q_new is None:
            print("   ({}: correction not possible: {})".format(label, why))
            break
        new = model.motor_targets(enc, q_now, q_new)
        if AVOID["obstacles"]:
            # half the margin -- or, by the box (an object right next to it), no closer than
            # now and at least GOAL_MIN_CM (a correction may not edge it in, one by one)
            c_now, c_new = AVOID["body"].clearance(np.array([q_now, q_new]), AVOID["obstacles"], carrying is not None)
            m = min(AVOID["margin"] / 2, min(c_now, c_new) - collide.SLACK_CM)
            if (c_new < min(AVOID["margin"] / 2, max(collide.GOAL_MIN_CM, c_now)) or
                    not AVOID["body"].segment_clear(q_now, q_new, AVOID["obstacles"], m, carrying is not None)):
                print("   ({}: {:.1f} cm off, but correcting would go too near the obstacle)".format(label, err))
                break
        print("   {}: {} {:.1f} cm off{}, correcting{}".format(
            label, what, err, "" if slip is None else " (joints {} deg from their encoders)".format(
                " / ".join("{:+.0f}".format(s) for s in slip)),
            " as far as it goes: " + why if why else ""))
        if not AVOID["obstacles"]:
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
AVOID = {"obstacles": [], "body": None, "margin": 2.0}
REPLANS_AROUND = 6      # plans in a row that get no nearer the target: then it gives up
REPLANS_MAX = 15        # plans in all, however it is going
PROGRESS_CM = 2.0       # nearer than this to the target than its best so far: progress
# On the way it stops only this near an obstacle (the body model is the real size since
# Dec 17). It used to stop at half the margin AND closer than planned: the arm drifts ~1 cm
# off any plan (load play, slop, the camera), so with the margin 1.5 it stopped at 0.75 cm,
# backed off, planned again, six times, and gave up a few cm from the destination with
# 2+ cm to spare. The margin is the room to drift; this is the line it may not cross.
STOP_CM = 0.5


OFF_TABLE_CM = 10.0   # a marker further than this outside the table's corners is not on an obstacle
HIDDEN_NEAR_CM = 15.0  # a remembered marker not seen now is kept only if the arm or the object is this near
OBSTACLE_LOG = []      # every change of the obstacles, for the run's record


def update_obstacles(cam, heights, not_obstacles, known, args):
    """Every marker that is not a corner, the object, the destination or on the arm is on
    an obstacle (at --obstacle-height). known: their positions, remembered between looks,
    so one hidden behind the arm or the object is still there -- but only then:
      - a marker not seen now, with nothing near it that could hide it, is gone;
      - a marker not seen now whose box-mate WAS seen, somewhere else, went with the box.
    (Dec 11 17:21: the box was moved, one of its markers was remembered where it had been,
    and the obstacle was drawn from there to the other one, across the arm's way to the
    destination: every fetch after that refused.)"""
    poses = cam.look_poses(heights=heights)
    new = sorted(set(poses) - not_obstacles)
    if any(heights.get(i) != args.obstacle_height for i in new):
        for i in new:
            heights[i] = args.obstacle_height
        poses = cam.look_poses(heights=heights)     # again, at the right height
    # only markers ON the table (Dec 11: something on the cloth beside it read as a marker,
    # became an obstacle, and -- remembered -- stayed one all run). Not too strict: a box
    # marker 12 cm up by the front edge read 4 cm past it.
    ws = vision.load_workspace()
    corners = np.array(list(vision.corners_cm(ws).values()), float)
    lo, hi = corners.min(0) - OFF_TABLE_CM, corners.max(0) + OFF_TABLE_CM
    off = [i for i in new if i in poses and not np.all((lo <= poses[i][:2]) & (poses[i][:2] <= hi))]
    for i in off:
        if i not in getattr(update_obstacles, "told", set()):
            print("   (marker {} at ({:.0f}, {:.0f}) cm is off the table: not an obstacle)".format(i, *poses[i][:2]))
            update_obstacles.told = getattr(update_obstacles, "told", set()) | {i}
    seen = {i: poses[i] for i in new if i in poses and i not in off}
    corner_ids = {int(k) for k in ws["corners_cm"]}
    # what could hide a box marker 12 cm up: the arm, the object -- not a flat marker (Dec 17:
    # the destination marker beside where the box had been kept its marker "hidden" there,
    # an obstacle with no box, amber everywhere near it)
    hiders = [poses[i][:2] for i in poses if i in not_obstacles and i not in corner_ids
              and heights.get(i, 1.0) > 0.0]
    anywhere = {i: poses[i] for i in new if i in poses}        # off the table too
    before = [o.ids for o in AVOID["obstacles"]]
    for i in sorted(set(known) - set(seen)):
        mates = [j for j in anywhere if j in known and np.hypot(*(known[j][:2] - known[i][:2])) < args.obstacle_length]
        moved = [j for j in mates if np.hypot(*(anywhere[j][:2] - known[j][:2])) > 2.0]
        hidden = any(np.hypot(*(np.asarray(h) - known[i][:2])) < HIDDEN_NEAR_CM for h in hiders)
        if moved or not hidden:
            print("   (obstacle marker {} not seen{}: forgetting where it was)".format(
                i, ", and marker {} moved".format(moved[0]) if moved else ""))
            del known[i]
    known.update(seen)
    obs = collide.obstacles_from_markers(known, sorted(known), args.obstacle_length, args.obstacle_depth,
                                         args.obstacle_across)
    changed = [o.ids for o in obs] != before or any(
        max(np.hypot(*(o.a - p.a)), np.hypot(*(o.b - p.b))) > 1.0 for o, p in zip(obs, AVOID["obstacles"]))
    if [o.ids for o in obs] != before:
        for o in obs:
            print("   obstacle: {}".format(o))
        if not obs and before:
            print("   no obstacles now")
    if changed:
        OBSTACLE_LOG.append({"time": time.strftime("%H:%M:%S"),
                             "markers": {str(i): [round(float(v), 2) for v in known[i]] for i in sorted(known)},
                             "seen_now": sorted(seen),
                             "obstacles": [{"ids": list(o.ids), "a": o.a.round(2).tolist(), "b": o.b.round(2).tolist(),
                                            "r": float(o.r)} for o in obs]})
    AVOID["obstacles"] = obs
    cam.obstacle_h = args.obstacle_height
    cam.obstacles = obs
    RV.post("obstacles", obstacles=[(o.a.tolist(), o.b.tolist(), o.r, list(o.ids)) for o in obs])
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
    RV.post("plan", legs=[[q.tolist() for q in p1], [q.tolist() for q in p2]],
            text="clear of the obstacle: {} waypoint(s) to the object, {} on to the destination".format(
                len(p1) - 2, len(p2) - 2))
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

    def update(self, model, obstacles, q_now, body, margin, dest=None):
        # the same unless an obstacle came, went or moved over 2 cm, or the destination
        # moved over 2 cm (the camera's jitter alone would start the working-out again)
        if dest is not None and not obstacles:
            dest = None             # no obstacle: anywhere in reach can be carried anywhere in reach
        if (self.key is not None and self.key[0] == tuple(model.markers) and len(self.key[1]) == len(obstacles)
                and all(o.ids == p.ids and max(np.hypot(*(o.a - p.a)), np.hypot(*(o.b - p.b))) <= 2.0
                        for o, p in zip(obstacles, self.key[1]))
                and (self.key[2] is None) == (dest is None)
                and (dest is None or np.hypot(*(np.asarray(dest) - self.key[2])) <= 2.0)):
            return
        key = (tuple(model.markers), list(obstacles), None if dest is None else np.asarray(dest, float))
        self.key = key
        if obstacles:
            print("   (working out where the object can go now, round the obstacle{}: a few seconds)".format(
                " and on to the destination" if dest is not None else ""))

        def work():
            region = reachmap.Region(model, obstacles, q_now=q_now, body=body, margin=margin, dest=key[2])
            if self.key != key:          # the obstacles moved again meanwhile
                return
            self.region = region
            self.cam.set_reach(region)
            RV.post("reach", region=region)
            stem = ROOT / "data" / "reach_{}_{}".format("-".join(map(str, model.markers)), time.strftime("%Y%m%d_%H%M%S"))
            try:
                time.sleep(0.2)
                if self.cam._latest is not None:
                    cv2.imwrite(str(stem) + "_camera.png", self.cam.compose(self.cam._latest))
                cv2.imwrite(str(stem) + "_top.png", reachmap.top_view([region], table=self.table, obstacles=obstacles))
                saved = ", saved as {}_camera.png / _top.png".format(stem.relative_to(ROOT))
            except Exception as e:      # a picture not saved is no reason to stop
                saved = " (pictures not saved: {})".format(e)
            lines = reachmap.legend(region)
            print("\n   where the object can go: {}{}".format(lines[0], saved))
            for line in lines[1:]:
                print("   " + line)

        threading.Thread(target=work, daemon=True).start()


def enc_guess(model, enc):
    """Joint angles from the encoders alone: the mid-band angle, less the half band the way
    each motor last turned (the link trails it). Taken for a link whose marker is hidden:
    at mid-band, the slop take-up was half a band out -- an 18 deg band, a link jumping 9
    deg (sim: into the wall)."""
    d = np.array([LAST_DIR.get(p, 0) for p in model.joints], float)
    return model.q_from_enc(enc) - model.half_slop() * d


def rviz_snapshot(model):
    """The learned arm for --rviz (a copy: the run keeps changing its own)."""
    if isinstance(RV, _NoMirror):
        return None
    try:
        import rviz_mirror
        return rviz_mirror.snapshot(model)
    except Exception:
        return None


def simulate_first(brick, model, obj, dest, args, run):
    """--simulate: the whole fetch in the simulator before the arm moves (simulator/sim_gate.py),
    played in RViz with --rviz. [] if it finishes without a collision, else [("simulation", why)].
    Only reads the encoders: it never moves the arm. If the simulation itself fails, the
    fetch is refused too (the arm goes only on a clean simulation)."""
    play_speed = 2.0
    try:
        if str(SIMULATOR) not in sys.path:
            sys.path.append(str(SIMULATOR))
        import rviz_mirror
        import sim_gate
        play_speed = rviz_mirror.PLAY_SPEED
        arm = rviz_mirror.arm_from(rviz_mirror.snapshot(model))
        enc = encoders(brick, model.joints)
        obs = [] if args.no_avoid else [(o.a.tolist(), o.b.tolist(), o.r, list(o.ids)) for o in AVOID["obstacles"]]
        print("   simulating the fetch first (pick, carry to the destination, home) ...")
        v = sim_gate.check(arm, enc, obj, dest, obs, args.margin, args.object_radius, args.link_radius,
                           args.jaw_cm, args.dps, gripper_width=getattr(args, "gripper_width", None))
    except Exception as e:
        why = "the simulation could not run ({}: {})".format(type(e).__name__, e)
        v = {"ok": False, "verdict": "REFUSED: " + why, "reason": why, "report": [], "steps": [],
             "duration_s": 0.0, "closest_cm": None, "solution": None}
    for line in v["report"]:
        print("     " + line)
    saved = " (saved as {})".format(os.path.relpath(v["solution"], SIMULATOR.parent)) if v.get("solution") else ""
    print("   simulation: {}{}".format(v["verdict"], saved))
    run["simulation"] = {"ok": v["ok"], "verdict": v["verdict"], "duration_s": v["duration_s"],
                         "closest_cm": v["closest_cm"], "solution": str(v["solution"]) if v.get("solution") else None}
    RV.post("simulate", steps=v["steps"], verdict=v["verdict"], ok=v["ok"])
    RV.wait_played(timeout=v["duration_s"] / play_speed + 10.0)
    return [] if v["ok"] else [("simulation", v["reason"] or v["verdict"])]


def seen_q(model, poses, enc):
    """Joint angles as the camera sees them (hidden middle links from their encoders);
    the encoders' if the last link's marker is hidden too."""
    qm = enc_guess(model, enc)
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
    just now (Chain.motor_targets). Better than the way the motor last turned: a short move
    back leaves the link part way across (sim: LAST_DIR said "pushing", the shoulder sat
    mid-band and stayed put for 5 deg while the elbow swung into the wall)."""
    dq = np.asarray(dq, float)
    if sits is not None:
        enc0 = np.zeros(model.n)
        q0 = model.q_from_enc(enc0) + np.asarray(sits, float)
        return model.motor_targets(enc0, q0, q0 + dq)
    h = model.half_slop()
    moving = np.abs(dq) > 1e-5
    dm = np.where(moving, np.sign(dq / model.slope), 0.0)       # which way each motor turns
    last = np.array([LAST_DIR.get(p, 0) for p in model.joints], float)
    extra = np.where(dm == 0, 0.0, np.where(last == dm, 0.0, np.where(last == 0, h * dm, 2 * h * dm)))
    return (dq + extra) / (model.slope * ch.DEG)


WATCH_CM = 2.5     # a step planned within this much of the margin: the camera checks it


def nearest_note(body, q, obs, carrying):
    """Which part is that near, and the pose: for run_report (Dec 17: read 0.1-0.3 cm with
    2+ cm to spare, and the log could not say which part it meant)."""
    part, _ = body.nearest(q, obs, carrying)
    return " ({}; joints {} deg)".format(part, ", ".join("{:.0f}".format(np.degrees(v)) for v in q))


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
    q_leg, w = np.asarray(q_leg, float), np.asarray(w, float)
    enc_leg = np.asarray(encoders(brick, model.joints), float)
    # how far off the plan the slop alone can put the arm: a link shoved round inside its
    # band by the next joint turning (sim, Dec 10-like arm: 15 cm planned, the elbow's sweep
    # walked the shoulder through its 18 deg band and the arm into the wall -- never looked
    # at, as the PLAN never came within the watch distance)
    drift = float((2 * np.abs(model.half_slop()) * collide.reach_per_joint(body, q_leg)).sum())
    unknown = []
    n = max(2, int(np.ceil(np.abs(w - q_leg).max() / ch.DEG)) + 1)
    path = q_leg + np.linspace(0, 1, n)[:, None] * (w - q_leg)
    if float(body.clearance(path, obs, carrying).min()) < margin + WATCH_CM + drift:
        # near it: where each link sits in its band must be SEEN, not guessed (a hidden
        # marker's link taken from its encoder, the take-up was up to a band out)
        for _ in range(3):
            poses = cam.look_poses(n=4, heights=heights)
            if all(m in poses for m in model.markers):
                break
        enc_leg = np.asarray(encoders(brick, model.joints), float)
        if model.markers[-1] in poses:
            q_leg = seen_q(model, poses, enc_leg)
        unknown = [k for k, m in enumerate(model.markers) if m not in poses]
        if model.markers[-1] not in poses:
            unknown = list(range(model.n))
    take_up = model.motor_targets(enc_leg, q_leg, w, unknown=unknown) - (enc_leg + (w - q_leg) / (model.slope * ch.DEG))
    floor = min(keep, float(body.clearance(q_leg[None], obs, carrying)[0]) - 0.3)
    if unknown != list(range(model.n)) and np.abs(take_up).max() > 1.0 and \
            float(body.clearance(path, obs, carrying).min()) < margin + WATCH_CM + drift:
        # near it: take the slop up ON ITS OWN first, and look. Taken up with the first
        # step, a few degrees wrong in where a link sat in its band -- or the elbow's motor
        # turning through its band shoving the shoulder round -- moved the arm a cm before
        # anyone looked (rehearsal, Dec 11-like arm: 0.8 cm clear to touching the box)
        try:
            move_replan(brick, model, enc_leg + take_up, dps)
        except rt.Stop:
            brick.stop()
        poses = cam.look_poses(n=2, heights=heights)
        enc_leg = np.asarray(encoders(brick, model.joints), float)
        if model.markers[-1] in poses:
            q_leg = seen_q(model, poses, enc_leg)
            c = float(body.clearance(q_leg[None], obs, carrying)[0])
            if c < floor:
                return "the camera sees it {:.1f} cm from the obstacle, closer than planned{}".format(
                    c, nearest_note(body, q_leg, obs, carrying))
            if not body.segment_clear(q_leg, w, obs, min(keep, c) - 1e-6, carrying):
                return "taking up the slop moved it off the plan"
            unknown = [k for k, m in enumerate(model.markers) if m not in poses]
            take_up = (model.motor_targets(enc_leg, q_leg, w, unknown=unknown)
                       - (enc_leg + (w - q_leg) / (model.slope * ch.DEG)))
        else:
            take_up = np.zeros(model.n)     # taken up already, as far as anyone can tell
        floor = min(keep, float(body.clearance(q_leg[None], obs, carrying)[0]) - 0.3)
    for sq in collide.steps(body, obs, q_leg, w, carrying):
        tgt = enc_leg + (sq - q_leg) / (model.slope * ch.DEG) + take_up
        use = [min(max(v, lo), hi) for v, (lo, hi) in zip(tgt, model.drive_ranges())]
        # past its end only by the slop take-up: the joint goes to its end, the link a few
        # degrees short at most (the camera checks). (Dec 17: the destination pose had the
        # elbow 7 deg from its end, its take-up 6.6: "would run out of range" six times
        # over, crawling, then gave up a few cm from the destination.)
        # (and a few degrees more: under load a link trails its motor further than the
        # learned band -- Dec 17, 13-16 deg on the shoulder -- so a waypoint near a range
        # end wants its motor a little past that end: "would run out of range", six times)
        over = [abs(t - u) - abs(tu) for t, u, tu in zip(tgt, use, take_up)]
        if max(over) > OVER_RANGE_DEG:
            # the PLAN itself past the end: that joint would stop at its end and the others
            # go on without it (sim: the shoulder held at its end, the rest into the wall)
            return "a joint would run out of range"
        before = encoders(brick, model.joints)
        try:
            move_replan(brick, model, tgt, dps)     # a stuck joint: blocked there, stops
        except rt.Stop:
            brick.stop()
        got = encoders(brick, model.joints)
        if any(abs(u - g) > 2 * PROGRESS_DEG and not at_range_end(model, k, b, u, g)
               for k, (u, g, b) in enumerate(zip(use, got, before))):
            return "a joint did not get there"
        planned = float(body.clearance(sq[None], obs, carrying)[0])
        if planned < margin + WATCH_CM + drift:
            # close: is the arm where the plan says? (a joint kicked round by the next one
            # turning -- Dec 10's shoulder -- or anything else the model does not know)
            seen = seen_q(model, cam.look_poses(n=2, heights=heights), got)
            c = float(body.clearance(seen[None], obs, carrying)[0])
            # (stopped, travel() backs it away before planning on: planning on from where it
            # stopped, kick-back took each new plan a little further in)
            if c < min(floor, planned - 0.3):      # (a goal right by the box is planned close)
                return "the camera sees it {:.1f} cm from the obstacle, closer than planned{}".format(
                    c, nearest_note(body, seen, obs, carrying))
    return ""


# back_away(): each step this much further away, each joint at most this far. (0.6 cm, 3 deg:
# smaller than what the play does -- turning a joint round, the take-up alone is 9-15 motor
# deg, the elbow's shoves the shoulder link round, and the camera reads a link to ~1.5 deg --
# so each step landed +-1 cm at random and the arm jittered against the box: rehearsal, Dec 17
# arm, 129 moves up to 1.1 cm into it, "stuck, cannot get away". At 1.5 cm it got clear.)
BACK_STEP_CM, BACK_STEP_DEG = 1.5, 6.0


def back_away(brick, cam, model, dps, label, carrying, heights, tries=12):
    """Stopped closer to the obstacle than planned: straight away from it, in small watched
    steps (each the joint move that the clearance grows fastest along), until the margin is
    kept again -- before planning on. (Planning straight on from there, each new plan's
    first leg started where the last stopped, and the kick-back took the next one a little
    further in: sim, 1.3 cm -> 0.8 -> -0.2 -> -0.7 -> -1.5.) Raises rt.Stop if it gets no
    further from it."""
    body, obs, margin = AVOID["body"], AVOID["obstacles"], AVOID["margin"]
    lo, hi = model.q_bounds()
    clear = lambda q: float(body.clearance(np.asarray(q)[None], obs, carrying)[0])  # noqa: E731
    start = best = None
    for attempt in range(tries):
        enc = encoders(brick, model.joints)
        q = seen_q(model, cam.look_poses(n=4, heights=heights), enc)
        c = clear(q)
        if start is None:
            start = c
        # back out to the whole margin before planning on (Dec 17: backed out only 0.5 cm,
        # to ~1 cm, re-planned from right by the box, and the next leg hit it)
        if c >= margin:
            return
        best = c if best is None else max(best, c)
        if attempt == tries - 1 and best >= start + 1.0:
            return          # not all the way, but well clear of where it stopped
        if attempt >= 5 and best < start + 0.1:
            raise rt.Stop("{}: stuck {:.1f} cm from the obstacle, cannot get away from it".format(label, c))
        e = 0.5 * ch.DEG
        grad = np.array([(clear(np.clip(q + e * np.eye(model.n)[k], lo, hi)) -
                          clear(np.clip(q - e * np.eye(model.n)[k], lo, hi))) / (2 * e) for k in range(model.n)])
        if not np.any(grad):
            raise rt.Stop("{}: stuck by the obstacle".format(label))
        dq = BACK_STEP_CM * grad / float(grad @ grad)    # about BACK_STEP_CM further away
        dq *= min(1.0, BACK_STEP_DEG * ch.DEG / float(np.abs(dq).max()))
        w = np.clip(q + dq, lo, hi)
        print("   {}: {:.1f} cm from the obstacle: backing away from it first".format(label, c))
        follow(brick, cam, model, q, w, dps, carrying, heights, c - 0.3)     # no closer than now


def travel(brick, cam, model, target, dps, label, carrying, heights, goal_q=None):
    """Grab point to (near) target without any part of the arm getting within the margin
    of an obstacle: plan in joint space from where the camera SEES the arm, go waypoint by
    waypoint, look at each, and plan again from where it really got to if the rest of the
    way is no longer clear (slop, a stuck joint)."""
    body, obs, margin = AVOID["body"], AVOID["obstacles"], AVOID["margin"]
    best, stale = np.inf, 0
    for attempt in range(REPLANS_MAX):
        poses = cam.look_poses(heights=heights)
        enc = encoders(brick, model.joints)
        q = seen_q(model, poses, enc)
        # give up only when the plans stop getting it anywhere, not after a fixed number
        # (Dec 17: each of six plans got nearer the destination, then it gave up)
        d = float(np.hypot(*(model.grab(q) - np.asarray(target, float))))
        if d < best - PROGRESS_CM:
            best, stale = d, 0
        else:
            stale += 1
            if stale >= REPLANS_AROUND:
                break
        path, why = collide.plan(body, obs, q, target, margin, carrying, goal_q=goal_q)
        if path is None:
            raise rt.Stop("{}: {}".format(label, why))
        RV.post("plan", legs=[[q.tolist() for q in path]], label=label,
                text="{}: {} waypoint(s){}".format(label, len(path) - 2, ", carrying" if carrying else ""))
        if len(path) > 2:
            print("   {}: going round the obstacle ({} waypoints)".format(label, len(path) - 2))
        cam.show(extra=[("via", body.points(w)[0, model.n], 0, (0, 255, 255)) for w in path[1:-1]] +
                 [(label, target, 0, (0, 0, 255))], text="{}: planned round the obstacle".format(label),
                 path=[body.points(w)[0, model.n] for w in path])
        replan = False
        # Planned with the whole margin; on the way, anything down to STOP_CM will do (each
        # leg ends a little off its waypoint -- slop, stick -- and the legs the shortcutting
        # leaves run right along the margin: held to all of it, every plan failed its own
        # check; held to half of it, Dec 17's runs stopped and replanned until they gave up).
        keep = min(STOP_CM, margin)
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
                        AVOID.setdefault("notes", []).append("{}: not where planned at waypoint {}".format(label, i))
                        replan = True
                        break
            why = follow(brick, cam, model, q, w, dps, carrying, heights, keep)
            if why:
                print("   {}: on the way to waypoint {}: {}: planning again from here".format(label, i, why))
                AVOID.setdefault("notes", []).append("{}: waypoint {}: {}".format(label, i, why))
                replan = True
                if why.startswith("the camera sees it"):
                    back_away(brick, cam, model, dps, label, carrying, heights)
            if replan:
                break
            q = w
        if not replan:
            return
    raise rt.Stop("{}: could not get round the obstacle ({} plans, {}; {:.1f} cm to go)".format(
        label, attempt + 1, "the last {} no nearer".format(stale) if stale else "the limit", d))


def go_home(brick, cam, model, dps, heights, carrying=False):
    """Back to the home pose (every motor count 0) -- round the obstacle if there is one
    (it used to go straight there, through whatever was in the way). If no clear way home
    is found it stays where it is and says so."""
    if AVOID["obstacles"]:
        q_home = model.q_from_enc(np.zeros(model.n))
        try:
            travel(brick, cam, model, model.grab(q_home), dps, "home", carrying, heights, goal_q=q_home)
        except rt.Stop as e:
            print("   ({} -- staying here: move the box or the arm by hand if it is in the way)".format(e))
            return False
    move_replan(brick, model, [0.0] * model.n, dps)     # a stall: pushed again; at a range end: fine
    return True


# The object may be set down this far from the destination marker if no nearer is in reach.
# (Dec 17's destination is 0.3 cm inside the shoulder's reach; the grab point refined in a
# grab, or the bottle sitting a little off in the jaws, put it 1.8 cm outside: refused,
# rehearsal. Set down 2 cm short beats not at all.)
DEST_TOL_CM = 3.0
PLACED_OK_CM = 3.5   # set down nearer the marker than this: DONE (else: PLACED, BUT)


def dest_aim(model, dest, enc, say=False):
    """Where to set the object down: on the destination marker, or -- if that is just past
    the arm's reach -- as near it as the arm gets, within DEST_TOL_CM. (Dec 17: a
    destination 0.3 cm past the reach was refused, and the whole map went amber with
    "cannot carry it there"; setting it down 0.3 cm short is fine.)"""
    dest = np.asarray(dest, float)
    q, why = model.solve(dest, model.q_from_enc(enc), best_effort=True)
    if not why:
        return dest
    near = model.grab(q)
    off = float(np.hypot(*(near - dest)))
    if off > DEST_TOL_CM:
        return dest
    # a hair inside the reach, so that solving for it again finds it
    base = model.pivots_world(q)[0]
    aim = near + 0.1 * (base - near) / max(np.hypot(*(base - near)), 1e-9)
    if say:
        print("   (the destination is {:.1f} cm past my reach: setting the object down as near it as I can)".format(off))
    return aim


def behind(model, brick, target, dist=APPROACH_CM):
    """A point dist back from target along the line last joint -> grab point."""
    tgt, _ = model.reach(target, encoders(brick, model.joints))
    if tgt is None:
        return None
    q = model.q_from_enc(tgt)
    d = np.asarray(target, float) - model.pivots_world(q)[-1]
    return np.asarray(target, float) - dist * d / max(np.hypot(*d), 1e-9)


def can_go(model, brick, p, carrying):
    """p in reach, and (with an obstacle) the arm there clear of it by the margin."""
    tgt, _ = model.reach(p, encoders(brick, model.joints))
    if tgt is None:
        return False
    if AVOID["obstacles"]:
        c = AVOID["body"].clearance(model.q_from_enc(tgt)[None], AVOID["obstacles"], carrying)[0]
        return c >= AVOID["margin"]
    return True


def approach_point(model, brick, obj):
    """Where the jaws come in from: behind the object along the last link, as far back as
    can be reached (6 cm, else 4.5, else 3), or None."""
    for d in (APPROACH_CM, 4.5, 3.0):
        p = behind(model, brick, obj, d)
        if p is not None and can_go(model, brick, p, False):
            return p
    return None


def pull_point(model, brick, obj, pre):
    """Where to pull the closed jaws to, to see whether the object comes along: back to
    the approach point, or 5 cm any way the arm can go holding it -- with a box near, the
    one that keeps the arm (and the object) furthest from it. (Dec 11 rehearsal: an object
    by the arm's base had no approach point, the pull was skipped, "carrying on" -- the jaws
    had missed, and it "delivered" nothing 17 cm from the destination. Dec 17 sim: by the
    box, the pull back to the approach point -- clear of it without the object -- had to
    wind past the box with it, and grazed it.)"""
    obj = np.asarray(obj, float)
    base = model.pivots_world(model.q_from_enc(encoders(brick, model.joints)))[0]
    out = obj - base
    h0 = math.atan2(out[1], out[0])
    cands = [] if pre is None else [np.asarray(pre, float)]
    for dh in (0, 180, 90, -90, 45, -45, 135, -135):      # straight out first, then back in
        h = h0 + math.radians(dh)
        cands.append(obj + 5.0 * np.array([math.cos(h), math.sin(h)]))
    if not AVOID["obstacles"]:
        return next((p for p in cands if can_go(model, brick, p, True)), None)
    best, best_c = None, -np.inf
    for p in cands:
        tgt, _ = model.reach(p, encoders(brick, model.joints))
        if tgt is None:
            continue
        c = float(AVOID["body"].clearance(model.q_from_enc(tgt)[None], AVOID["obstacles"], True)[0])
        if c >= AVOID["margin"] and c > best_c + 0.5:      # (the earlier one, unless clearly roomier)
            best, best_c = p, c
    return best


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
    pull = pull_point(model, brick, obj, pre)
    if pull is None or g0 is None or o0 is None:
        print("   gripper: {} (cannot check with the camera here{}: carrying on)".format(
            reading, ": nowhere to pull it to" if pull is None else ""))
        run["steps"].append(["grip", reading + ", not checked"])
        return True
    # corrected by the camera: one plain move back is mostly eaten by the slop when the
    # arm turns round (Dec 11 16:06: a 5.7 cm pull moved 1.5 cm, and "barely moved" was
    # taken as held -- nothing was)
    go(brick, cam, model, pull, args.dps, "pull", correct=True, carrying=args.object, heights=heights,
       log=run["checks"])
    after = cam.look_poses(heights=heights)
    g1, o1 = model.grab_seen(after), after.get(args.object)
    if g1 is None or o1 is None:
        print("   gripper: {} (object or jaws hidden after the pull: carrying on)".format(reading))
        run["steps"].append(["grip", reading + ", hidden after pull"])
        return True
    move = g1 - g0
    pulled = float(np.hypot(*move))
    # held = the object went WITH the jaws: along the pull, and is still at them. (Just
    # "moved": Dec 11 16:06 the closing jaws knocked it 3 cm the other way, that was
    # taken as held, and the grab point was "refined" onto where it fell.)
    along = float(np.dot(o1[:2] - o0[:2], move) / max(pulled, 1e-9))
    gap = float(np.hypot(*(o1[:2] - g1)))
    if pulled < 2.0:
        held = False
        verdict = "the pull barely moved ({:.1f} cm): cannot tell, trying again".format(pulled)
    else:
        held = along >= CAME_ALONG * pulled and gap < HELD_CM
        verdict = "object came {:.1f} cm along my {:.1f} cm pull and is {:.1f} cm from the jaws: {}".format(
            along, pulled, gap, "HOLDING it" if held else "NOT holding it")
    print("   gripper: {}; {}".format(reading, verdict))
    run["steps"].append(["grip", "{}; {}".format(reading, verdict)])
    if held and AVOID["body"] is not None:
        # held off-centre: the object reaches that much further than the planner's circle
        # at the grab point (Dec 17: held 3.5 cm from the jaws' centre, carried into the box)
        # (not by the camera's own ~1 cm: Dec 17, "1.2 cm from the jaws" made the bottle
        # 1.2 cm fatter, and the stop read -0.1 cm with the bottle 1.1 cm clear and more)
        AVOID["body"].object_r = args.object_radius + max(0.0, min(gap, HELD_CM) - HOLD_NOISE_CM)
        if gap > HOLD_NOISE_CM:
            print("   (holding it {:.1f} cm off the jaws' centre: planning with it reaching {:.1f} cm round the grab point)".format(
                gap, AVOID["body"].hand_r(True)))
    # refine the grab point only on a clear hold: it is saved, and a wrong one misses every time
    if held and along >= 0.8 * pulled and gap < HELD_CM / 2 and after.get(model.markers[-1]) is not None:
        uv = ch.to_local(after[model.markers[-1]], o1[:2])
        if np.hypot(*(uv - model.tool)) < HELD_CM:
            old = model.tool.copy()
            # ACROSS the jaws only: closing them centres the object across, so where it ends
            # up there is where the jaws' middle is; along them it stays wherever it was, so
            # where it ends up along says only how far off the last grab landed -- refined on
            # that too, the grab point wandered with every grab's error, and once it was 2 cm
            # off along the jaws they closed past the bottle (rehearsal, Dec 17 arm: -0.1 ->
            # -2.1 cm along over 9 grabs, then "could not get hold of the object")
            axis = model.tool - model.centres[-1]          # last joint -> grab point, marker frame
            d = uv - model.tool
            if np.hypot(*axis) > 1e-6:
                axis = axis / np.hypot(*axis)
                d = d - float(d @ axis) * axis
            model.tool = model.tool + 0.5 * d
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
    ap.add_argument("--grip-duty", type=int, default=70,
                    help="%% power for the gripper: its speed, and how hard it squeezes (was 50: slow)")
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
    ap.add_argument("--link-radius", type=float, default=collide.LINK_R, help="cm, half a link's widest part (Dec 18 touch check: 4.3)")
    ap.add_argument("--jaw-cm", type=float, default=3.0, help="cm from the middle of the held object to the furthest point of the jaw tips")
    ap.add_argument("--object-radius", type=float, default=2.75, help="cm, the carried object's radius (Dec 17: 5.5 cm across)")
    ap.add_argument("--gripper-width", type=float, default=8.3, help="cm across the gripper's jaws holding the object")
    ap.add_argument("--margin", type=float, default=2.0,
                    help="cm the plan keeps from obstacles; on the way it may drift to STOP_CM (0.5)")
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
    ap.add_argument("--rviz", action="store_true",
                    help="RViz follows the run (simulator/rviz_mirror.py: calibration, plan, motion); watch only, "
                         "never touches the arm. Off by default; EV3_RVIZ=1 in the environment turns it on for "
                         "every run")
    ap.add_argument("--rviz-start", action="store_true", help="--rviz, and (re)start RViz in the container first")
    ap.add_argument("--no-rviz", action="store_true", help="RViz off even if EV3_RVIZ=1")
    ap.add_argument("--simulate", action="store_true",
                    help="simulate each fetch first (simulator/sim_gate.py; played in RViz with --rviz): the real "
                         "arm moves only if the simulation finishes without a collision. Off by default; "
                         "EV3_SIMULATE=1 in the environment turns it on for every run")
    ap.add_argument("--no-simulate", action="store_true", help="no simulation first, even if EV3_SIMULATE=1")
    args = ap.parse_args()
    simulate = (args.simulate or os.environ.get("EV3_SIMULATE", "0").strip().lower() in ("1", "yes", "on", "true")) \
        and not args.no_simulate
    if simulate:
        print("Each fetch is simulated first: the arm moves only if the simulation finds no collision")
    global RV
    rviz_on = (args.rviz or args.rviz_start or os.environ.get("EV3_RVIZ", "0").strip().lower() in ("1", "yes", "on", "true"))
    if rviz_on and not args.no_rviz:
        try:
            if str(SIMULATOR) not in sys.path:
                sys.path.append(str(SIMULATOR))
            import rviz_mirror
            RV = rviz_mirror.make(True, args.rviz_start)
            print("RViz follows this run: http://localhost:6080")
        except Exception as e:      # no RViz is no reason not to run
            print("(--rviz not available: {}; going on without it)".format(e))
    rt.STALL_S = 1.0
    rt.RANGE_MAX = args.sweep_max
    given = {p.upper(): (float(lo), float(hi)) for p, lo, hi in args.range}
    heights = {args.object: args.object_height, args.dest: 0.0}
    ws = vision.load_workspace()
    corner_ids = [int(k) for k in ws["corners_cm"]]
    skip_ids = set(corner_ids) | {args.object, args.dest}
    # obstacle markers are never on the arm (Dec 17 18:36: the box on the table while the
    # arm found its joints, box marker 20 taken for a link's, learning failed)
    skip_ids |= set(range(int(ws.get("obstacle_ids_from", 20)), int(ws.get("target_ids_from", 30))))
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "runs": []}
    out = ROOT / "data" / "chain_pick_place_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))

    table = np.array([ws["corners_cm"][k] for k in ws["corners_cm"]], float)
    cam = PoseCamera(args.camera, am.Planes(ws), corner_ids, table_cm=(table.min(0), table.max(0)))
    cam.ignore |= skip_ids
    cam.find_covered = args.find_covered
    cam.reach_h = 0.0       # the green map on the table, where the object's BASE stands (drawn at
                            # its top marker's height it looked ~8 cm off the table: Dec 17)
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
                    # the saved arm whose markers are all in view (not: exactly the markers in
                    # view -- the box's 20 and 23 on the table, and --reuse never matched: Dec 17)
                    here = sorted(set(cam.look_poses()) - skip_ids)
                    fits = [m for m in ch.saved_arms()
                            if set(m.markers) <= set(here) and set(m.joints) <= set(ports)]
                    model = max(fits, key=lambda m: len(m.markers), default=None)
                    if model is None:
                        print("--reuse: no saved arm with markers {}: learning it".format(here))
                    else:
                        print("--reuse: saved arm ({}):\n{}".format(model.info.get("saved"), model.describe()))
                        brick.coast()
                        input("\n1) Put the arm in its HOME pose, clear the table around it, then Enter ")
                        brick.reset(ports)
                        cam.expect |= set(model.markers)
                        RV.post("home", ports=ports, gripper=grip.port, markers=sorted(model.markers),
                                reuse=rviz_snapshot(model))
                        shift = rezero_arm(brick, cam, model, args.dps)
                        err = None if shift is None else model.body_error(look_all(cam, model.markers))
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
                            RV.post("learned", model=rviz_snapshot(model), reused=True)
                if model is None:
                    brick.coast()
                    input("\n1) Put the arm in its HOME pose, clear the table around it, then Enter ")
                    brick.reset(ports)
                    home_poses = cam.look_poses()
                    print("   arm markers in view: {}".format(sorted(cam.expect)))
                    RV.post("home", ports=ports, gripper=grip.port, markers=sorted(cam.expect),
                            poses={int(i): list(v) for i, v in home_poses.items() if i in cam.expect})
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
                    RV.post("discovered", joints=list(joints), markers=list(markers), still=list(still), note=note)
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
                                       "info": model.info, "slope": [float(v) for v in model.slope],
                                       "ranges": [list(map(float, r)) for r in model.ranges]}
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
                    RV.post("learned", model=rviz_snapshot(model))

                # which way each motor last turned: where the camera sees the links after each
                # way is how motor_targets() learns the play this run
                model.last_dir = LAST_DIR
                model.play_seen = [[] for _ in model.joints]
                model.play_h, model.zero_moved = None, np.zeros(model.n)

                # Obstacles: any other marker on the table ---------------------------------------
                obstacle_poses = {}
                not_obstacles = set(corner_ids) | {args.object, args.dest} | set(model.markers)
                AVOID["body"] = collide.Body(model, args.link_radius, args.jaw_cm, args.object_radius,
                                              args.gripper_width / 2)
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
                    RV.post("taught", model=rviz_snapshot(model))
                    move_enc(brick, model.joints, [0.0] * model.n, args.dps)

                # 6. Fetch -----------------------------------------------------------------------
                reach = ReachView(cam, (table.min(0), table.max(0)))
                while True:
                    poses = cam.look_poses(heights=heights)
                    if not args.no_avoid:
                        update_obstacles(cam, heights, not_obstacles, obstacle_poses, args)
                    reach.update(model, AVOID["obstacles"], seen_q(model, poses, encoders(brick, model.joints)),
                                 AVOID["body"], AVOID["margin"],
                                 dest=dest_aim(model, poses[args.dest][:2], encoders(brick, model.joints))
                                 if args.dest in poses else None)
                    cam.show(text="ready: stand the object's BASE in the green (s in this window: save a picture)")
                    RV.post("ready")
                    cmd = input("\n6) Put the object (marker {}) and the destination marker ({}) down, then Enter "
                                "(m = look again and redraw the green area first; q = quit) ".format(
                                    args.object, args.dest)).strip().lower()
                    if cmd == "q":
                        break
                    if cmd == "m":
                        continue
                    poses = cam.look_poses(heights=heights)
                    missing = [str(m) for m in (args.object, args.dest) if m not in poses]
                    if missing:
                        print("   not seen: marker " + ", ".join(missing))
                        continue
                    obj, dest = poses[args.object][:2], poses[args.dest][:2]
                    dest_marker = dest
                    dest = dest_aim(model, dest, encoders(brick, model.joints), say=True)
                    RV.post("targets", obj=obj.tolist(), dest=dest_marker.tolist())
                    run = {"object_cm": obj.tolist(), "dest_cm": dest.tolist(), "steps": [], "checks": []}
                    # a joint stuck during the last fetch (the object dragging, a cable) is not
                    # stuck for this one: every fetch starts with the full ranges
                    model.stops = [[None, None] for _ in model.joints]
                    AVOID["notes"] = run["travel"] = []      # why it planned again, for run_report
                    if AVOID["body"] is not None:
                        AVOID["body"].object_r = args.object_radius
                    record["runs"].append(run)
                    enc0 = encoders(brick, model.joints)
                    refused = [(name, model.reach(p, enc0)[1]) for name, p in (("object", obj), ("destination", dest))
                               if model.reach(p, enc0)[0] is None]
                    if not refused and not args.no_avoid:
                        update_obstacles(cam, heights, not_obstacles, obstacle_poses, args)
                        run["obstacles"] = [{"ids": list(o.ids), "a": o.a.round(2).tolist(), "b": o.b.round(2).tolist(),
                                             "r": float(o.r)} for o in AVOID["obstacles"]]
                        if AVOID["obstacles"]:
                            refused = clear_way(cam, brick, model, obj, dest, heights)
                    if not refused and simulate:
                        refused = simulate_first(brick, model, obj, dest, args, run)
                    if refused:
                        run["refused"] = "; ".join("{}: {}".format(*r) for r in refused)
                        print("   REFUSED: " + run["refused"])
                        RV.post("refused", why=run["refused"])
                        continue
                    kw = dict(heights=heights, log=run["checks"])
                    held = False
                    try:
                        for attempt in range(GRAB_TRIES):
                            grip.open()
                            if attempt:
                                p0 = cam.look_poses(heights=heights)
                                if args.object not in p0:
                                    print("   object marker {} not seen any more".format(args.object))
                                    break
                                obj = p0[args.object][:2]
                                print("   try {}: object now at ({:.1f}, {:.1f})".format(attempt + 1, *obj))
                            pre = approach_point(model, brick, obj)
                            if pre is not None:
                                go(brick, cam, model, pre, args.dps, "approach", **kw)
                            err = go(brick, cam, model, obj, args.dps, "object", need_cm=GRIP_CM, **kw)
                            run["steps"].append(["at object", err])
                            held = grab_and_check(brick, cam, grip, model, args, obj, pre, heights, run)
                            if held:
                                break
                            print("   the object did not come with me: opening, trying again")
                        if not held:
                            grip.open()
                            raise rt.Stop("could not get hold of the object in {} tries".format(GRAB_TRIES))
                        # aimed again: the grab point was refined in the grab, and the play and
                        # the zero learned on the way -- an aim just inside the reach from before
                        # can be just outside it now (sim: "destination: out of reach", 0.8 cm)
                        dest = dest_aim(model, dest_marker, encoders(brick, model.joints))
                        err = go(brick, cam, model, dest, args.dps, "destination", carrying=args.object, **kw)
                        run["steps"].append(["at destination", err])
                        grip.open()
                        held = False
                        try:
                            back = behind(model, brick, dest)
                            if back is not None and can_go(model, brick, back, False):
                                go(brick, cam, model, back, args.dps, "back off", correct=False, **kw)
                            go_home(brick, cam, model, args.dps, heights)
                        except rt.Stop as e:
                            # delivered: a stall on the way home does not undo that
                            brick.stop()
                            print("   (delivered, but could not get home: {})".format(e))
                            run["home"] = str(e)
                        poses = cam.look_poses(heights=heights)
                        if args.object in poses:
                            run["placed_off_cm"] = float(np.hypot(*(poses[args.object][:2] - dest_marker)))
                            off = run["placed_off_cm"]
                            if off <= PLACED_OK_CM:
                                print("   DONE: object is {:.1f} cm from the destination marker".format(off))
                            else:
                                print("   PLACED, BUT {:.1f} cm from the destination marker".format(off))
                            RV.post("status", title="6) DONE" if off <= PLACED_OK_CM else "6) PLACED, but off",
                                    line="object {:.1f} cm from the destination".format(off))
                    except rt.Stop as e:
                        brick.stop()
                        print("   BLOCKED: {} -- going home".format(e))
                        RV.post("status", title="6) BLOCKED: going home", line=str(e))
                        run["blocked"] = str(e)
                        try:
                            go_home(brick, cam, model, args.dps, heights, carrying=held)
                        except rt.Stop as e2:
                            brick.stop()
                            print("   (could not get home: {})".format(e2))
            except rt.Stop as e:
                brick.stop()
                print("\nSTOPPED: {}".format(e))
                record["stopped"] = str(e)
            except KeyboardInterrupt:
                brick.stop()
                print("\nStopped (Ctrl-C).")
            brick.coast()
    finally:
        RV.close()
        cam.close()
        record["obstacle_log"] = OBSTACLE_LOG
        out.write_text(json.dumps(record, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print("Saved {}".format(out.relative_to(ROOT)))


if __name__ == "__main__":
    main()
