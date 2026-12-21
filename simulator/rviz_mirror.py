#!/usr/bin/env python3
"""RViz follows lab/chain_pick_place.py while it runs (--rviz): the calibration as it
happens, then the plan the arm is about to take, then the arm as it moves.

    python lab/chain_pick_place.py <brick-addr> --camera 0 --rviz          # RViz already open
    python lab/chain_pick_place.py <brick-addr> --camera 0 --rviz-start    # start it too

What RViz shows (http://localhost:6080), step by step:
  1. home       the arm markers the camera sees (no arm drawn yet)
  2. discover   each motor's wiggle: the markers it turned and how far. After each motor the
                arm is worked out again from the wiggles seen so far (the robot's own
                chain.discover + chain.learn on the camera's looks) and drawn where it
                really is: 1 link after the first joint motor, 2 after the second, ...
  3. ranges     each joint's sweep, the arm drawn up to that joint's link (joint k: links
                1..k), and the range found
  4. learn      the arm, its ranges and angles hidden while the camera checks the markers:
                only where it saw each link marker (the newest look white) -> then the
                learned arm (no range fans from here on)
  5. teach      the grab point taught
  6. fetch      the obstacles (capsules), where the object can go (green / amber: the
                robot's own reachmap.Region), the path planned (collide.plan) before the
                arm moves, then the arm following its encoders
     --simulate first the whole fetch simulated (simulator/sim_gate.py) and played here,
                faster than real time, with its verdict; the robot code waits for the
                playback (wait_played) and the real arm goes only on "Collision not detected"

It cannot touch the arm: it never talks to the brick or the camera. The robot code hands
it values it already has (encoder readings, camera poses, results) through post(), which
only drops them in a queue and never blocks or raises; a background thread draws them.
If anything goes wrong here, the mirror switches itself off and the run goes on as
without --rviz. Between encoder readings the drawn arm moves at most SHOW_DPS towards the
last reading, so it glides rather than jumps.
"""
import collections
import math
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
if str(SIM) not in sys.path:
    sys.path.append(str(SIM))

import label_layout  # noqa: E402
import live_scene as ls  # noqa: E402
import URDF_translator as ut  # noqa: E402

DEG = math.pi / 180
RATE_HZ = 10             # scene writes a second while something changes
RATE_HZ_BIG = 4          # ... with the reach map up (thousands of tiles: keep the robot's CPU free)
CATCH_UP = 1.5           # after a hold, the mirror replays this many times faster until it is back with the robot
SHOW_DPS = 90            # the drawn arm moves at most this fast between encoder readings
DISCOVER_HOLD_S = 3.5    # step 2: each motor's result stays up this long, its wiggle played on the arm found
TEACH_HOLD_S = 4.0       # step 5 stays up at least this long (the robot goes on at once; the mirror catches up)
PLAY_SPEED = 2.0         # --simulate: the simulated fetch is played this many times faster than real
REACH_CELL_CM = 1.0
# steps 1-3: RViz zooms in on what matters (the markers, the arm found so far, its cones);
# from step 4 the whole table. The view only zooms OUT while one motor / joint is shown
# (a growing cone never makes it jump in and out).
ZOOM_MAX = 2.5
FIT_W_CM, FIT_H_CM = 62.0, 44.0     # what fits on screen at zoom 1 (the title above it)
FIT_MARGIN_CM = 4.0
TITLE_ROOM_CM = 5.0                 # the content sits this much (at zoom 1) below the middle
HOME_VIEW = {"center_cm": [40.0, 28.0], "zoom": 1.0}
VIEW_EASE = 0.22                    # of the way to the new view each redraw (the labels are placed for the view shown)      # reach map tiles drawn (the robot's map is 0.5 cm: every other one)
# no arm shape known yet: only the frames the markers are drawn in (world, and the table =
# the camera frame, z down -- as URDF_translator.to_urdf makes them)
EMPTY_URDF = ('<?xml version="1.0"?>\n<robot name="ev3_arm"><link name="world"/><link name="table"/>'
              '<joint name="world_to_table" type="fixed"><parent link="world"/><child link="table"/>'
              '<origin xyz="0 0 0" rpy="{:.6f} 0 0"/></joint></robot>\n'.format(math.pi))


class _Null:
    """--rviz not given: every post() does nothing."""
    ok = False

    def post(self, kind, **data):
        pass

    def close(self):
        pass

    def wait_played(self, timeout=None):
        pass


NULL = _Null()


def snapshot(chain):
    """The fields of a knowthyself.chain.Chain the mirror needs, copied (the robot keeps
    changing its own: tool, stops)."""
    def lst(v):
        return None if v is None else [float(x) for x in np.asarray(v, float).ravel()]
    return {"joints": list(chain.joints), "markers": [int(m) for m in chain.markers],
            "base": lst(chain.base), "pivots": [None if p is None else lst(p) for p in chain.pivots],
            "centres": [lst(c) for c in chain.centres], "slope": lst(chain.slope), "offset": lst(chain.offset),
            "ranges": [[float(a), float(b)] for a, b in chain.ranges], "tool": lst(chain.tool),
            "slop_deg": list((chain.info or {}).get("slop_deg") or []) or None,
            "saved": (chain.info or {}).get("saved")}


def arm_from(snap, gripper=None, source="live"):
    """snapshot() -> URDF_translator.ChainArm."""
    tool = snap["tool"]
    if tool is None:
        try:
            tool, _ = ut._grab_point(snap["markers"], None)
        except Exception:
            tool = None
    return ut.ChainArm(joints=snap["joints"], markers=snap["markers"], base=snap["base"], pivots=snap["pivots"],
                       centres=snap["centres"], slope=snap["slope"], offset=snap["offset"], ranges=snap["ranges"],
                       tool=tool, slop_deg=snap.get("slop_deg"), gripper=gripper, source=source,
                       saved=snap.get("saved"))


def preview_arm(markers, gripper=None):
    """The arm learned before with these markers (config/chain_model_<ids>.json), or None."""
    try:
        key = "-".join(str(m) for m in sorted(markers))
        path = ut.CONFIG / "chain_model_{}.json".format(key)
        return ut.load_arm(str(path)) if path.exists() else None
    except Exception:
        return None


class Mirror:
    def __init__(self, start_viewer=False):
        self.ok = True
        self.q = queue.Queue(maxsize=2000)
        self.view = ls.Scene(EMPTY_URDF)
        self.start_viewer = start_viewer
        self.played = threading.Event()
        self.played.set()
        self.reset_state()
        self.thread = threading.Thread(target=self._run, name="rviz-mirror", daemon=True)
        self.thread.start()

    # -- the robot's side: never blocks, never raises ---------------------------------------
    def post(self, kind, **data):
        if not self.ok:
            return
        if kind == "simulate":
            self.played.clear()
        try:
            self.q.put_nowait((kind, data, time.time()))
        except Exception:
            pass                       # full: a dropped encoder reading is no loss

    def wait_played(self, timeout=None):
        """Until the simulated fetch posted last has been played (at most timeout s)."""
        if self.ok:
            self.played.wait(timeout)

    def close(self):
        self.post("end")
        try:
            self.thread.join(timeout=2.0)
        except Exception:
            pass

    # -- state -------------------------------------------------------------------------------
    def reset_state(self):
        self.gripper = None
        self.arm, self.arm_kind = None, ""      # "preview" (learned before) or "learned"
        self.shown = None                       # links drawn (None: all)
        self.enc = {}                           # last encoder reading per port
        self.enc_shown = {}                     # what is drawn (glides towards enc)
        self.home_poses = {}                    # marker id -> (x, y, heading) at home
        self.joints, self.markers = [], []
        self.tested, self.turned = [], {}       # discovery: motors done, port -> {marker: deg}
        self.current = None                     # the motor / joint being worked on
        self.discovering = False
        self.looks = []                         # discovery: (port, encoder, {marker: pose}) per look
        self.wiggle = 35.0
        self.hidden = False                     # learning: arm not drawn, only the markers seen
        self.phase = ""                         # rezero (--reuse) / discover / ranges / learn / done / teach / fetch
        self.swept = {}
        self.hold = 0.0                         # s to keep the scene before the next event (steps 2, 5)
        self.wiggle_play = None                 # step 2: (port, start) of the wiggle being shown
        self.wiggle_swept = (0.0, 0.0)          # ... how far it has swung each way so far                         # ranges: port -> (lowest, highest) reached so far
        self.ranges = {}                        # port -> (lo, hi) used
        self.seen = []
        self.seen_last = []                     # learning: the markers seen in the newest pose                          # learning: (xy) where the camera saw link markers
        self.obstacles, self.reach, self.reach_area = [], None, None
        self.targets, self.paths = {}, []
        self.title, self.line = "Waiting for the robot", ""
        self.big = False
        self.focus_key, self.focus_box = None, None     # steps 1-3: what the view is fitted to
        self.view_now = dict(HOME_VIEW)                  # the view shown (eased towards _view's)
        self.view_busy = False
        self.label_memory = {}                           # label_layout: where each label is, its jumps
        self.play = None                        # --simulate: the fetch being played
        self.sim_paths, self.sim_carry, self.sim_ok = [], None, None
        self.verdict = ("", False)

    def _q_to_enc(self, q):
        a = self.arm
        return (np.asarray(q, float) - np.asarray(a.offset)) / (np.asarray(a.slope) * DEG)

    # -- events ------------------------------------------------------------------------------
    def handle(self, kind, d):
        if kind == "enc":
            self.enc.update({p: float(v) for p, v in d["enc"].items()})
            for p, v in d["enc"].items():
                self.enc_shown.setdefault(p, float(v))
            return
        if kind == "home":
            # a new start (also --reuse finding the body changed, learning it instead): nothing
            # from before is kept but where the view is
            view_now = self.view_now
            self.reset_state()
            self.view_now = view_now
            self.gripper = d.get("gripper")
            self.home_poses = {int(k): v for k, v in (d.get("poses") or {}).items()}
            self.markers = sorted(int(m) for m in d.get("markers") or [])
            self.enc = {p: 0.0 for p in d.get("ports") or []}
            self.enc_shown = dict(self.enc)
            before = preview_arm(self.markers, self.gripper) if self.markers else None
            self.arm, self.arm_kind, self.shown = None, "", None
            self.title = "1) Home: arm markers in view {}".format(self.markers or "none")
            self.line = ("this arm was learned before ({}); it is found again link by link".format(before.saved)
                         if before else "a new arm: it is found link by link")
            if d.get("reuse"):           # --reuse: the arm learned before, re-zeroed, then checked
                self.arm, self.arm_kind = arm_from(d["reuse"], self.gripper), "learned"
                self.joints, self.markers = list(self.arm.joints), list(self.arm.markers)
                self.phase = "rezero"
                self.title = "1) Home: re-using the arm learned before{}".format(
                    " ({})".format(self.arm.saved) if self.arm.saved else "")
                self.line = "re-zeroing: each joint out past its play and back, then one look checks the body"
        elif kind == "discover_start":
            self.current = d["port"]
            self.discovering, self.phase = True, "discover"
            self.title = "2) Finding my joints: motor {} turns {:.0f} deg each way and back".format(
                d["port"], d.get("wiggle", 0))
            self.line = ""
        elif kind == "discover_looks":
            self.wiggle = float(d.get("wiggle", self.wiggle))
            for e, lk in zip(d["enc"], d["looks"]):
                self.looks.append((d["port"], float(e), {int(i): v for i, v in lk.items()}))
            if d["enc"]:          # sent back to where it started (the robot does not read it again)
                self.enc[d["port"]] = float(d["enc"][0])
        elif kind == "discover_motor":
            p = d["port"]
            self.turned[p] = {int(k): v for k, v in (d.get("turned") or {}).items() if v is not None}
            self.tested.append(p)
            moved = ", ".join("{} by {:.0f}".format(m, v) for m, v in sorted(self.turned[p].items(), key=lambda x: -x[1]))
            found = self._found()
            if found is not None:
                self.arm, self.arm_kind, self.shown = found, "found", None
            self.hold = DISCOVER_HOLD_S
            if found is not None and p in found.joints:
                self.wiggle_play = [p, self.enc.get(p, 0.0), None]
                self.wiggle_swept = (0.0, 0.0)
            self.title = "2) Finding my joints: motor {}".format(p)
            self.line = "markers turned: {}".format(moved or "none (not a joint)")
            if self.arm is not None:
                self.line += "\n{} link{} found: {}".format(
                    self.arm.n, "" if self.arm.n == 1 else "s",
                    ", ".join("motor {} (marker {})".format(j, m) for j, m in zip(self.arm.joints, self.arm.markers)))
        elif kind == "discovered":
            self.discovering = False
            self.joints, self.markers = list(d["joints"]), [int(m) for m in d["markers"]]
            found = self._found(self.joints, self.markers)
            if found is not None:
                self.arm, self.arm_kind = found, "found"
            elif self.arm is not None and (self.arm.joints != self.joints or self.arm.markers != self.markers):
                self.arm, self.arm_kind = None, ""
            self.current = None
            self.shown = None
            self.title = "2) {} joint(s), shoulder first: {}".format(
                len(self.joints), ", ".join("joint {} = motor {} (marker {})".format(k + 1, p, m)
                                            for k, (p, m) in enumerate(zip(self.joints, self.markers))))
            self.line = ("motors {} moved nothing: not joints".format(d["still"]) if d.get("still") else "") + \
                (" " + d["note"] if d.get("note") else "")
        elif kind == "range_start":
            p = d["port"]
            self.current, self.discovering, self.phase = p, False, "ranges"
            if p in self.joints:
                self.shown = self.joints.index(p) + 1
            self.title = "3) Joint ranges: motor {} = joint {}, slowly each way until it stops".format(
                p, self.joints.index(p) + 1 if p in self.joints else "?")
            self.line = ("showing link{} 1{}".format("s" if (self.shown or 0) > 1 else "",
                                                     " .. {}".format(self.shown) if (self.shown or 0) > 1 else "")
                         if self.arm is not None else "(shape not learned yet: the markers as the camera sees them)")
        elif kind == "range":
            p = d["port"]
            self.ranges[p] = tuple(d["used"])
            self.line = "motor {}: {} -> uses {:+.0f} .. {:+.0f}".format(
                p, "given" if d.get("given") else "stopped at {:+.0f}{} / {:+.0f}{}".format(
                    d["lo"], " (limit)" if d.get("lo_hit") else "", d["hi"], " (limit)" if d.get("hi_hit") else ""),
                *d["used"])
        elif kind == "learn_joint":
            self.current = d["port"]
            self.shown = None
            self.hidden, self.phase = True, "learn"
            self.title = "4) Learning my shape: joint {} (motor {}) through its range".format(d["k"] + 1, d["port"])
            self.line = "arm hidden: only where the camera sees each link marker"
        elif kind == "learn_pose":
            self.seen_last = [list(v[:2]) for v in (d.get("seen") or {}).values()]
            self.seen += self.seen_last
            self.line = "{} poses looked at, {} marker sightings".format(d.get("i", 0), len(self.seen))
        elif kind in ("learned", "taught"):
            if not d.get("model"):
                return
            self.arm = arm_from(d["model"], self.gripper)
            self.arm_kind, self.hidden, self.phase = "learned", False, "done"
            self.joints, self.markers = list(self.arm.joints), list(self.arm.markers)
            self.shown, self.current = None, None
            if kind == "learned":
                self.title = "4) Learned: {} joints on motors {}{}".format(
                    self.arm.n, ", ".join(self.arm.joints), " (re-used: same body as last time)" if d.get("reused") else "")
                self.line = "ranges " + ", ".join("{} {:+.0f}..{:+.0f}".format(p, *r) for p, r in zip(self.arm.joints, self.arm.ranges))
            else:
                self.phase = "teach"
                self.title = "5) Grab point taught"
                self.line = "where the jaws hold the object (in the last link marker's frame)"
                self.hold = TEACH_HOLD_S
        elif kind == "obstacles":
            self.phase = "fetch"
            self.obstacles = [tuple(o) for o in d["obstacles"]]
        elif kind == "reach":
            self.reach, self.reach_area = d["cells"], d.get("area")
            self.big = True
        elif kind == "ready":
            self.phase = "fetch"
            self.title = "6) Ready: put the object in the green area"
            self.line = ("" if self.reach_area is None else "green {:.0f} cm2{}".format(
                self.reach_area.get("clear", self.reach_area["reach"]),
                ", amber (in reach, not clear) {:.0f} cm2".format(self.reach_area["reach"] - self.reach_area["clear"])
                if "clear" in self.reach_area else ""))
            self.targets, self.paths = {}, []
            self.sim_paths, self.sim_carry, self.sim_ok = [], None, None
        elif kind == "targets":
            self.targets = {"object": d["obj"], "destination": d["dest"]}
            self.title = "6) Object at ({:.1f}, {:.1f}), destination ({:.1f}, {:.1f}): planning".format(*d["obj"], *d["dest"])
            self.line = ""
        elif kind == "plan":
            self.paths = [(d.get("label", ""), [list(q) for q in leg]) for leg in d["legs"]]
            self.title = "6) Planned: {}".format(d.get("text", ""))
            self.line = "simulated first: no collision (green)" if self.sim_ok else ""
        elif kind == "simulate":
            import sim_gate as sg
            tl = sg.timeline(d["steps"])
            self.paths = []
            self.sim_paths = [(s["name"], s["grab_path_cm"]) for s in d["steps"] if s.get("grab_path_cm")]
            self.sim_ok, self.sim_carry = None, None
            self.verdict = d["verdict"], bool(d["ok"])
            self.title = "6) Simulating the fetch first: pick -> carry -> home{}".format(
                "" if self.arm is not None else " (no arm shape to draw)")
            self.line = ""
            if tl and self.arm is not None:
                self.play = {"tl": tl, "start": None, "speed": float(d.get("speed", PLAY_SPEED)),
                             "end": tl[-1][0], "enc": [self.enc_shown.get(p, 0.0) for p in self.arm.joints]}
            else:
                self._played()
        elif kind == "refused":
            self.title, self.line = "6) REFUSED", d.get("why", "")
        elif kind == "status":
            self.title, self.line = d.get("title", self.title), d.get("line", "")
        elif kind == "end":
            self.title, self.line = "Run ended", d.get("why", "")

    def _found(self, joints=None, markers=None):
        """The arm as far as the wiggles so far show it: the robot's own chain.discover on how
        far each marker turned, then chain.learn on the camera's looks (each link turns about
        a point fixed on the link before it). Rough (three looks a joint) until learned
        properly in step 4. None if it cannot be worked out yet."""
        try:
            import collide_bridge as kb
            CH = kb.CH
            if joints is None:
                joints, markers, _, _ = CH.discover({p: dict(t) for p, t in self.turned.items()})
            rows = []
            for p, e, poses in self.looks:
                enc = [e if j == p else 0.0 for j in joints]
                rows.append((enc, {i: np.asarray(v, float) for i, v in poses.items()}, [0] * len(joints)))
            rng = [tuple(self.ranges.get(j, (-self.wiggle, self.wiggle))) for j in joints]
            chain = CH.learn(joints, markers, rows, rng)
            chain.info["saved"] = "from the discovery wiggles"
            return arm_from(snapshot(chain), self.gripper, source="discovery")
        except Exception:
            return None

    def _played(self):
        """The simulated fetch has been shown: its verdict, the arm back where it really is."""
        text, ok = self.verdict
        self.play, self.sim_carry, self.sim_ok = None, None, ok
        self.title = "6) Simulation: {}".format("Collision not detected -> the real arm goes" if ok else "the real arm stays")
        self.line = text if not ok else text.replace("Collision not detected ", "")
        self.played.set()

    # -- drawing -----------------------------------------------------------------------------
    def _replay(self, now):
        import sim_gate as sg
        pl = self.play
        if pl["start"] is None:
            pl["start"] = now
        t = (now - pl["start"]) * pl["speed"]
        enc, name, carrying = sg.at(pl["tl"], t)
        for p, v in zip(self.arm.joints, enc):
            self.enc_shown[p] = float(v)
        self.sim_carry = self.arm.grab(np.atleast_2d(enc))[0].tolist() if carrying else None
        self.line = "simulated: {}{}, t = {:.1f} of {:.1f} s (shown {:.0f}x faster)".format(
            name, " (carrying)" if carrying else "", min(t, pl["end"]), pl["end"], pl["speed"])
        if t >= pl["end"]:
            self._played()
        return True

    @staticmethod
    def _tip_fan(v, a, k, lo, hi, cur, colour):
        """Step 2: the area the jaw tips of the arm found so far sweep while joint k turns lo..hi
        (the others as drawn now): past the end of the links, so it shows round them."""
        es = np.repeat(np.atleast_2d(np.asarray(cur, float)), 41, axis=0)
        es[:, k] = np.linspace(lo, hi, 41)
        f = a.frames(es)
        piv, ends = f["pivots"][0, k], f["end"]
        pts = []
        for g0, g1 in zip(ends[:-1], ends[1:]):
            p0, p1, p2 = ([q[0], q[1], v.up(0.3)] for q in (piv, g0, g1))
            pts += [p0, p1, p2, p0, p2, p1]       # both windings: RViz only lights a triangle's front
        return {"type": "triangles", "points_cm": pts, "color": colour}, ends

    def _wiggle_tick(self, t, total):
        """Step 2: the motor just tested, swung on the arm found as the robot swung it:
        start -> +wiggle -> -wiggle -> start over the first 80 % of the hold."""
        if not self.wiggle_play:
            return False
        p, start, _ = self.wiggle_play
        w = self.wiggle
        f = min(1.0, t / max(0.8 * total, 1e-6)) * 4.0     # 0..4: quarter swings
        off = w * (f if f < 1 else 2 - f if f < 3 else f - 4)
        self.enc_shown[p] = start + off
        lo, hi = self.wiggle_swept
        self.wiggle_swept = (min(lo, off), max(hi, off))
        return True

    def _glide(self, dt):
        moved = False
        for p, v in self.enc.items():
            s = self.enc_shown.get(p, v)
            step = SHOW_DPS * dt
            n = v if abs(v - s) <= step else s + step * (1 if v > s else -1)
            if n != s:
                moved = True
            self.enc_shown[p] = n
        return moved

    def _scene(self):
        v, a = self.view, self.arm
        mk = []
        if self.reach is not None:
            if len(self.reach["clear"]):
                mk.append(v.cells(self.reach["clear"], REACH_CELL_CM, ls.faded(ls.GREEN, 0.45)))
            if len(self.reach["blocked"]):
                mk.append(v.cells(self.reach["blocked"], REACH_CELL_CM, ls.faded(ls.ORANGE, 0.75)))
        for (oa, ob, r, ids) in self.obstacles:
            mk += v.capsule(oa, ob, r, ls.GREY, 12.0)
        # the arm markers the camera saw at home, labelled by link once known
        for m, pose in self.home_poses.items():
            if (self.markers and m not in self.markers) or self.phase in ("learn", "done", "teach", "fetch"):
                continue                     # (from step 4 the arm is not at home: the labels would be wrong)
            if a is not None and m in a.markers and not self.hidden and self.phase in ("discover", "ranges"):
                continue                     # its link is drawn and labelled (_degrees)
            lab = "marker {}".format(m)
            if m in self.markers and self.joints and len(self.joints) == len(self.markers):
                k = self.markers.index(m)
                lab = "marker {}: link {} (motor {})".format(m, k + 1, self.joints[k])
            col = ls.WHITE
            if a is None:
                mk.append(v.dots([pose[:2]], col, 1.5, h=14))
            mk.append(_key(v.label(np.asarray(pose[:2]) + [0, -4], lab, col, 1.5, h=14), "marker", m))
        if self.seen and self.phase in ("learn", "done"):      # step 4 only
            old = self.seen[-400:-len(self.seen_last)] if self.seen_last else self.seen[-400:]
            if old:
                mk.append(v.dots(old, ls.faded(ls.GREEN, 0.6), 0.8, h=13))
            if self.seen_last and self.phase == "learn":      # the newest look: white
                mk.append(v.dots(self.seen_last, ls.WHITE, 1.8, h=13.5))
        if a is not None and not self.hidden:
            mk += self._degrees(v, a)
        if a is not None and self.phase == "teach" and a.tool is not None:
            e = [self.enc_shown.get(j, 0.0) for j in a.joints]
            g = a.grab(np.atleast_2d(e))[0]
            mk.append(v.dots([g], ls.YELLOW, 2.2, h=14))
            mk.append(_key(v.label(g + [0, -4], "grab point", ls.YELLOW, 1.8, h=14), "grab"))
            for i, (label, leg) in enumerate(self.paths):
                try:
                    Q = np.asarray(leg, float)
                    dense = np.concatenate([np.linspace(q0, q1, 20) for q0, q1 in zip(Q[:-1], Q[1:])]) if len(Q) > 1 else Q
                    g = a.grab(self._q_to_enc(dense))
                    mk.append(v.line(g, [ls.CYAN, ls.YELLOW][i % 2], 0.5, h=2.5))
                except Exception:
                    pass
        if self.sim_paths:
            col = ls.WHITE if self.sim_ok is None else (ls.GREEN if self.sim_ok else ls.RED)
            for i, (name, path) in enumerate(self.sim_paths):
                if len(path) > 1:
                    mk.append(v.line(path, col, 0.45, h=2.5 + 0.1 * i))
                    mk.append(_key(v.label(np.asarray(path[len(path) // 2]) + [0, 3], "sim: " + name, col, 1.3), "sim", name))
        for name, xy in self.targets.items():
            if name == "object" and self.sim_carry is not None:
                xy = self.sim_carry          # carried in the simulation
            mk.append(v.dots([xy], ls.RED if name == "object" else ls.YELLOW, 2.5, h=3))
            mk.append(_key(v.label(np.asarray(xy) + [0, 4], name, ls.WHITE, 1.6), "target", name))
        return mk

    def _degrees(self, v, a):
        """The degrees as the arm is built, as calibration_replay.py shows them.
        discover: each joint found, its wiggle (fan, +-wiggle at the ends) and how far its link
        turned; ranges: the joint being swept, its motor angle now, then its range (fan, ghost
        arm and the motor angle at each end); the joints done keep their fan and end angles."""
        if self.phase not in ("discover", "ranges"):
            return []                     # step 4 on (learning, learned, fetch): no fans, no angles
        import calibration_replay as cr
        # every cone hangs off its link: drawn from where the arm is drawn now (the other joints
        # as they are), so it moves with the links before it
        mk = []
        home = [self.enc_shown.get(j, 0.0) for j in a.joints]
        shown = None if self.shown is None or self.shown >= a.n else self.shown
        f0 = a.frames([home])
        if self.phase == "discover":
            w = self.wiggle
            playing = self.wiggle_play[0] if self.wiggle_play else None
            for k, p in enumerate(a.joints):
                if p not in self.turned:
                    continue
                deg = "?" if self.turned[p].get(a.markers[k]) is None else "{:.0f} deg".format(self.turned[p][a.markers[k]])
                lab = ("link {} (motor {}): turned {}".format(k + 1, p, deg) if self.joints   # the order is known
                       else "motor {}: link turned {}".format(p, deg))
                mk.append(_key(v.label(f0["markers"][0, k] + [0, -4], lab, ls.YELLOW if p == playing else ls.WHITE, 1.5, h=14),
                               "link", p))
                if p == playing:              # the motor just tested: its cone as it swings, its ends
                    lo, hi = self.wiggle_swept
                    if hi - lo > 1.0:
                        st = self.wiggle_play[1]
                        fan, ends = self._tip_fan(v, a, k, st + lo, st + hi, home, ls.faded(ls.CYAN, 0.35))
                        mk.append(fan)
                        for i, (val, g) in enumerate(((lo, ends[0]), (hi, ends[-1]))):
                            if abs(val) > 2.0:
                                mk.append(_key(v.label(g + [0, 3], "{:+.0f}".format(val), ls.CYAN, 1.8), "wiggle", p, i))
                else:                         # found before: its cone, faint
                    fan, _ = self._tip_fan(v, a, k, -w, w, home, ls.faded(ls.CYAN, 0.15))
                    mk.append(fan)
            return mk
        for k, p in enumerate(a.joints):
            if shown is not None and k >= shown:
                continue
            if p in self.ranges:
                lo, hi = self.ranges[p]
                if p == self.current:
                    js = cr.joint_scene(v, a, k, lo, hi, None, home, shown)
                    ends_txt = [m for m in js if m.get("type") == "text"]     # the lo end, the hi end
                    for i, m in enumerate(ends_txt):
                        _key(m, "range", p, i)
                    mk += js
                else:
                    fan, ends = cr.sweep_fan(v, a, k, lo, hi, home, ls.faded(ls.BLUE, 0.2), shown)
                    mk.append(fan)
                    mk.append(_key(v.label(ends[0] - [0, 3], "{:+.0f}".format(lo), ls.CYAN, 1.6), "range", p, 0))
                    mk.append(_key(v.label(ends[-1] - [0, 3], "{:+.0f}".format(hi), ls.CYAN, 1.6), "range", p, 1))
            elif p == self.current and self.phase == "ranges":      # being swept: the cone so far, where it is now
                e = [self.enc_shown.get(j, 0.0) for j in a.joints]
                lo, hi = self.swept.get(p, (0.0, 0.0))
                lo, hi = min(lo, e[k], 0.0), max(hi, e[k], 0.0)
                self.swept[p] = (lo, hi)
                if hi - lo > 1.0:
                    fan, ends = cr.sweep_fan(v, a, k, lo, hi, home, ls.faded(ls.BLUE, 0.25), shown)
                    mk.append(fan)
                    for i, (val, g) in enumerate(((lo, ends[0]), (hi, ends[-1]))):
                        if abs(val) > 1.0:     # (once up, it stays up: no blinking near the live angle)
                            mk.append(_key(v.label(g - [0, 3], "{:+.0f}".format(val), ls.CYAN, 1.5), "range", p, i))
                end = cr.link_end(a, [e], shown)[0]
                mk.append(_key(v.label(end + [0, -3.5], "motor {}: {:+.0f} deg".format(p, e[k]), ls.CYAN, 2.0, h=14),
                               "angle", p))
        return mk

    def _view(self, markers, joints):
        """Steps 1-3: the middle and zoom that fit what is drawn (markers, the arm as drawn);
        else the whole table."""
        if self.phase not in ("", "discover", "ranges") or self.play is not None:
            self.focus_key, self.focus_box = None, None
            return HOME_VIEW
        pts = [p[:2] for m in markers if m.get("type") != "text" for p in m.get("points_cm", [])]
        pts += [p[:2] for m in markers if m.get("type") == "text" and m.get("ns") != "stage"
                for p in m.get("points_cm", [])]
        a = None if self.hidden else self.arm
        if a is not None:
            f = a.frames([[self.enc_shown.get(j, 0.0) for j in a.joints]])
            pts += [list(q) for q in f["pivots"][0]] + [list(f["end"][0]), list(np.asarray(a.base, float))]
        if not pts:
            return HOME_VIEW
        P = np.asarray(pts, float)
        lo, hi = P.min(0) - FIT_MARGIN_CM, P.max(0) + FIT_MARGIN_CM
        key = (self.phase, self.current, None if a is None else (a.n, tuple(a.joints)))
        if key == self.focus_key and self.focus_box is not None:     # only ever zoom out within a step
            lo, hi = np.minimum(lo, self.focus_box[0]), np.maximum(hi, self.focus_box[1])
        self.focus_key, self.focus_box = key, (lo, hi)
        size = np.maximum(hi - lo, 1.0)
        zoom = float(np.clip(min(FIT_W_CM / size[0], FIT_H_CM / size[1]), 1.0, ZOOM_MAX))
        c = (lo + hi) / 2 - [0.0, TITLE_ROOM_CM / zoom]
        return {"center_cm": c.round(2).tolist(), "zoom": round(zoom, 3)}

    def render(self):
        a = None if self.hidden else self.arm
        if a is not None:
            shown = None if self.shown is None or self.shown >= a.n else self.shown
            self.view.urdf = ut.to_urdf(a, show_links=shown)
            enc = [self.enc_shown.get(p, 0.0) for p in a.joints]
            joints = a.joint_values(enc)
        else:
            self.view.urdf = EMPTY_URDF
            joints = {}
        markers = self._scene()
        view = self._ease(self._view(markers, joints))
        text = self.title + ("\n" + self.line if self.line else "")
        if a is not None and self.arm_kind == "found":
            text += "\n(shape from the discovery wiggles: rough until learned)"
        # every label off the arm, the obstacles, the dots and each other, as big as the title
        markers = label_layout.layout(markers, view, self._arm_caps(a, shown if a is not None else None), text,
                                      memory=self.label_memory)
        self.view.show(joints, text=text, markers=markers, view=view)

    def _ease(self, target):
        """The view a bit closer to target (zoom in proportion): what RViz shows this frame."""
        now = self.view_now
        z0, z1 = now["zoom"], target["zoom"]
        z = math.exp(math.log(z0) + VIEW_EASE * (math.log(z1) - math.log(z0)))
        c = [a + VIEW_EASE * (b - a) for a, b in zip(now["center_cm"], target["center_cm"])]
        self.view_busy = abs(z - z1) > 0.01 or max(abs(a - b) for a, b in zip(c, target["center_cm"])) > 0.1
        if not self.view_busy:
            z, c = z1, list(target["center_cm"])
        self.view_now = {"center_cm": c, "zoom": z}
        return self.view_now

    def _arm_caps(self, a, shown):
        """The arm as drawn, for label_layout: [(a, b, half width, height of its top)] (cm)."""
        if a is None:
            return []
        g = a.geometry
        top = g["arm_height_cm"] + g["link_height_cm"] / 2
        f = a.frames([[self.enc_shown.get(j, 0.0) for j in a.joints]])
        piv, end = f["pivots"][0], f["end"][0]
        n = a.n if shown is None else max(0, min(shown, a.n))
        caps = [(piv[0], piv[0], g["base_radius_cm"], top)]
        for k in range(n):
            nxt = piv[k + 1] if k + 1 < a.n else end
            caps.append((piv[k], nxt, a.width(k) / 2, top))
        return caps

    def _run(self):
        """Shows the events as the robot sent them, at their own spacing. A hold (step 2: a
        motor's result, step 5: the grab point) stops this clock for a while; then it runs
        CATCH_UP times faster until it is back with the robot, so nothing is skipped."""
        try:
            if self.start_viewer:
                print("   RViz: {}".format(ls.start_viewer()))
            self.render()
            pending = collections.deque()
            vt = prev = last = time.time()      # vt: when what is shown now was sent
            hold_t0 = hold_until = 0.0
            dirty = False
            while True:
                try:
                    pending.append(self.q.get(timeout=0.02))
                    while True:
                        pending.append(self.q.get_nowait())
                except queue.Empty:
                    pass
                now = time.time()
                if any(k == "end" for k, _, _ in pending):     # closing: everything at once
                    while pending:
                        kind, d, _ = pending.popleft()
                        if kind == "reach":
                            d = {"cells": _cells(d["region"]), "area": dict(d["region"].area)}
                        self.handle(kind, d)
                    self.render()
                    self.played.set()
                    return
                if now < hold_until:                  # holding: the clock stands still
                    prev = now
                    if now - last >= 1.0 / RATE_HZ:
                        if not self._wiggle_tick(now - hold_t0, hold_until - hold_t0):
                            self._glide(now - last)
                        self.render()
                        last = now
                    continue
                if hold_until:                        # the hold is over
                    hold_until = 0.0
                    if self.wiggle_play:              # back where the motor really is
                        self.enc_shown[self.wiggle_play[0]] = self.wiggle_play[1]
                        self.wiggle_play = None
                    dirty = True
                vt = min(now, vt + (now - prev) * (CATCH_UP if now - vt > 0.05 else 1.0))
                prev = now
                while pending and pending[0][2] <= vt:
                    kind, d, _ = pending.popleft()
                    if kind == "reach":
                        d = {"cells": _cells(d["region"]), "area": dict(d["region"].area)}
                    self.handle(kind, d)
                    dirty = dirty or kind != "enc"
                    if self.hold > 0:
                        hold_t0, hold_until, self.hold = now, now + self.hold, 0.0
                        break
                rate = RATE_HZ_BIG if self.big else RATE_HZ
                if now - last < 1.0 / rate:
                    continue
                moved = self._replay(now) if self.play is not None else self._glide(now - last)
                if dirty or moved or self.view_busy:
                    self.render()
                    dirty = False
                last = now
        except Exception:
            self.ok = False
            self.played.set()
            print("   (RViz mirror switched off -- the run is not affected):\n" +
                  "".join("     " + s for s in traceback.format_exc().splitlines(True)[-4:]))


def _key(spec, *name):
    """Name a label (label_layout keeps each label's place by its name, frame to frame)."""
    spec["key"] = "/".join(str(v) for v in name)
    return spec


def _cells(region):
    """reachmap.Region -> {"clear", "blocked"} tile centres (cm), REACH_CELL_CM apart."""
    step = max(1, int(round(REACH_CELL_CM / region.cell)))
    reach = region.masks["reach"][::step, ::step]
    clear = region.masks.get("clear", region.masks["reach"])[::step, ::step]

    def centres(mask):
        rows, cols = np.nonzero(mask)
        return (np.c_[cols, rows] * region.cell * step + region.lo_cm).round(2).tolist()
    return {"clear": centres(clear), "blocked": centres(reach & ~clear)}


def make(enabled, start_viewer=False):
    """The mirror for --rviz, or NULL (also NULL if it cannot be set up: the run goes on)."""
    if not enabled:
        return NULL
    try:
        return Mirror(start_viewer)
    except Exception as e:
        print("   (RViz mirror not available: {}; going on without it)".format(e))
        return NULL
