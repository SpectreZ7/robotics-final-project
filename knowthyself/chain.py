"""An arm with ANY number of joints in the table plane, learned from the camera.

Nothing here knows how many joints there are, which motor port drives which, which way
they turn, or how they are geared. It needs:
  - one ArUco marker on each link (any id; each marker gives position AND heading),
  - motors that each turn one joint about a vertical axis (the gripper aside).

  discover:  wiggle each motor alone and see how far each marker turns. A joint turns
             every link beyond it fully, the ones before it only by a kick back through
             their slop: scoring every joint order against that gives the number of joints,
             their order, and which marker sits on which link.
  check:     learn_best: the order is checked again from the learning poses (in the right
             one each link turns about ONE point on the link before it).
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

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
LEGACY = CONFIG_DIR / "chain_model.json"      # before Dec 11: one file for whichever arm


def model_path(markers):
    """Each arm keeps its own model, named by its link markers (2 joints: 10-11, 3: 10-11-30),
    so switching arms does not overwrite the other's model or taught grab point."""
    return CONFIG_DIR / "chain_model_{}.json".format("-".join(str(int(m)) for m in sorted(markers)))


def saved_arms():
    return [c for c in (Chain.load(f) for f in sorted(CONFIG_DIR.glob("chain_model_*.json"))) if c is not None]


GRAB_POINT = CONFIG_DIR / "grab_point.json"


def saved_tool(markers):
    """The grab point, if taught: it is in the frame of the marker ON THE GRIPPER (the last
    link's), so it belongs to the gripper, not to the arm: it holds for any arm that gripper
    is put on, 2 joints or 3, any link lengths, as long as that marker stays put on it."""
    last = int(markers[-1])
    if GRAB_POINT.exists():
        d = json.loads(GRAB_POINT.read_text())
        if int(d["marker"]) == last:
            return np.asarray(d["uv"], float)
    for f in [model_path(markers), LEGACY] + sorted(CONFIG_DIR.glob("chain_model_*.json")):
        c = Chain.load(f)
        if c is not None and c.markers[-1] == last and c.tool is not None:
            return c.tool
    return None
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


def turned(before, after):
    """{id: how far the marker turned (deg)} for markers seen both times, None if hidden in
    either look. Heading, not position: everything beyond a joint turns as much as the joint
    does, however close it sits to the pivot."""
    return {i: (abs(float(np.degrees(wrap(after[i][2] - before[i][2]))))
                if i in before and i in after else None)
            for i in set(before) | set(after)}


def discover(turned_by, min_deg=6.0):
    """turned_by: {port: {marker id: deg it turned when that motor alone turned, or None if
    hidden}}. Returns (joints shoulder->tip, one marker id per link, ports that moved
    nothing, note).

    In a chain, joint k turns every link from k out, fully, and the links before it only by
    the kick back through their slop (Dec 10: the middle joint swung the shoulder's link
    up to 25 deg). So this does not count "moved" markers; it scores every joint order
    against how far each marker turned RELATIVE to the most-turned one, and a marker
    hidden in a look is simply left out of that motor's score (Dec 10: the middle link's
    marker hidden during the shoulder's wiggle put the middle joint first)."""
    import itertools
    still = sorted(p for p, t in turned_by.items() if max([v for v in t.values() if v is not None] or [0]) < min_deg)
    ports = sorted(p for p in turned_by if p not in still)
    if not ports:
        raise ValueError("no motor turned any marker: are the arm markers in view?")
    ids = sorted(set().union(*(turned_by[p] for p in ports)))
    share = {}       # (port, id) -> 0..1, how far it turned against the most-turned marker
    for p in ports:
        top = max(v for v in turned_by[p].values() if v is not None)
        for i in ids:
            v = turned_by[p].get(i)
            if v is not None:
                share[p, i] = min(1.0, v / top)

    def cost(order, i, L):
        """Misfit of marker i on link L (-1 = not on the arm) if the joints go in this order."""
        return sum((float(k <= L) - share[p, i]) ** 2 for k, p in enumerate(order) if (p, i) in share)

    results = []
    n = len(ports)
    for order in itertools.permutations(ports):
        # one marker for each link (every link has one); any other marker wherever fits best
        free = {i: min(cost(order, i, L) for L in range(-1, n)) for i in ids}
        for pick in itertools.permutations(ids, n):
            total = sum(cost(order, i, k) for k, i in enumerate(pick))
            total += sum(free[i] for i in ids if i not in pick)
            results.append((total, order, list(pick)))
    if not results:
        raise ValueError("the motors do not move the markers like one chain with a marker on each "
                         "link (a marker hidden, loose, or two motors on one link?): {}".format(
                             {p: {i: None if v is None else round(v) for i, v in t.items()} for p, t in turned_by.items()}))
    results.sort(key=lambda r: (r[0], r[2]))
    total, order, markers = results[0]
    other = next((r for r in results if r[1] != order), None)
    note = ""
    if other is not None and other[0] - total < 0.3:
        note = "unsure between joint orders {} and {} (learning checks it)".format(list(order), list(other[1]))
    return list(order), markers, still, note


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------
MISREAD_DEG = 35.0   # a link seen further than this off its motor: the marker was misread
PLAY_SAMPLES = 8     # play_now(): the latest this many looks each way
MAX_PLAY_DEG = 20.0  # ... a half band at most this
MAX_ZERO_DEG = 8.0   # ... the model's zero moved by at most this in a run
# The ranges stop 10 motor deg short of where the range sweep's motor stalled (lab/
# robot_test.py MARGIN). A motor may go DRIVE_PAST_DEG of that further, 3 short of the
# stall, to push its link to the end through the play: plans put a link up to the LEARNED
# half band from the range's end, and with more play than learning found the motor has to
# go past the end to get it there. (Dec 17: destination at the shoulder's end, learned
# +-3.7 deg, real +-10: the motor held at its range end, the bottle stopped 1.5-4 cm short
# of the marker every time -- by hand it went there easily.)
DRIVE_PAST_DEG = 7.0
UNMEASURED_DEG = 145.0   # a range end this far out is the sweep's cap, not a stall: no further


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
        self.stops = [[None, None] for _ in self.joints]   # this run only: where a joint got stuck
        self.last_dir = {}        # port -> which way its motor last turned (+1/-1); the lab program's own dict
        self.play_seen = [[] for _ in self.joints]   # this run: (way the link last turned, seen - encoder model)
        self.play_h = None                            # this run: each half band as seen (rad), once seen both ways
        self.zero_moved = np.zeros(len(self.joints))  # this run: how far play_now() has moved each zero (rad)

    @property
    def n(self):
        return len(self.joints)

    # ranges ----------------------------------------------------------------------
    def usable_ranges(self):
        """The joint ranges, cut short where a joint got stuck during this run."""
        out = []
        for (lo, hi), (slo, shi) in zip(self.ranges, self.stops):
            lo2 = lo if slo is None else max(lo, slo)
            hi2 = hi if shi is None else min(hi, shi)
            out.append((lo2, hi2) if lo2 < hi2 else (lo, hi))
        return out

    def drive_ranges(self):
        """Where the motors may be sent: usable_ranges, but DRIVE_PAST_DEG further at each
        end that is where the range sweep stalled (not one blocked this run, not the sweep's
        cap)."""
        out = []
        for (lo, hi), (rlo, rhi) in zip(self.usable_ranges(), self.ranges):
            if lo == rlo and abs(rlo) < UNMEASURED_DEG:
                lo -= DRIVE_PAST_DEG
            if hi == rhi and abs(rhi) < UNMEASURED_DEG:
                hi += DRIVE_PAST_DEG
            out.append((lo, hi))
        return out

    def block(self, k, enc, direction, margin=3.0):
        """Joint k got stuck at encoder `enc` going `direction` (+1/-1): don't plan past it
        again this run (not saved: an object in the way today is not the arm's shape)."""
        if direction > 0:
            self.stops[k][1] = enc - margin
        else:
            self.stops[k][0] = enc + margin

    # encoders <-> joint angles ---------------------------------------------------
    def q_from_enc(self, enc):
        return self.slope * np.asarray(enc, float) * DEG + self.offset

    def enc_from_q(self, q):
        return (np.asarray(q, float) - self.offset) / (self.slope * DEG)

    def q_bounds(self, slop=True):
        """The angles (rad) each link can really be put at. The ranges end where the motor
        stalled pushing its link against a stop, so the link itself sits the half dead band
        short of the motor's mid-band angle there; and inside these the link can be put at
        any angle coming either way (the motor never has to go past its range to take up
        the slop). slop=False: the motor's own mid-band range.
        (Dec 11: the shoulder's half band was 10 deg -- the full range promised the reach
        map's green area and the plans poses the link cannot get to.)"""
        r = self.usable_ranges()
        a = self.q_from_enc([v[0] for v in r])
        b = self.q_from_enc([v[1] for v in r])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        if not slop:
            return lo, hi
        h = np.abs(self.half_slop())
        lo2, hi2 = lo + h, hi - h
        # with the play the camera has seen (play_now): the link gets to its motor's furthest
        # (the drive ranges, past the usable ends) less that play -- and never nearer the end
        # than the learned band put it (Dec 17: learned 3.7, real 10 -- plans to poses at the
        # shoulder's end that its motor could not push the link to: "would run out of range")
        hp = getattr(self, "play_h", None)
        if hp is not None and len(hp) == self.n:
            d = self.drive_ranges()
            ad = self.q_from_enc([v[0] for v in d])
            bd = self.q_from_enc([v[1] for v in d])
            hp = np.maximum(h, np.asarray(hp, float))
            lo2 = np.maximum(lo2, np.minimum(ad, bd) + hp)
            hi2 = np.minimum(hi2, np.maximum(ad, bd) - hp)
        # The play seen can eat a short joint's whole range (Dec 18: the shoulder's 51 deg
        # range, 20 deg seen; lo == hi crashed the solver): fall back to the learned band,
        # then to a sliver round its middle -- never an empty range.
        ok = lo2 < hi2
        lo2, hi2 = np.where(ok, lo2, lo + h), np.where(ok, hi2, hi - h)
        ok = lo2 < hi2
        mid = (lo + hi) / 2
        return np.where(ok, lo2, mid - 0.5 * DEG), np.where(ok, hi2, mid + 0.5 * DEG)

    def half_slop(self):
        """Half each joint's dead band (rad, signed as learned: angle = slope*enc*DEG +
        offset - h*direction the motor last turned)."""
        return np.asarray(self.info.get("half_slop_rad") or [0.0] * self.n, float)

    def play_now(self, enc_now, off, unknown=()):
        """Each joint's half dead band (rad) as the camera has seen it this run (play_seen),
        the learned band until it has seen both sides; and how far this call moved each
        joint's zero (rad; the ranges move with it). Records off (seen - encoder model, rad)
        as a new sample where the encoder has moved since the last."""
        h0 = np.abs(self.half_slop())
        if getattr(self, "play_seen", None) is None or len(self.play_seen) != self.n:
            self.play_seen = [[] for _ in range(self.n)]
        last = getattr(self, "last_dir", None) or {}
        h, centre = h0.copy(), np.zeros(self.n)
        for k in range(self.n):
            d = last.get(self.joints[k])
            if d and k not in set(unknown) and abs(off[k]) < MISREAD_DEG * DEG:
                way = int(np.sign(d * self.slope[k]))       # which way the LINK was pushed
                seen = self.play_seen[k]
                if not seen or seen[-1][2] != enc_now[k] or seen[-1][0] != way:
                    seen.append((way, float(off[k]), float(enc_now[k])))
                    del seen[:-2 * PLAY_SAMPLES]
            up = [o for w, o, _ in self.play_seen[k] if w > 0][-PLAY_SAMPLES:]
            down = [o for w, o, _ in self.play_seen[k] if w < 0][-PLAY_SAMPLES:]
            if up and down:
                # half the difference is the play (the zero's error cancels out of it), the
                # middle how far the zero is out
                lo, hi = float(np.median(up)), float(np.median(down))
                h[k] = float(np.clip((hi - lo) / 2, h0[k], MAX_PLAY_DEG * DEG))
                c = float(np.clip((hi + lo) / 2, -MAX_ZERO_DEG * DEG, MAX_ZERO_DEG * DEG))
                if len(up) >= 2 and len(down) >= 2 and abs(c) > 1.0 * DEG:
                    # The zero IS out after --reuse: rezero() puts each link the LEARNED half
                    # band into its play, and it sits the real one in (Dec 17's shoulder:
                    # learned 3.7, real ~10: its zero 6 deg out). Uncorrected, every take-up
                    # that turns a joint round comes up 6 deg short (rehearsal: 4 grabs missed).
                    # So: put it right -- and the ranges in encoder terms with it, as rezero()
                    # does: the stops are where they are, only the encoders' reading of them
                    # was out. (Moved without them, the shoulder's end moved 6 deg inwards and
                    # today's destination, 0.5 deg inside that end, was refused every time.)
                    # At most MAX_ZERO_DEG in all this run.
                    if len(getattr(self, "zero_moved", ())) != self.n:
                        self.zero_moved = np.zeros(self.n)
                    done = float(self.zero_moved[k])
                    step = float(np.clip(c, -MAX_ZERO_DEG * DEG - done, MAX_ZERO_DEG * DEG - done))
                    self.offset = np.asarray(self.offset, float).copy()
                    self.offset[k] += step
                    self.zero_moved[k] += step
                    d_enc = step / (self.slope[k] * DEG)
                    lo_r, hi_r = self.ranges[k]
                    self.ranges[k] = (lo_r - d_enc, hi_r - d_enc)
                    self.play_seen[k] = [(w, o - step, e) for w, o, e in self.play_seen[k]]
                    centre[k] = step       # the caller's off was from the old zero
                if len(up) >= 2 and len(down) >= 2:
                    if getattr(self, "play_h", None) is None or len(self.play_h) != self.n:
                        self.play_h = h0.copy()
                    self.play_h[k] = h[k]
            elif up or down:
                # one side only: at least the learned band; halfway to what is seen (the
                # zero's error is in it too -- coming up short is safe, overshooting is not)
                a = float(np.median(np.abs(up or down)))
                h[k] = max(h0[k], 0.5 * (h0[k] + min(a, MAX_PLAY_DEG * DEG)))
        return h, centre

    def motor_targets(self, enc_now, q_seen, q, still_deg=0.3, unknown=()):
        """Encoder targets that put the links at q (rad), from where the camera sees them now
        (q_seen) and the encoders now, the slop taken up: a link turning back the way it came
        stays put until its motor has crossed the dead band (without this every correction
        that turns a joint round comes up short -- Dec 11: the shoulder's 20 deg band, and
        the corrections stalled 2-5 cm off). Where the link sits in its band comes from the
        camera (seen - encoder model), held to the band. A joint asked to turn under
        still_deg stays where it is. unknown: joints whose link was NOT seen (its marker
        hidden): no take-up for them -- taken as already pushing, the link can only lag
        behind, never jump a whole band at once (sim: 18 deg, the arm 4 cm into the wall)."""
        enc_now = np.asarray(enc_now, float)
        dq = np.asarray(q, float) - np.asarray(q_seen, float)
        h = np.abs(self.half_slop())
        off = np.asarray(q_seen, float) - self.q_from_enc(enc_now)
        # The play is not what learning found. Under load, and with the elbow's motor riding
        # on the shoulder's link and shoving it round, Dec 17's shoulder sat 7-10 deg behind
        # its motor after turning up and 8-14 ahead after turning down (+-10 round a zero 2
        # deg out) where its learning said +-3.7; taken up by 3.7, every correction that
        # turned it round came up short, and near a range end the bottle stopped 4 cm short.
        # So: from where the camera has seen each link this run, after its motor last turned
        # up and after it last turned down, half the difference is the play (the most it was
        # seen off its motor, as tried first, has the zero's error in it too: the sim's took
        # up 14 deg for 10, every turn-round overshot, and the corrections swung 2.5 <-> 8 cm
        # and never settled).
        raw = np.abs(off)
        h, moved = self.play_now(enc_now, off, unknown)
        off = off - moved               # off was from the zero before play_now moved it
        sits = np.clip(off, -h, h)
        moving = np.abs(dq) > still_deg * DEG
        # seen VERY far off its motor: a marker misread -- where the link sits is anybody's
        # guess: no take-up (it may lag, not jump)
        unknown = set(unknown) | {k for k in range(self.n) if raw[k] > MISREAD_DEG * DEG}
        # pushing up, the link trails the motor's mid-band angle by h: the motor has the
        # band's far side to reach first (0 if already pushing that way, 2h from the other)
        extra = np.where(moving, np.sign(dq) * h + sits, 0.0)
        for k in unknown:
            extra[k] = 0.0
        return enc_now + np.where(moving, dq + extra, 0.0) / (self.slope * DEG)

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

    def q_seen(self, poses, near=None, fill=None):
        """Joint angles from the markers' headings (None if a link marker is missing, unless
        fill: joint angles to take a hidden link's heading from, relative to the link before
        it). near: pick the whole turn closest to these angles."""
        if any(m not in poses for m in self.markers) and fill is None:
            return None
        th, prev = [], 0.0
        for k, m in enumerate(self.markers):
            prev = poses[m][2] if m in poses else prev + fill[k]
            th.append(prev)
        q = np.array([th[0]] + [th[k] - th[k - 1] for k in range(1, self.n)])
        ref = np.zeros(self.n) if near is None else np.asarray(near, float)
        return ref + wrap(q - ref)

    # inverse -----------------------------------------------------------------------
    def solve(self, target, q_start, tol_cm=0.3, n_starts=12, rng=0, best_effort=False, bounds=None,
              weights=None):
        """Joint angles putting the grab point on target, inside the angles the links can
        really be put at (q_bounds), closest to q_start. Returns (q, "") or (None, reason);
        with best_effort, the closest it can get instead of None, and the reason as a note.
        bounds: (lo, hi) instead of q_bounds()."""
        from scipy.optimize import least_squares
        target = np.asarray(target, float)
        lo, hi = self.q_bounds() if bounds is None else bounds
        eps = 1e-6
        q_start = np.clip(np.asarray(q_start, float), lo + eps, hi - eps)
        reg = 0.05   # cm per rad: picks among equally good answers the one nearest q_start
        w = np.ones(self.n) if weights is None else np.asarray(weights, float)

        def f(q):
            return np.r_[self.grab(q) - target, reg * w * (q - q_start)]
        g = np.random.default_rng(rng)
        starts = [q_start, (lo + hi) / 2] + [g.uniform(lo, hi) for _ in range(n_starts)]
        good, best, best_q = [], np.inf, None
        for q0 in starts:
            r = least_squares(f, np.clip(q0, lo + eps, hi - eps), bounds=(lo, hi))
            err = float(np.hypot(*(self.grab(r.x) - target)))
            if err < best:
                best, best_q = err, r.x
            if err <= tol_cm:
                good.append(r.x)
        if not good:
            why = "out of reach inside the joint ranges (gets within {:.1f} cm at best)".format(best)
            return (best_q, why) if best_effort else (None, why)
        return min(good, key=lambda q: np.abs(q - q_start).sum()), ""

    def reach(self, target, enc_now):
        """Encoder targets (deg) for the grab point on target, from the encoder model."""
        q, why = self.solve(target, self.q_from_enc(enc_now))
        return (None, why) if q is None else (self.enc_from_q(q), "")

    def correction_q(self, enc_now, poses, aim, fill=None):
        """Joint angles that should put the grab point on aim, from the joint angles the
        camera SEES. Returns (q, seen, slip_deg, note), slip = seen - encoder model; q None
        if the last link's marker is not seen. A hidden link marker (not the last) is taken
        from its encoder, relative to the link before it. Best effort: if aim is out of reach
        it goes as close as it can (note says so), rather than not at all."""
        if self.markers[-1] not in poses:
            return None, None, None, "marker {} (last link) not seen".format(self.markers[-1])
        model = self.q_from_enc(enc_now)
        seen = self.q_seen(poses, near=model, fill=model if fill is None else fill)
        if any(m not in poses for m in self.markers):
            # a hidden link: bend the guess to fit where the last link's marker says the end is
            g = self.grab_seen(poses)
            if np.hypot(*(g - self.grab(seen))) > 0.5:
                lo, hi = self.q_bounds(slop=False)
                h = np.abs(self.half_slop())
                seen, _ = self.solve(g, seen, best_effort=True, bounds=(lo - h, hi + h))
        q, why = self.solve(aim, seen, best_effort=True)
        return q, seen, np.degrees(seen - model), why

    def correction(self, enc_now, poses, aim):
        """Encoder targets that should put the grab point on aim (correction_q, the slop
        taken up). Returns (targets, slip_deg, note)."""
        q, seen, slip, why = self.correction_q(enc_now, poses, aim)
        if q is None:
            return None, None, why
        return self.motor_targets(enc_now, seen, q), slip, why

    # saving --------------------------------------------------------------------------
    def save(self, path=None):
        path = path or model_path(self.markers)
        if self.tool is not None:
            GRAB_POINT.write_text(json.dumps({"marker": self.markers[-1], "uv": self.tool.tolist(),
                                              "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        d = {"joints": self.joints, "markers": self.markers, "base": self.base.tolist(),
             "pivots": [None if p is None else p.tolist() for p in self.pivots],
             "centres": [c.tolist() for c in self.centres], "slope": self.slope.tolist(),
             "offset": self.offset.tolist(), "ranges": self.ranges,
             "tool": None if self.tool is None else self.tool.tolist(), "info": self.info,
             "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        Path(path).write_text(json.dumps(d, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

    @classmethod
    def load(cls, path):
        if not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        c = cls(d["joints"], d["markers"], d["base"], d["pivots"], d["centres"], d["slope"],
                d["offset"], d["ranges"], d.get("tool"), d.get("info"))
        c.info["saved"] = d.get("saved")
        return c

    def rezero(self, poses, dirs):
        """After re-homing (encoders := 0 in a home pose that may differ a little): the new
        offsets from ONE camera look, instead of learning the arm again. dirs: which way each
        motor last turned before the look (+1/-1), so the link's side of its dead band is
        known. Shifts the ranges with the offsets (they are in encoder terms). Returns the
        shift in motor deg per joint, or None if a link marker is not seen."""
        seen = self.q_seen(poses, near=self.offset)
        if seen is None:
            return None
        h = np.asarray(self.info.get("half_slop_rad") or [0.0] * self.n, float)
        new = seen + h * np.asarray(dirs, float)          # angle = slope*enc + offset - h*dir
        shift = (self.offset - new) / (self.slope * DEG)
        self.offset = new
        self.ranges = [(lo + d, hi + d) for (lo, hi), d in zip(self.ranges, shift)]
        self.stops = [[None, None] for _ in self.joints]
        return shift

    def body_error(self, poses):
        """Is this still my body? Put the links at the angles the markers' headings show and
        compare where the model puts each marker with where the camera sees it (cm, worst
        one). A link made longer or shorter, or a marker moved, shows up here. None if a
        link marker is hidden."""
        q = self.q_seen(poses)
        if q is None:
            return None
        return max(float(np.hypot(*(lp[:2] - poses[m][:2]))) for lp, m in zip(self.link_poses(q), self.markers))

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
    half = []
    for k in range(n):
        try:
            p, c, fit, use, phi = fit_pivot(markers, rows, k)
        except ValueError as e:
            raise ValueError("joint {} (motor {}): {}".format(k + 1, joints[k], e))
        fit_cm.append(fit)
        if k == 0:
            base = p
            pivots.append(None)
        else:
            pivots.append(p)
        centres.append(c)
        a, b, h, _, s = fit_encoder(enc[use, k], dirs[use, k], phi)
        # gearing and slop from this joint's OWN sweep, the link followed through its dead
        # band pose by pose (Dec 11: the shoulder's band was ~30 deg, wider than one learning
        # step, and the other joints' sweeps swung it 27 deg with its motor still -- fitted
        # from every pose, a straight line made that 7 deg of slop and the gearing 0.86 for
        # about 1.0; every move then came up short of its band, and the corrections stalled
        # 2-5 cm off)
        own = own_sweep(enc, k)
        if len(own) >= 5:
            seen = {i: p for i, p in zip(use, phi)}
            if sum(i in seen for i in own) >= 5:
                a, b, H, _ = fit_play(enc[own, k], [seen.get(i) for i in own])
                h = H * np.sign(a)
                s = np.degrees(wrap(np.unwrap(phi) - (a * enc[use, k] * DEG + b)))
        if np.ptp(enc[use, k]) < 10:
            raise ValueError("motor {} barely turned while learning".format(joints[k]))
        if not 0.05 < abs(a) < 5:
            raise ValueError("motor {}: joint turns {:.2f} deg per motor deg -- not a joint it drives?".format(
                joints[k], a))
        slope.append(a)
        offset.append(float(wrap(b)))
        slips.append(s.tolist())
        half.append(0.0 if h is None else float(h))
        slop.append(float(2 * abs(np.degrees(h))) if h is not None
                    else float(np.percentile(s, 90) - np.percentile(s, 10)))
    ch = Chain(joints, markers, base, pivots, centres, slope, offset, ranges)
    ch.info = {"pivot_fit_cm": fit_cm, "slop_deg": slop, "slip_deg": slips, "poses": len(rows),
               "half_slop_rad": half}
    return ch


def fit_pivot(markers, rows, k):
    """Link k turning about one point fixed on link k-1 (the table for k = 0): linear least
    squares on the markers' poses alone, no encoders. Returns (pivot in the parent frame,
    pivot in link k's frame, rms cm, rows used, link k's angle in each)."""
    parent = None if k == 0 else markers[k - 1]
    use = [i for i, r in enumerate(rows) if markers[k] in r[1] and (parent is None or parent in r[1])]
    if len(use) < 3:
        raise ValueError("its markers were seen in only {} poses".format(len(use)))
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
        raise ValueError("turned under 20 deg while learning: cannot find its pivot")
    # pivot: fixed in the parent frame (p) and in the child frame (c): t_i + R(phi_i) c = p
    A = np.vstack([np.c_[np.eye(2), -rot(a)] for a in phi])
    sol, *_ = np.linalg.lstsq(A, t.ravel(), rcond=None)
    res = (A @ sol - t.ravel()).reshape(-1, 2)
    return sol[:2], sol[2:], float(np.sqrt((res ** 2).sum(1).mean())), use, phi


def fit_encoder(e, d, phi):
    """Link angle phi against one motor's encoder e (deg), d = which way that motor last
    turned. Returns (slope, offset, half dead band or None, rms deg, slip deg per pose)."""
    order = np.argsort(e, kind="stable")
    qa = np.empty_like(phi)
    qa[order] = np.unwrap(wrap(phi[order]))
    if len(set(d)) > 1:      # both directions seen: angle = a*enc + b - h*direction
        M = np.c_[e * DEG, np.ones_like(e), -d]
        (a, b, h), *_ = np.linalg.lstsq(M, qa, rcond=None)
        rms = float(np.degrees(np.sqrt(np.mean((M @ [a, b, h] - qa) ** 2))))
    else:
        (a, b), h = np.polyfit(e * DEG, qa, 1), None
        rms = float(np.degrees(np.sqrt(np.mean((a * e * DEG + b - qa) ** 2))))
    s = np.degrees(wrap(qa - (a * e * DEG + b)))     # where the link sat vs the encoder model
    return a, b, h, rms, s


def own_sweep(enc, k, home_deg=4.0):
    """The rows of joint k's own sweep: the longest run, one after another, with every
    other motor at home (learn_arm sweeps each joint alone, the others at 0)."""
    n = enc.shape[1]
    alone = [all(abs(enc[i, j]) <= home_deg for j in range(n) if j != k) for i in range(len(enc))]
    best, run = [], []
    for i, ok in enumerate(alone):
        if ok:
            run.append(i)
        else:
            run = []
        if len(run) > len(best) or (len(run) == len(best) and run and
                                     np.ptp(enc[run, k]) > np.ptp(enc[best, k])):
            best = list(run)
    return best if len(best) >= 2 and np.ptp(enc[best, k]) >= 10 else []


def play(e, a, b, H, q0=None):
    """Link angle along a sequence of motor positions e (deg) with a dead band: the link
    stays put until the motor (mid-band angle a*e*DEG + b) comes within H of it, then is
    pushed along, trailing by H. q0: where the link starts (else mid-band)."""
    out, q = [], None if q0 is None else float(q0)
    for v in e:
        mid = a * v * DEG + b
        q = mid if q is None else min(max(q, mid - H), mid + H)
        out.append(q)
    return np.array(out)


def fit_play(e, phi):
    """Gearing a, offset b and half dead band H (rad) from one joint's sweep, in order;
    phi: the link angle seen at each pose (None: not seen). The band is followed pose by
    pose: right after a turn-round the link has not moved yet (a straight line through
    those poses takes most of the band for gearing). Of bands fitting about as well, the
    narrowest. Returns (a, b, H, rms deg)."""
    from scipy.optimize import least_squares
    e = np.asarray(e, float)
    ok = np.array([p is not None for p in phi])
    ph = np.unwrap(np.array([p for p in phi if p is not None], float))
    a0, b0 = np.polyfit(e[ok] * DEG, ph, 1)
    q0 = ph[0] if ok[0] else None
    fits = []
    for Hd in np.arange(0.0, 30.01, 0.25):
        H = Hd * DEG
        r = least_squares(lambda p: play(e, p[0], p[1], H, q0)[ok] - ph, [a0, b0])
        fits.append((float(np.sqrt(np.mean(r.fun ** 2))), H, r.x))
    best = min(f[0] for f in fits)
    rms, H, (a, b) = next(f for f in fits if f[0] <= best + 0.2 * DEG)
    return float(a), float(b), float(H), float(np.degrees(rms))


def learn_best(joints, markers, rows, ranges):
    """learn(), but first CHECK the order discovery gave, from the learning poses themselves:
      - which marker is on which link: try every order; in the right one each link turns
        about ONE point on the link before it (Dec 10's wrong order: 6.6 cm off; right: 0.3)
      - which motor drives which link: the one whose encoder explains that link's angle.
    Returns (chain, what changed or "")."""
    import itertools
    n = len(joints)
    tries = []
    for perm in itertools.permutations(range(n)):
        m = [markers[i] for i in perm]
        try:
            fits = [fit_pivot(m, rows, k) for k in range(n)]
        except ValueError:
            continue
        tries.append((float(np.sqrt(np.mean([f[2] ** 2 for f in fits]))), m, fits))
    if not tries:
        return learn(joints, markers, rows, ranges), ""     # raises with the reason
    _, m, fits = min(tries, key=lambda t: t[0])
    enc = np.array([r[0] for r in rows], float)
    dirs = np.array([r[2] if len(r) > 2 else [0] * n for r in rows], float)
    cost = np.full((n, n), np.inf)          # cost[link, motor]: deg the encoder misses by
    for k, (_, _, _, use, phi) in enumerate(fits):
        for j in range(n):
            e = enc[use, j]
            if np.ptp(e) >= 10:
                cost[k, j] = fit_encoder(e, dirs[use, j], phi)[3]
    perm = min(itertools.permutations(range(n)), key=lambda p: sum(cost[k, j] for k, j in enumerate(p)))
    if not np.isfinite(sum(cost[k, j] for k, j in enumerate(perm))):
        return learn(joints, markers, rows, ranges), ""
    J = [joints[j] for j in perm]
    rows2 = [([r[0][j] for j in perm], r[1], [r[2][j] for j in perm] if len(r) > 2 else [0] * n) for r in rows]
    model = learn(J, m, rows2, [ranges[j] for j in perm])
    changed = ""
    if J != list(joints) or m != list(markers):
        changed = "corrected the order from the learning poses: joints {} -> {}, markers {} -> {}".format(
            list(joints), J, list(markers), m)
    return model, changed
