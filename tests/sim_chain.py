"""Fake-arm check of lab/chain_pick_place.py: the SAME code must work out and run arms with
2 and 3 joints, nothing told to it but the gripper's port.

Each fake arm has: ports in a shuffled order, one motor turning its joint backwards, one
geared joint, a dead band (slop) between motor and link, hard stops, link markers with odd
ids at odd angles on their links, and a spare motor that moves no marker. And what went
wrong on the real 3-joint arm Dec 10: a joint shoves the link BEFORE it round within that
link's slop, link markers drop out of sight, and moves stall half way (stick-slip).

    python tests/sim_chain.py
"""
import contextlib
import io
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))
import chain_pick_place as cp  # noqa: E402

D = math.pi / 180


def R(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


class FakeArm:
    """spec: list of joints, shoulder first: dict(port, slope, off, L, marker_id,
    marker_xy, marker_rot, lim (motor deg), slop (deg))."""

    def __init__(self, spec, spare, base=(25.0, 20.0), tool=(6.0, 1.5), rng=None, react=0.0):
        self.spec, self.base, self.tool = spec, np.array(base), np.array(tool)
        self.react = react      # share of a joint's turn that kicks the link before it back
        self.ports = [j["port"] for j in spec] + spare
        self.motor = {p: 0.0 for p in self.ports}
        self.link = {j["port"]: 0.0 for j in spec}      # motor angle the link "feels"
        self.zero = {p: 0.0 for p in self.ports}         # where the encoder was last reset
        self.rng = rng or np.random.default_rng(0)

    def drive(self, port, new):
        k = next((k for k, j in enumerate(self.spec) if j["port"] == port), None)
        j = None if k is None else self.spec[k]
        if j is not None:
            # the LINK hits its stop (lim, where the link is, in motor deg); the motor gets
            # its half band further, pushing it there, and stalls
            z, h = self.zero[port], j["slop"] / 2
            new = min(max(new, j["lim"][0] - z - h), j["lim"][1] - z + h)
        delta = new - self.motor[port]
        self.motor[port] = new
        if j is not None:
            self.link[port] = self._stop(k, min(max(self.link[port], new - h), new + h))
            if k >= 1 and self.react:
                pj = self.spec[k - 1]
                pp, hp = pj["port"], pj["slop"] / 2
                kick = self.react * delta * j["slope"] / pj["slope"]
                self.link[pp] = self._stop(k - 1, min(max(self.link[pp] - kick, self.motor[pp] - hp),
                                                      self.motor[pp] + hp))
        return new

    def _stop(self, k, link):
        j = self.spec[k]
        z = self.zero[j["port"]]
        return min(max(link, j["lim"][0] - z), j["lim"][1] - z)

    def frames(self):
        """(pivot, heading) of each link, and each marker's pose."""
        th, pivot, out = 0.0, self.base.copy(), []
        for k, j in enumerate(self.spec):
            # q measured from the link's own x axis: off absorbs the marker rotation choice
            th += j["slope"] * (self.link[j["port"]] + self.zero[j["port"]]) * D + j["off"]
            out.append((pivot.copy(), th))
            pivot = pivot + j["L"] * np.array([math.cos(th), math.sin(th)])
        return out

    def poses(self):
        out = {}
        for (pv, th), j in zip(self.frames(), self.spec):
            p = pv + R(th) @ np.array(j["marker_xy"])
            out[j["marker_id"]] = np.array([p[0], p[1], th + j["marker_rot"]])
        return out

    def grab(self):
        pv, th = self.frames()[-1]
        return pv + R(th) @ (np.array([self.spec[-1]["L"], 0.0]) + self.tool)


class ChainArm(FakeArm):
    """A fake arm shaped like a LEARNED arm (a ch.Chain: a real arm's own model of itself,
    e.g. tests/fixtures/dec17), with the play it really has, not what its learning found.
    play_deg: each joint's whole dead band, motor deg. react: share of a joint's turn that
    kicks the link before it round (the elbow's motor rides on the shoulder's link). off_deg:
    how far each link's true zero is from the model's (no model is perfect)."""

    def __init__(self, chain, play_deg, rng=None, react=0.0, off_deg=None):
        spec = [dict(port=p, slope=float(s), slop=float(b), lim=tuple(map(float, r)), marker_id=int(m))
                for p, s, b, r, m in zip(chain.joints, chain.slope, play_deg, chain.ranges, chain.markers)]
        super().__init__(spec, [], base=tuple(chain.base), rng=rng, react=react)
        self.chain = chain
        self.off = np.radians(np.zeros(chain.n) if off_deg is None else np.asarray(off_deg, float))

    def q(self):
        return np.array([j["slope"] * (self.link[j["port"]] + self.zero[j["port"]]) * D
                         for j in self.spec]) + self.chain.offset + self.off

    def frames(self):
        q = self.q()
        return [(np.asarray(pv, float), float(p[2]))
                for pv, p in zip(self.chain.pivots_world(q), self.chain.link_poses(q))]

    def poses(self):
        return {int(m): np.asarray(p, float) for m, p in zip(self.chain.markers, self.chain.link_poses(self.q()))}

    def grab(self):
        return np.asarray(self.chain.grab(self.q()), float)


class FakeBrick:
    def __init__(self, arm, stick=0.0, rng=None):
        self.arm, self.stick = arm, stick     # stick: chance a move stalls part way
        self.rng = rng or np.random.default_rng(1)
        self.pending = {}
        self.moves = None         # a list: record (links before, links after) of every move

    def scan(self):
        return {p: "lego-ev3-l-motor" for p in self.arm.ports}

    def positions(self, ports=None):
        return {p: int(round(self.arm.motor[p])) for p in (ports or self.arm.ports)}

    def move_to(self, port, pos, dps=90):
        self.pending[port] = float(round(pos))

    def move(self, port, deg, dps=90):
        self.pending[port] = self.arm.motor[port] + deg

    def wait(self, ports=None, timeout=10, stall_s=None):
        before = dict(self.arm.link)
        stalled = []
        for p, t in self.pending.items():
            now = self.arm.motor[p]
            if abs(t - now) > 8 and self.rng.random() < self.stick:
                self.arm.drive(p, now + self.rng.uniform(0.3, 0.9) * (t - now))
                stalled.append(p)
            elif self.arm.drive(p, t) != t:
                stalled.append(p)
        self.pending = {}
        if self.moves is not None:
            self.moves.append((before, dict(self.arm.link)))
        return {"stalled": stalled, "timed_out": False, "finished_at": {p: 0.0 for p in (ports or [])}, "trace": []}

    def stop(self):
        self.pending = {}

    def coast(self):
        pass

    def reset(self, ports):
        for p in ports:       # the arm stays where it is; only the counts start again
            if p in self.arm.link:
                self.arm.link[p] -= self.arm.motor[p]
            self.arm.zero[p] += self.arm.motor[p]
            self.arm.motor[p] = 0.0


class FakeCam:
    def __init__(self, arm, rng, xy=0.1, deg=0.4, hide=0.0):
        self.arm, self.rng, self.xy, self.deg = arm, rng, xy, deg
        self.hide = hide      # chance a link marker (not the last) is not seen in a look
        self.extra = {}       # other markers on the table: {id: pose}

    def look_poses(self, n=8, heights=None):
        out = {i: np.array([x, y, 0.0]) for i, (x, y) in enumerate([(0, 0), (75, 0), (0, 58.5), (75, 58.5)])}
        last = self.arm.spec[-1]["marker_id"]
        for i, p in self.arm.poses().items():
            if i != last and self.rng.random() < self.hide:
                continue
            out[i] = p + np.r_[self.rng.normal(0, self.xy, 2), self.rng.normal(0, self.deg * D)]
        for i, p in self.extra.items():
            out[i] = np.asarray(p, float) + np.r_[self.rng.normal(0, self.xy, 2), self.rng.normal(0, self.deg * D)]
        return out

    def show(self, *a, **k):
        pass


ARMS = {
    "2 joints (today's arm, ports D / B, plus a spare motor A)": (
        [dict(port="D", slope=1.0, off=0.2, L=16.0, marker_id=11, marker_xy=(12, -6), marker_rot=0.7,
              lim=(-40, 65), slop=17),
         dict(port="B", slope=1.0, off=-0.1, L=18.0, marker_id=10, marker_xy=(15, 1), marker_rot=-2.0,
              lim=(-5, 155), slop=19)], ["A"], {}),
    "3 joints (new wrist on A, reversed; elbow geared 1:2)": (
        [dict(port="D", slope=1.0, off=0.2, L=16.0, marker_id=11, marker_xy=(12, -6), marker_rot=0.7,
              lim=(-40, 65), slop=12),
         dict(port="B", slope=0.5, off=-0.1, L=14.0, marker_id=13, marker_xy=(8, 2), marker_rot=1.1,
              lim=(-200, 280), slop=8),
         dict(port="A", slope=-1.0, off=0.3, L=8.0, marker_id=10, marker_xy=(5, 0), marker_rot=3.0,
              lim=(-100, 100), slop=10)], [], {}),
    # Dec 10's arm: shoulder D, NEW middle joint A, last B; marker 11 sits near A's pivot.
    # The middle joint kicks the shoulder's link round, marker 11 drops out, moves stick.
    "3 joints like Dec 10 (D / A / B, kick-back, hidden markers, stick-slip)": (
        [dict(port="D", slope=1.0, off=0.3, L=13.4, marker_id=30, marker_xy=(11, 1), marker_rot=0.2,
              lim=(-81, 55), slop=18),
         dict(port="A", slope=1.0, off=0.9, L=13.2, marker_id=11, marker_xy=(3, 0), marker_rot=1.2,
              lim=(-90, 150), slop=14),
         dict(port="B", slope=1.0, off=-0.6, L=13.9, marker_id=10, marker_xy=(8, 0), marker_rot=-0.4,
              lim=(-84, 152), slop=14)], [],
        dict(react=0.35, hide=0.2, stick=0.15, base=(9.0, 32.0))),
    # Dec 11's arm as learned from its own sweeps: shoulder B with a 20 deg dead band (wider
    # than one learning step), elbow C 11, wrist D 5; the elbow swings the shoulder round
    # through its band (27 deg in the real learning sweep, the shoulder's motor still).
    "3 joints like Dec 11 (B / C / D, 20 deg shoulder band, kick-back)": (
        [dict(port="B", slope=1.0, off=-1.0, L=19.1, marker_id=30, marker_xy=(10, 1), marker_rot=0.3,
              lim=(-42, 64), slop=20),
         dict(port="C", slope=1.0, off=1.8, L=12.7, marker_id=11, marker_xy=(4, 0), marker_rot=-0.8,
              lim=(-122, 93), slop=11),
         dict(port="D", slope=1.0, off=-0.5, L=15.0, marker_id=10, marker_xy=(8, 0), marker_rot=0.5,
              lim=(-151, 100), slop=5)], [],
        dict(react=0.3, hide=0.1, stick=0.1, base=(18.5, 27.6))),
}


def check_discover_dec10():
    """Dec 10's real wiggle: A turned 11 and 10 and kicked 30 round; D turned 30 and 10 but
    11 was hidden. Counting moved markers put A first; the right order is D, A, B."""
    turned_by = {"A": {10: 38.0, 11: 33.0, 30: 11.0},
                 "D": {10: 19.0, 30: 19.0, 11: None},
                 "B": {10: 30.0, 11: 4.0, 30: 1.0}}
    joints, markers, still, note = cp.ch.discover(turned_by)
    assert joints == ["D", "A", "B"] and markers == [30, 11, 10], (joints, markers, note)
    print("Dec 10 wiggle -> joints {} markers {} {}".format(joints, markers, note))


def check_learn_dec10():
    """Dec 10's real learning poses, in the wrong order discovery gave: learn_best puts it right."""
    import json
    f = ROOT / "data" / "chain_pick_place_20261210_194917.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    rows = [(r[0], {int(k): np.array(v) for k, v in r[1].items()}, r[2]) for r in d["learn"]["rows"]]
    model, changed = cp.ch.learn_best(["A", "D", "B"], [11, 30, 10], rows, [(-30, 151), (-81, 55), (-74, 152)])
    assert model.joints == ["D", "A", "B"] and model.markers == [30, 11, 10], changed
    assert max(model.info["pivot_fit_cm"]) < 0.6, model.info["pivot_fit_cm"]
    print("Dec 10 poses -> {}; pivot fit {} cm".format(
        changed, " / ".join("{:.2f}".format(v) for v in model.info["pivot_fit_cm"])))


def accuracy(brick, arm, cam, model, ranges, seed, n_targets, label, corrections):
    old = cp.CORRECTIONS
    cp.CORRECTIONS = corrections
    errs, refused = [], 0
    g = np.random.default_rng(seed + 1)
    lo, hi = model.q_bounds()
    for _ in range(n_targets):
        tgt = model.grab(g.uniform(lo + 3 * D, hi - 3 * D))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cp.go(brick, cam, model, tgt, 30, "t")
        except cp.rt.Stop:
            refused += 1
            continue
        errs.append(float(np.hypot(*(arm.grab() - tgt))))
    cp.CORRECTIONS = old
    errs = np.array(errs)
    print("   {:22s} median {:4.1f} cm, 90% {:4.1f}, worst {:4.1f}{}".format(
        label, np.median(errs), np.percentile(errs, 90), errs.max(),
        "  ({} refused)".format(refused) if refused else ""))
    return errs, refused


def run(name, spec, spare, opts, seed=0, n_targets=20):
    rng = np.random.default_rng(seed)
    arm = FakeArm(spec, spare, rng=rng, react=opts.get("react", 0.0), base=opts.get("base", (25.0, 20.0)))
    brick = FakeBrick(arm, stick=opts.get("stick", 0.0), rng=np.random.default_rng(seed + 7))
    cam = FakeCam(arm, rng, hide=opts.get("hide", 0.0))
    ports = sorted(arm.ports)
    time.sleep = lambda s: None
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        joints, markers, still, note = cp.discover_arm(brick, cam, ports, 30, 35, {0, 1, 2, 3, 31, 12})
        ranges = cp.measure_ranges(brick, joints, {})
        model, rows = cp.learn_arm(brick, cam, joints, markers, ranges, 30)
    want = [j["port"] for j in spec]
    assert model.joints == want, "found joints {} want {}\n{}".format(model.joints, want, log.getvalue())
    assert model.markers == [j["marker_id"] for j in spec], model.markers
    assert still == spare, still
    ranges = model.ranges
    model.last_dir = cp.LAST_DIR          # as main() does: the play is learned from what is seen
    # teach: grab point = where it really is at some pose
    brick.stick, cam.hide = 0.0, 0.0
    cp.move_enc(brick, model.joints, [r[0] * 0.3 + r[1] * 0.7 for r in ranges], 30)
    model.tool = cp.ch.to_local(cam.look_poses()[model.markers[-1]], arm.grab())
    brick.stick, cam.hide = opts.get("stick", 0.0), opts.get("hide", 0.0)
    print(name)
    print("   discovery: joints {} markers {}{}{}".format(joints, markers,
          ", spare motor {} ignored".format(still) if still else "", "; " + note if note else ""))
    if model.info.get("order_corrected"):
        print("   learning: " + model.info["order_corrected"])
    print("   " + model.describe().replace("\n", "\n   "))
    print("   ranges (true {}): {}".format(" ".join("{}..{}".format(*j["lim"]) for j in spec),
          " ".join("{:+.0f}..{:+.0f}".format(*r) for r in ranges)))
    print("   pivot fit {} cm, slop {} deg (true {})".format(
        " / ".join("{:.2f}".format(v) for v in model.info["pivot_fit_cm"]),
        " / ".join("{:.0f}".format(v) for v in model.info["slop_deg"]),
        " / ".join(str(j["slop"]) for j in spec)))
    accuracy(brick, arm, cam, model, ranges, seed, n_targets, "open loop", 0)
    errs, refused = accuracy(brick, arm, cam, model, ranges, seed, n_targets, "camera-corrected", cp.CORRECTIONS)
    assert np.median(errs) < 1.0, "camera-corrected moves should land within ~1 cm"
    assert refused <= n_targets // 5
    # Something in the way after learning: the shoulder cannot get past the middle of its
    # range any more. The arm should get stuck, learn it, and plan round it.
    lo, hi = spec[0]["lim"]
    spec[0]["lim"] = (lo, (lo + hi) / 2)
    zero0 = [arm.zero[p] for p in model.joints]
    errs, refused = accuracy(brick, arm, cam, model, ranges, seed + 5, n_targets, "shoulder blocked half way", cp.CORRECTIONS)
    print("      (stops learned this run: {})".format(model.stops))
    spec[0]["lim"] = (lo, hi)
    model.stops = [[None, None] for _ in model.joints]
    # Re-homed by hand in a slightly different home pose: re-zero from one look, no relearning.
    brick.stick, cam.hide = 0.0, 0.0
    g = np.random.default_rng(seed + 3)
    cp.move_enc(brick, model.joints, [model.enc_from_q(model.offset)[0] * 0 + g.uniform(-8, 8)
                                      for _ in model.joints], 30)
    brick.reset(arm.ports)
    with contextlib.redirect_stdout(io.StringIO()):
        shift = cp.rezero_arm(brick, cam, model, 30)
    true = [-arm.zero[p] + z0 for p, z0 in zip(model.joints, zero0)]
    print("   re-homed {} motor deg away; re-zero shifted the ranges {} (it also fixes the learned zero's own error)".format(
        " / ".join("{:+.0f}".format(t) for t in true), " / ".join("{:+.0f}".format(v) for v in shift)))
    brick.stick, cam.hide = opts.get("stick", 0.0), opts.get("hide", 0.0)
    errs, refused = accuracy(brick, arm, cam, model, model.ranges, seed + 9, n_targets, "after re-homing", cp.CORRECTIONS)
    assert np.median(errs) < 1.0, "re-zeroed arm should still land within ~1 cm"
    # Is it still my body? Same arm: small. A link made 3 cm longer: caught.
    brick.stick, cam.hide = 0.0, 0.0
    same = model.body_error(cam.look_poses())
    spec[0]["L"] += 3.0
    changed = model.body_error(cam.look_poses())
    spec[0]["L"] -= 3.0
    print("   body check: same arm {:.2f} cm, link 1 made 3 cm longer {:.2f} cm (relearn over {})".format(
        same, changed, cp.BODY_CHANGED_CM))
    assert same < cp.BODY_CHANGED_CM < changed
    obstacle_test(name, arm, brick, cam, model, seed)
    return model


def true_clearance(arm, links, wall, body):
    """The REAL arm's body (from the fake arm's own geometry, with its links where slop
    really left them) against the real wall, cm."""
    keep = dict(arm.link)
    arm.link.update(links)
    fr = arm.frames()
    grab = arm.grab()           # with the links as given too, not where they are now
    arm.link.update(keep)
    piv = [pv for pv, th in fr]
    # the body as built (Dec 17's measurements): links link_r either side to the grab point,
    # the gripper's bar across the jaws, thin jaws out to the tips
    seg = lambda a, b: float(cp.collide.seg_seg(a, b, wall.a, wall.b)) - wall.r  # noqa: E731
    u = (grab - piv[-1]) / np.linalg.norm(grab - piv[-1])
    v = np.array([-u[1], u[0]])
    pts = piv + [grab]
    d = min(seg(pts[k], pts[k + 1]) for k in range(len(pts) - 1)) - body.link_r
    bar = max(body.grip_r - body.link_r, 0.0) * v
    d = min(d, seg(grab - bar, grab + bar) - body.link_r)
    jr = cp.collide.JAW_R
    return min(d, seg(grab, grab + max(body.jaw_cm - jr, 0.0) * u) - jr)


def obstacle_test(name, arm, brick, cam, model, seed, n=12):
    """A 16.5 cm wall (markers 20, 21 on top) between the arm and each target: it must get
    there without ANY part of the real arm touching the wall, or refuse."""
    import argparse
    args = argparse.Namespace(obstacle_height=12.0, obstacle_length=16.5, obstacle_depth=4.0, obstacle_across=False)
    g = np.random.default_rng(seed + 11)
    ranges = model.ranges
    reached = refused = hits = 0
    can = can_reached = 0          # cases a fine plan says CAN be done, and how many were
    worst, errs, why = np.inf, [], []
    for _ in range(300):
        if reached + refused >= n and can >= n // 2:
            break
        cp.move_enc(brick, model.joints, [(lo + hi) / 2 + g.uniform(-0.3, 0.3) * (hi - lo) for lo, hi in ranges], 30)
        brick.stick, cam.hide = 0.0, 0.0
        start = cam.look_poses()
        g0 = model.grab_seen(start)
        q0 = model.q_from_enc(cp.encoders(brick, model.joints))
        qg = model.q_from_enc([g.uniform(lo + 5, hi - 5) for lo, hi in ranges])
        tgt = model.grab(qg)
        if np.hypot(*(tgt - g0)) < 15:
            continue
        # the wall: somewhere the straight move would sweep the arm through, any angle
        AV = cp.AVOID
        AV["body"], AV["margin"] = cp.collide.Body(model, 3.0, 3.0, 3.5), 1.5
        P = AV["body"].points(q0 + g.uniform(0.3, 0.7) * (qg - q0))[0]
        k = g.integers(0, model.n)
        mid = P[k] + g.uniform(0.3, 1.0) * ((P[k + 1] if k + 1 < model.n else P[model.n + 1]) - P[k])
        h = g.uniform(-math.pi, math.pi)
        u = np.array([math.cos(h), math.sin(h)])
        cam.extra = {20: np.r_[mid - 5.25 * u, h], 21: np.r_[mid + 5.25 * u, h]}
        known = {}
        with contextlib.redirect_stdout(io.StringIO()):
            obs = cp.update_obstacles(cam, {}, {0, 1, 2, 3, 31, 12} | set(model.markers), known, args)
        if not obs:              # put off the table: not an obstacle (update_obstacles)
            continue
        wall = obs[0]
        if true_clearance(arm, {}, wall, AV["body"]) < 2 or AV["body"].clearance(qg[None], obs)[0] < 2:
            continue
        # can it be done at all? A planar arm cannot get round a wall across its own
        # shoulder's sweep: those it must refuse (and not touch), not reach.
        # (from where the links really are -- the encoders are out by up to the slop)
        enc0 = cp.encoders(brick, model.joints)
        q_true = cp.seen_q(model, start, enc0)
        feasible = cp.collide.plan(AV["body"], obs, q_true, tgt, AV["margin"], res_deg=2.0)[0] is not None
        if not feasible and reached + refused >= n:
            continue
        brick.stick = 0.1
        brick.moves = []
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                cp.go(brick, cam, model, tgt, 30, "t")
            reached += 1
            can_reached += feasible
            errs.append(float(np.hypot(*(arm.grab() - tgt))))
        except cp.rt.Stop as e:
            refused += 1
            if feasible:
                why.append(str(e) + ("\n" + out.getvalue() if "tries" in str(e) else ""))
        can += feasible
        case_hits = 0
        for b, a in brick.moves:          # every move: along the way, as the links really went
            for t in np.linspace(0, 1, 15):
                c = true_clearance(arm, {k: b[k] + t * (a[k] - b[k]) for k in b}, wall, AV["body"])
                worst = min(worst, c)
                case_hits += c < 0
        if case_hits:
            print("      TOUCHED ({} times); what it did:\n{}".format(case_hits, out.getvalue()))
        hits += case_hits
        brick.moves = None
    cam.extra = {}
    AVOID_off = cp.AVOID
    AVOID_off["obstacles"] = []
    print("   wall in the way: reached {} (median {:.1f} cm off), refused {}; of the {} a route exists for, "
          "reached {}; real body's closest approach {:.1f} cm, touched the wall {} times".format(
              reached, float(np.median(errs)) if errs else float("nan"), refused, can, can_reached, worst, hits))
    for w in why:
        print("      refused one it could do: {}".format(w))
    assert hits == 0, "the arm touched the wall"
    # a way round right at the margin can come and go with the camera's noise: allow one
    assert can_reached >= can - max(1, can // 4), "refused too many that have a way round"


def main():
    check_discover_dec10()
    check_learn_dec10()
    for name, (spec, spare, opts) in ARMS.items():
        run(name, spec, spare, opts)
    print("ok")


if __name__ == "__main__":
    main()
