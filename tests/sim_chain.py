"""Fake-arm check of lab/chain_pick_place.py: the SAME code must work out and run arms with
2 and 3 joints, nothing told to it but the gripper's port.

Each fake arm has: ports in a shuffled order, one motor turning its joint backwards, one
geared joint, a dead band (slop) between motor and link, hard stops, link markers with odd
ids at odd angles on their links, and a spare motor that moves no marker.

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

    def __init__(self, spec, spare, base=(25.0, 20.0), tool=(6.0, 1.5), rng=None):
        self.spec, self.base, self.tool = spec, np.array(base), np.array(tool)
        self.ports = [j["port"] for j in spec] + spare
        self.motor = {p: 0.0 for p in self.ports}
        self.link = {j["port"]: 0.0 for j in spec}      # motor angle the link "feels"
        self.rng = rng or np.random.default_rng(0)

    def drive(self, port, new):
        j = next((j for j in self.spec if j["port"] == port), None)
        if j is not None:
            new = min(max(new, j["lim"][0]), j["lim"][1])
        self.motor[port] = new
        if j is not None:
            h = j["slop"] / 2
            self.link[port] = min(max(self.link[port], new - h), new + h)
        return new

    def frames(self):
        """(pivot, heading) of each link, and each marker's pose."""
        th, pivot, out = 0.0, self.base.copy(), []
        for k, j in enumerate(self.spec):
            # q measured from the link's own x axis: off absorbs the marker rotation choice
            th += j["slope"] * self.link[j["port"]] * D + j["off"]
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


class FakeBrick:
    def __init__(self, arm):
        self.arm = arm
        self.pending = {}

    def scan(self):
        return {p: "lego-ev3-l-motor" for p in self.arm.ports}

    def positions(self, ports=None):
        return {p: int(round(self.arm.motor[p])) for p in (ports or self.arm.ports)}

    def move_to(self, port, pos, dps=90):
        self.pending[port] = float(round(pos))

    def move(self, port, deg, dps=90):
        self.pending[port] = self.arm.motor[port] + deg

    def wait(self, ports=None, timeout=10, stall_s=None):
        stalled = []
        for p, t in self.pending.items():
            if self.arm.drive(p, t) != t:
                stalled.append(p)
        self.pending = {}
        return {"stalled": stalled, "timed_out": False, "finished_at": {p: 0.0 for p in (ports or [])}, "trace": []}

    def stop(self):
        self.pending = {}

    def coast(self):
        pass

    def reset(self, ports):
        for p in ports:
            self.arm.motor[p] = 0.0
            if p in self.arm.link:
                self.arm.link[p] = 0.0


class FakeCam:
    def __init__(self, arm, rng, xy=0.1, deg=0.4):
        self.arm, self.rng, self.xy, self.deg = arm, rng, xy, deg

    def look_poses(self, n=8, heights=None):
        out = {i: np.array([x, y, 0.0]) for i, (x, y) in enumerate([(0, 0), (75, 0), (0, 58.5), (75, 58.5)])}
        for i, p in self.arm.poses().items():
            out[i] = p + np.r_[self.rng.normal(0, self.xy, 2), self.rng.normal(0, self.deg * D)]
        return out

    def show(self, *a, **k):
        pass


ARMS = {
    "2 joints (today's arm, ports D / B, plus a spare motor A)": (
        [dict(port="D", slope=1.0, off=0.2, L=16.0, marker_id=11, marker_xy=(12, -6), marker_rot=0.7,
              lim=(-40, 65), slop=17),
         dict(port="B", slope=1.0, off=-0.1, L=18.0, marker_id=10, marker_xy=(15, 1), marker_rot=-2.0,
              lim=(-5, 155), slop=19)], ["A"]),
    "3 joints (new wrist on A, reversed; elbow geared 1:2)": (
        [dict(port="D", slope=1.0, off=0.2, L=16.0, marker_id=11, marker_xy=(12, -6), marker_rot=0.7,
              lim=(-40, 65), slop=12),
         dict(port="B", slope=0.5, off=-0.1, L=14.0, marker_id=13, marker_xy=(8, 2), marker_rot=1.1,
              lim=(-200, 280), slop=8),
         dict(port="A", slope=-1.0, off=0.3, L=8.0, marker_id=10, marker_xy=(5, 0), marker_rot=3.0,
              lim=(-100, 100), slop=10)], []),
}


def run(name, spec, spare, seed=0, n_targets=20):
    rng = np.random.default_rng(seed)
    arm = FakeArm(spec, spare, rng=rng)
    brick, cam = FakeBrick(arm), FakeCam(arm, rng)
    ports = sorted(arm.ports)
    time.sleep = lambda s: None
    with contextlib.redirect_stdout(io.StringIO()):
        joints, markers, still = cp.discover_arm(brick, cam, ports, 30, 35, {0, 1, 2, 3, 30, 31})
        ranges = cp.measure_ranges(brick, joints, {})
        model, rows = cp.learn_arm(brick, cam, joints, markers, ranges, 30)
    want = [j["port"] for j in spec]
    assert joints == want, "found joints {} want {}".format(joints, want)
    assert markers == [j["marker_id"] for j in spec], markers
    assert still == spare, still
    # teach: grab point = where it really is at some pose
    cp.move_enc(brick, joints, [r[0] * 0.3 + r[1] * 0.7 for r in ranges], 30)
    model.tool = cp.ch.to_local(cam.look_poses()[markers[-1]], arm.grab())
    print(name)
    print("   found joints {} with markers {}{}".format(joints, markers, ", spare motor {} ignored".format(still) if still else ""))
    print("   " + model.describe().replace("\n", "\n   "))
    print("   pivot fit {} cm, slop {} deg (true {})".format(
        " / ".join("{:.2f}".format(v) for v in model.info["pivot_fit_cm"]),
        " / ".join("{:.0f}".format(v) for v in model.info["slop_deg"]),
        " / ".join(str(j["slop"]) for j in spec)))
    for label, corr in (("open loop", 0), ("camera-corrected", cp.CORRECTIONS)):
        old = cp.CORRECTIONS
        cp.CORRECTIONS = corr
        errs, refused = [], 0
        g = np.random.default_rng(seed + 1)
        for _ in range(n_targets):
            e = [g.uniform(lo + 5, hi - 5) for lo, hi in ranges]
            tgt = model.grab(model.q_from_enc(e))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    cp.go(brick, cam, model, tgt, 30, "t")
            except cp.rt.Stop:
                refused += 1
                continue
            errs.append(float(np.hypot(*(arm.grab() - tgt))))
        cp.CORRECTIONS = old
        errs = np.array(errs)
        print("   {:17s} median {:4.1f} cm, 90% {:4.1f}, worst {:4.1f}{}".format(
            label, np.median(errs), np.percentile(errs, 90), errs.max(),
            "  ({} refused)".format(refused) if refused else ""))
    assert np.median(errs) < 1.0, "camera-corrected moves should land within ~1 cm"
    assert refused <= n_targets // 5
    return model


def main():
    for name, (spec, spare) in ARMS.items():
        run(name, spec, spare)
    print("ok")


if __name__ == "__main__":
    main()
