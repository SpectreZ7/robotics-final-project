"""Fake-arm check of camera_pick_place's learning and camera-corrected moves.

The fake arm has what the Dec 4 data showed: a dead band between each motor and its link
(shoulder ~17 deg, elbow ~19 deg), and the elbow motor dragging link 1 around inside the
shoulder's dead band. The fake camera sees markers 11 and 10 with ~1.5 mm noise.

    python tests/sim_pick_place.py

Prints where the grab point really ends up (cm from the target) for open-loop moves and for
camera-corrected ones, with and without the dead-band allowance.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))
import camera_pick_place as cpp  # noqa: E402
import robot_test as rt  # noqa: E402

D = math.pi / 180
# true body (close to what the camera found on Dec 4)
X0, Y0, L1, L2, PHI1, PHI2 = 23.9, 20.7, 16.0, 18.3, -0.3, 0.2
R11, B11 = 16.8, -0.45
TOOL = np.array([24.0, 4.0])
SLOP = [17.0, 19.0]          # dead band, deg (full width)
DRAG = 0.12                  # link-1 push per elbow motor degree (inside its dead band)


class FakeArm:
    def __init__(self, rng):
        self.rng = rng
        self.motor = np.zeros(2)
        self.link = np.zeros(2)          # link angles in "encoder degrees"

    def drive(self, j, new):
        old = self.motor[j]
        self.motor[j] = new
        h = SLOP[j] / 2
        self.link[j] = min(max(self.link[j], new - h), new + h)   # pushed along at the band's edge
        if j == 1:   # elbow motion drags link 1 inside the shoulder's band
            h1 = SLOP[0] / 2
            pushed = self.link[0] - DRAG * (new - old)
            self.link[0] = min(max(pushed, self.motor[0] - h1), self.motor[0] + h1)

    def markers(self):
        a1 = self.link[0] * D + PHI1
        a2 = a1 + self.link[1] * D + PHI2
        base = np.array([X0, Y0])
        joint = base + L1 * np.array([math.cos(a1), math.sin(a1)])
        m11 = base + R11 * np.array([math.cos(a1 + B11), math.sin(a1 + B11)])
        tip = joint + L2 * np.array([math.cos(a2), math.sin(a2)])
        c, s = math.cos(a2), math.sin(a2)
        grab = joint + np.array([[c, -s], [s, c]]) @ TOOL
        return m11, tip, grab


class FakeBrick:
    def __init__(self, arm, joints):
        self.arm, self.joints = arm, joints

    def positions(self, ports=None):
        return {p: int(round(self.arm.motor[i])) for i, p in enumerate(self.joints)}

    def move_to(self, port, pos, dps=90):
        self.arm.drive(self.joints.index(port), float(round(pos)))

    def wait(self, ports=None, timeout=10, stall_s=None):
        return {"stalled": [], "timed_out": False, "finished_at": {p: 0.0 for p in ports}}

    def stop(self):
        pass


class FakeCam:
    def __init__(self, arm, rng, noise=0.15):
        self.arm, self.rng, self.noise = arm, rng, noise
        self.planes = None
        self.held = None        # object held off the grab point by this much (cm), marker 30

    def look(self, n=8, heights=None):
        m11, tip, grab = self.arm.markers()
        out = {11: m11 + self.rng.normal(0, self.noise, 2), 10: tip + self.rng.normal(0, self.noise, 2)}
        if self.held is not None:
            out[30] = grab + self.held + self.rng.normal(0, self.noise, 2)
        return out

    def show(self, *a, **k):
        pass


def trial(comp, corrections, seed=1, n=25, held=None, teach=False):
    rng = np.random.default_rng(seed)
    arm = FakeArm(rng)
    joints = ["D", "C"]
    brick, cam = FakeBrick(arm, joints), FakeCam(arm, rng)
    ranges = [(-35.0, 59.0), (0.0, 150.0)]
    cpp.time.sleep = lambda s: None
    cpp.LAST_DIR[:] = [0, 0]
    cpp.SLOP_COMP = comp
    cpp.CORRECTIONS = corrections
    rt.print = cpp.print = lambda *a, **k: None
    model, _, _ = cpp.learn_body(brick, cam, joints, ranges, 30)
    if teach:   # jaws around an object at a pose: grab point from the seen markers
        cpp.move(brick, joints, [10, 90], 30)
        seen = cam.look()
        model.teach_tool_seen(seen[11], seen[10], arm.markers()[2])
    else:
        model.tool_uv = TOOL.copy()
    cam.held = held
    errs = []
    for _ in range(n):
        while True:
            tgt = model.points(rng.uniform([r[0] + 5 for r in ranges], [r[1] - 5 for r in ranges]))["grab"]
            if model.reach(tgt, ranges)[0] is not None:
                break
        cpp.go(brick, cam, model, joints, tgt, ranges, 30, "t", carrying=None if held is None else 30)
        put = arm.markers()[2] + (0 if held is None else held)   # the grab point, or the held object
        errs.append(float(np.hypot(*(put - tgt))))
    return model, np.array(errs)


def main():
    model, _ = trial(0.7, 4)
    i = model.info
    print("learned: " + model.describe())
    print("  shape fit {:.2f} cm, slop seen {:.0f} / {:.0f} deg (true {:.0f} / {:.0f})".format(
        i["geometry_rms_cm"], *i["slop_deg"], *SLOP))
    print("  true: shoulder ({}, {}), L1 {}, L2 {}".format(X0, Y0, L1, L2))
    print("where the grab point really ends up, cm from the target (25 random targets):")
    for label, comp, corr in (("open loop (no camera check)", 0.0, 0),
                              ("camera corrections, no dead-band allowance", 0.0, 4),
                              ("camera corrections + dead-band allowance 0.7", 0.7, 4)):
        _, e = trial(comp, corr)
        print("  {:46s} median {:4.1f}  90% {:4.1f}  worst {:4.1f}".format(
            label, np.median(e), np.percentile(e, 90), e.max()))
    m, e = trial(0.0, 4, teach=True)
    print("  grab point taught by jogging: ({:.1f}, {:.1f}), true ({:.1f}, {:.1f}); moves land median {:.1f} cm".format(
        *m.tool_uv, *TOOL, np.median(e)))
    assert np.hypot(*(m.tool_uv - TOOL)) < 1.0 and np.median(e) < 1.2
    _, e = trial(0.0, 4, held=np.array([2.0, -1.5]))
    print("  carrying an object held 2.5 cm off the grab point: object lands median {:.1f} cm, worst {:.1f}".format(
        np.median(e), e.max()))
    assert np.median(e) < 1.2, "the object itself should land within ~1 cm"
    print("ok")


if __name__ == "__main__":
    main()
