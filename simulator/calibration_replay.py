#!/usr/bin/env python3
"""Replay the arm's calibration in RViz, from the arm file and the robot's logs.

    python simulator/calibration_replay.py --start                  # start RViz, replay everything
    python simulator/calibration_replay.py --joint B --range B -50 100   # one motor, an example range
    python simulator/calibration_replay.py --no-learn --loop

What it shows (http://localhost:6080, the container's desktop):
  1. joints found   which motor drives which joint (shoulder first); the gripper is ignored
  2. each motor     the other joints locked at home, this one swept home -> low end -> high
                    end -> home, with the area its grab point covers (blue), the ends
                    labelled in motor degrees, and the range the robot MEASURED by sweeping
                    to its hard stops (orange, from data/robot_test_*.json) when the logs have it.
                    That was another run: every run zeroes the encoders wherever the arm was put
                    by hand, so its numbers line up only if the home pose was the same.
  3. learning       the poses the arm visited while learning its body, the tip marker where
                    the camera saw it (green) and where the learned body puts it (red)
The arm file (config/arm_model.json, see URDF_translator.py) gives the body and the ranges it
uses; only the logs (data/) say how it got there (URDF_translator.find_calibration).
--range PORT LO HI shows a joint with another range than the one stored (encoder degrees).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import live_scene as ls
import URDF_translator as ut

GRIPPER_FILE = ut.ROOT / "config" / "gripper.json"
RATE_HZ = 20


class Player:
    """Writes the scene RATE_HZ times a second while an animation runs."""

    def __init__(self, view, arm, speed=1.0):
        self.view, self.arm, self.speed = view, arm, speed

    def show(self, enc, text, markers):
        self.view.show(self.arm.joint_values(enc), text=text, markers=markers)

    def hold(self, enc, text, markers, seconds):
        self.show(enc, text, markers)
        time.sleep(seconds / self.speed)

    def move(self, poses, dps, text, markers_at):
        """Straight joint moves through `poses` at dps; markers_at(enc, done) -> markers."""
        done = [list(poses[0])]
        for a, b in zip(poses, poses[1:]):
            a, b = np.asarray(a, float), np.asarray(b, float)
            dur = float(np.abs(b - a).max()) / dps
            n = max(1, int(math.ceil(dur * RATE_HZ)))
            for i in range(1, n + 1):
                e = a + (b - a) * i / n
                done.append(e.tolist())
                self.show(e, text, markers_at(e, done))
                time.sleep(dur / n / self.speed)


def gripper_port():
    try:
        return json.loads(GRIPPER_FILE.read_text()).get("port")
    except (OSError, ValueError):
        return None


def arm_line(view, arm, enc, colour, width=0.5):
    p = arm.points(np.atleast_2d(enc))
    return view.line([p["base"], p["elbow"][0], p["grab"][0]], colour, width, h=2.0)


def sweep_fan(view, arm, k, lo, hi, home, colour):
    """Area the grab point covers while joint k turns lo..hi (others at `home`)."""
    es = []
    for v in np.linspace(lo, hi, 41):
        e = list(home)
        e[k] = float(v)
        es.append(e)
    p = arm.points(np.array(es))
    pivot = p["base"] if k == 0 else p["elbow"][0]
    pts = []
    for g0, g1 in zip(p["grab"][:-1], p["grab"][1:]):
        a, b, c = ([q[0], q[1], view.up(0.3)] for q in (pivot, g0, g1))
        pts += [a, b, c, a, c, b]          # both windings: RViz only lights a triangle's front
    return {"type": "triangles", "points_cm": pts, "color": colour}, p["grab"]


def joint_scene(view, arm, k, lo, hi, measured, home):
    """Markers that stay up while joint k is shown: fans, end poses, labels."""
    mk = []
    fan, grabs = sweep_fan(view, arm, k, lo, hi, home, ls.faded(ls.BLUE, 0.25))
    mk.append(fan)
    if measured:
        mlo, mhi = measured
        _, mg = sweep_fan(view, arm, k, mlo, mhi, home, ls.ORANGE)
        mk.append(view.line(mg, ls.ORANGE, 0.8, h=0.8))
        mk.append(view.label(mg[-1] + [0, 3], "other run {:+.0f}".format(mhi), ls.ORANGE, 1.6))
        mk.append(view.label(mg[0] + [0, 3], "other run {:+.0f}".format(mlo), ls.ORANGE, 1.6))
    for v, g in ((lo, grabs[0]), (hi, grabs[-1])):
        e = list(home)
        e[k] = v
        mk.append(arm_line(view, arm, e, ls.faded(ls.WHITE, 0.35)))
        mk.append(view.label(g - [0, 3], "{:+.0f}".format(v), ls.CYAN, 2.2))
    return mk


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ut.add_arm_args(ap)
    ap.add_argument("--start", action="store_true", help="(re)start RViz + the live view in the container first")
    ap.add_argument("--joint", action="append", default=[], metavar="PORT", help="only show these motors")
    ap.add_argument("--range", nargs=3, action="append", default=[], metavar=("PORT", "LO", "HI"),
                    help="show this motor with another range (encoder deg), e.g. --range B -50 100")
    ap.add_argument("--no-learn", action="store_true", help="skip the learning poses")
    ap.add_argument("--stages", default="123", help="which stages to play, e.g. 3 = only the learning poses")
    ap.add_argument("--dps", type=float, default=40, help="display speed of the sweeps, deg/s")
    ap.add_argument("--speed", type=float, default=1.0, help="play faster (2 = twice as fast)")
    ap.add_argument("--loop", action="store_true", help="repeat until Ctrl-C")
    args = ap.parse_args()

    arm = ut.arm_from_args(args)
    model = json.loads(Path(arm.source).read_text())
    cal = ut.find_calibration(model)
    ports = list(arm.ports)
    override = {p.upper(): (float(lo), float(hi)) for p, lo, hi in args.range}
    unknown = sorted(set(override) - set(ports)) + sorted({p.upper() for p in args.joint} - set(ports))
    if unknown:
        raise SystemExit("error: motor(s) {} are not joints of this arm (joints: {})".format(unknown, ports))
    only = [p.upper() for p in args.joint] or ports
    ranges = [list(override.get(p, r)) for p, r in zip(ports, arm.ranges)]
    arm.ranges = ranges                    # the URDF limits follow what is shown
    grip = gripper_port()
    home = [0.0] * len(ports)

    print(arm.describe())
    print("logs      range sweeps: {}; learning poses: {}".format(
        cal["sweeps_file"] or "none found", "{} in {}".format(len(cal["learn"]), cal["learn_file"])
        if cal["learn"] else "none found"))
    if args.start:
        print(ls.start_viewer())
        time.sleep(3)

    view = ls.Scene(ut.to_urdf(arm))
    play = Player(view, arm, args.speed)
    names = ["shoulder", "elbow"]
    found = ", ".join("joint {} ({}) = motor {}".format(k + 1, names[k], p) for k, p in enumerate(ports))
    try:
        while True:
            # 1. joints found ----------------------------------------------------------------
            text = "1) Joints found: {}{}".format(found, "; gripper motor {} ignored".format(grip) if grip else "")
            if "1" in args.stages:
                print(text)
                play.hold(home, text, [view.label(arm.points([home])["base"] + [0, -6], "shoulder", ls.WHITE, 1.8)], 3)

            # 2. each motor through its range ---------------------------------------------------
            for k, p in enumerate(ports):
                if p not in only or "2" not in args.stages:
                    continue
                lo, hi = ranges[k]
                sw = cal["sweeps"].get(p)
                measured = (sw["min"], sw["max"]) if sw else None
                mtext = ("" if not sw else "\nmeasured to its stops in another run: {:+d}{} .. {:+d}{} ({}; "
                         "that run's zero may differ: every run homes by hand)".format(
                             sw["min"], " (stop)" if sw["min_is_limit"] else "", sw["max"],
                             " (stop)" if sw["max_is_limit"] else "", cal["sweeps_file"]))
                text = "2) Motor {} = joint {} ({}), other joints locked: range {:+.0f} .. {:+.0f} motor deg{}{}".format(
                    p, k + 1, names[k], lo, hi, " (example)" if p in override else "", mtext)
                print(text)
                fixed = joint_scene(view, arm, k, lo, hi, measured, home)
                route = []
                for v in (lo, hi, 0.0):
                    e = list(home)
                    e[k] = v
                    route.append(e)

                def markers_at(e, done, fixed=fixed):
                    g = arm.points(np.array(done))["grab"]
                    return fixed + [view.line(g, ls.YELLOW, 0.5, h=2.5)]
                play.hold(home, text, fixed, 1.5)
                play.move([home] + route, args.dps, text, markers_at)
                play.hold(home, text, fixed, 1.0)

            # 3. learning poses ----------------------------------------------------------------
            if cal["learn"] and not args.no_learn and "3" in args.stages:
                rows = cal["learn"]
                errs = []
                prev = home
                for i, r in enumerate(rows):
                    enc = [float(v) for v in r["enc"]]
                    tip_model = arm.points([enc])["tip"][0]
                    seen = r["seen"].get("10")
                    mk = [arm_line(view, arm, enc, ls.faded(ls.WHITE, 0.25))]
                    err = None
                    if seen is not None:
                        err = float(np.hypot(*(np.asarray(seen) - tip_model)))
                        errs.append(err)
                        mk += [view.dots([seen], ls.GREEN, 1.6, h=12), view.dots([tip_model], ls.RED, 1.6, h=12),
                               view.line([seen, tip_model], ls.YELLOW, 0.3, h=12)]   # above link 2, which carries the marker
                    text = "3) Learning pose {}/{} ({}): {} -> tip marker seen (green) {} from the learned body (red)".format(
                        i + 1, len(rows), cal["learn_file"], ", ".join("{} {:+.0f}".format(p, v) for p, v in zip(ports, enc)),
                        "{:.1f} cm".format(err) if err is not None else "NOT SEEN")
                    play.move([prev, enc], args.dps * 2, text, lambda e, d: [])   # marks once it is there
                    play.hold(enc, text, mk, 1.2)
                    prev = enc
                play.move([prev, home], args.dps * 2, "3) back home", lambda e, d: [])
                if errs:
                    print("3) {} learning poses: tip marker seen {:.1f} cm (median) from the learned body, worst {:.1f}".format(
                        len(rows), float(np.median(errs)), max(errs)))

            text = "Calibration replayed: {} (learned {})".format(Path(arm.source).name, arm.saved)
            play.hold(home, text, [], 2)
            if not args.loop:
                break
    except KeyboardInterrupt:
        pass
    print("done; RViz keeps showing the last scene")


if __name__ == "__main__":
    main()
