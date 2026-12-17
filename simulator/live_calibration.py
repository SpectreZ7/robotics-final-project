#!/usr/bin/env python3
"""Measure the arm's joint ranges on the real robot, shown live in RViz.

    python simulator/live_calibration.py <brick-addr> --start     # start RViz too
    python simulator/live_calibration.py <brick-addr> --joints D B
    python simulator/live_calibration.py --fake --start           # no robot: a pretend arm with hard stops

Needs brick/server.py running on the brick, and the container for RViz
(http://localhost:6080). Steps:
  1. home     arm limp; you put it in its home pose, Enter; the joint encoders := 0
  2. ranges   each joint alone, slowly, towards each end until it stops (a hard stop or
              RANGE_MAX), backs off, returns home -- the same sweep as lab/robot_test.py and
              lab/chain_pick_place.py. RViz follows the encoders as the arm moves: the area
              the grab point has covered so far (blue), the ends found (cyan).
              The range used stays MARGIN inside a hard stop, as in those scripts.
  3. show     after each joint: that motor's range, the other joints locked -- the robot
              holds still while RViz sweeps the joint low end -> high end -> home.
Any arm: the joints (how many, which motors, base first) and the SHAPE come from the arm
the robot learned (URDF_translator.py: the newest config/chain_model_*.json, or --model);
put the arm in the same home pose it learned from, or the picture is turned by the
difference. The result is saved as simulator/runs/live_ranges_<time>.json (same "range"
block as data/robot_test_*.json; calibration_replay.py shows it).

While a motor moves, the laptop asks the brick for its position ~20 times a second (the
brick serves one connection, and its "wait" blocks), and stops it the way the brick's own
wait does: too little progress over the stall window = stalled = brake.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import calibration_replay as cr
import live_scene as ls
import URDF_translator as ut

ROOT = ut.ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))

RUNS = ut.SIM / "runs"
POLL_S = 0.05
# the brick's stall rule (brick/server.py StallWatch)
STALL_GRACE_S, STALL_MIN_DEG, STALL_FRACTION, NEAR_TARGET_DEG = 0.3, 8, 0.25, 3


class Stop(Exception):
    pass


# ---------------------------------------------------------------------------------------
# Moving one motor while RViz follows it
# ---------------------------------------------------------------------------------------
def follow(brick, joints, port, target, dps, timeout, stall_s, show):
    """Poll until `port` stops; call show(positions) each time. Stall = progress over the
    window below STALL_FRACTION of what the speed promises -> brake everything.
    -> (final position, stalled?, timed out?)"""
    window = max(stall_s, STALL_MIN_DEG / dps)
    hist, t0 = [], time.time()
    while True:
        st = brick.state(joints)
        t = time.time() - t0
        pos = {p: st[p]["position"] for p in joints}
        show(pos)
        hist.append((t, pos[port]))
        while len(hist) > 1 and hist[1][0] <= t - window:
            hist.pop(0)
        running = "running" in st[port]["state"]
        if t > 0.05 and not running:
            return pos[port], False, False
        if t >= STALL_GRACE_S and hist[0][0] <= t - window + 0.02 and abs(pos[port] - target) > NEAR_TARGET_DEG:
            moved = max(p for _, p in hist) - min(p for _, p in hist)
            if moved < max(2.0, STALL_FRACTION * dps * window):
                brick.stop()
                return pos[port], True, False
        if t > timeout:
            brick.stop()
            return pos[port], False, True
        time.sleep(POLL_S)


def sweep(brick, joints, port, direction, show, rt):
    """rt.sweep, followed live: towards direction * RANGE_MAX until it stops, back off,
    home. -> (where it stopped, hit a limit?)"""
    here = brick.state([port])[port]["position"]
    target = here + direction * rt.RANGE_MAX
    brick.move(port, direction * rt.RANGE_MAX, rt.RANGE_DPS)
    hit, stalled, _ = follow(brick, joints, port, target, rt.RANGE_DPS,
                             rt.RANGE_MAX / rt.RANGE_DPS + 5, rt.RANGE_STALL_S, show)
    if stalled:
        brick.move(port, -direction * rt.BACK_OFF, rt.RANGE_DPS)
        follow(brick, joints, port, hit - direction * rt.BACK_OFF, rt.RANGE_DPS, 5, rt.RANGE_STALL_S, show)
    brick.move_to(port, 0, rt.RANGE_DPS)
    _, stalled2, _ = follow(brick, joints, port, 0, rt.RANGE_DPS, rt.RANGE_MAX / rt.RANGE_DPS + 5,
                            rt.RANGE_STALL_S, show)
    if stalled2:
        raise Stop("joint {} could not get back to home after the range sweep".format(port))
    return hit, stalled


# ---------------------------------------------------------------------------------------
# A pretend arm (--fake): motors that take time and run into hard stops
# ---------------------------------------------------------------------------------------
class FakeBrick:
    def __init__(self, limits):
        self.limits = limits                      # {port: (lo, hi)} hard stops
        self.m = {p: {"pos": 0.0, "t0": 0.0, "from": 0.0, "to": 0.0, "dps": 0.0, "run": False} for p in limits}

    def _pos(self, p):
        m = self.m[p]
        if not m["run"]:
            return m["pos"]
        t = time.time() - m["t0"]
        d = m["to"] - m["from"]
        x = m["from"] + np.sign(d) * min(abs(d), m["dps"] * t)
        lo, hi = self.limits[p]
        x = min(max(x, lo), hi)
        if x == m["to"]:
            m.update(pos=x, run=False)
        return x

    def scan(self):
        return {p: "lego-ev3-l-motor" for p in self.limits}

    def state(self, ports=None):
        out = {}
        for p in ports or self.limits:
            x = self._pos(p)
            out[p] = {"position": int(round(x)), "speed": 0, "state": ["running"] if self.m[p]["run"] else []}
        return out

    def positions(self, ports=None):
        return {p: s["position"] for p, s in self.state(ports).items()}

    def reset(self, ports=None):
        for p in ports or self.limits:
            self.m[p].update(pos=0.0, run=False)

    def move(self, port, deg, dps=90):
        self.move_to(port, self._pos(port) + deg, dps)

    def move_to(self, port, pos, dps=90):
        x = self._pos(port)
        self.m[port].update(pos=x, t0=time.time(), **{"from": x}, to=float(pos), dps=float(dps), run=True)

    def stop(self):
        for p in self.m:
            self.m[p].update(pos=self._pos(p), run=False)

    coast = stop

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("host", nargs="?", help="brick address (not needed with --fake)")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--joints", nargs="+", help="joint motors, base first (default: the learned arm's)")
    ut.add_arm_args(ap)
    ap.add_argument("--start", action="store_true", help="(re)start RViz + the live view in the container first")
    ap.add_argument("--fake", action="store_true", help="no robot: a pretend arm with hard stops")
    ap.add_argument("--fake-stops", nargs=3, action="append", default=[], metavar=("PORT", "LO", "HI"),
                    help="hard stops of the pretend arm (default: each joint's learned range, 10 deg wider)")
    ap.add_argument("--show-dps", type=float, default=40, help="speed of the range display after each joint")
    ap.add_argument("--yes", action="store_true", help="do not wait for Enter (the arm must already be at home)")
    args = ap.parse_args()
    if not args.host and not args.fake:
        ap.error("give the brick's address, or --fake")

    import robot_test as rt                      # lab/: the sweep settings
    arm = ut.arm_from_args(args)
    joints = [p.upper() for p in (args.joints or arm.joints)]
    if len(joints) != arm.n:
        raise SystemExit("error: the learned arm has {} joints ({}), --joints gives {}".format(
            arm.n, arm.joints, joints))
    grip = arm.gripper
    print(arm.describe())
    if args.start:
        print(ls.start_viewer())
        time.sleep(3)
    view = ls.Scene(ut.to_urdf(arm))
    home = [0.0] * len(joints)

    def show(enc, text, markers=()):
        view.show(arm.joint_values(enc), text=text, markers=list(markers))

    if args.fake:
        stops = {p: (lo - rt.MARGIN, hi + rt.MARGIN) for p, (lo, hi) in zip(joints, arm.ranges)}
        stops.update({p.upper(): (float(lo), float(hi)) for p, lo, hi in args.fake_stops})
        brick_cm = FakeBrick({p: stops.get(p, (-4000.0, 4000.0)) for p in joints + ([grip] if grip else [])})
        print("pretend arm, hard stops: {}".format(", ".join("{} {:+.0f}..{:+.0f}".format(p, *stops[p]) for p in joints)))
    else:
        from knowthyself.brick_client import Brick
        brick_cm = Brick(args.host, args.port)

    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": "fake" if args.fake else args.host,
              "joints": joints, "gripper": grip, "arm_model": str(arm.source), "range": {}, "safe": []}
    out = RUNS / "live_ranges_{}{}.json".format(time.strftime("%Y%m%d_%H%M%S"), "_fake" if args.fake else "")
    try:
        with brick_cm as brick:
            found = brick.scan()
            missing = [p for p in joints if p not in found]
            if missing:
                raise Stop("joint motor(s) {} not plugged in (found {})".format(missing, sorted(found)))
            print("Motors: {}. Joints: {}. Gripper: {} (left alone)".format(sorted(found), joints, grip))

            # 1. home ---------------------------------------------------------------------
            brick.coast()
            text = "1) Put the arm in its HOME pose (as when it learned its shape), then Enter in the terminal"
            show(home, text)
            if not args.yes:
                input("\n" + text[3:] + " ")
            brick.reset(joints)
            show(home, "1) Home: encoders set to 0")

            # 2-3. each joint ---------------------------------------------------------------
            safe = []
            for k, p in enumerate(joints):
                ends = {}
                reached = [0.0, 0.0]
                shown = k + 1                      # the arm drawn up to this joint's link
                cr.show_links(view, arm, None if shown >= arm.n else shown)

                def markers(k=k, shown=shown):
                    mk = cr.marker_labels(view, arm, home, shown=shown)
                    if reached[1] - reached[0] >= 1:
                        fan, _ = cr.sweep_fan(view, arm, k, reached[0], reached[1], home, ls.faded(ls.BLUE, 0.25), shown)
                        mk.append(fan)
                    for side, (v, lim) in ends.items():
                        e = list(home)
                        e[k] = v
                        g = cr.link_end(arm, [e], shown)[0]
                        mk.append(view.label(g - [0, 3], "{:+.0f}{}".format(v, " stop" if lim else ""), ls.CYAN, 2.2))
                    return mk

                for direction, word in ((-1, "low"), (1, "high")):
                    text = "2) Motor {} = joint {} of {}: finding its {} end (slowly, until it stops)".format(
                        p, k + 1, arm.n, word)
                    print(text)

                    def live(pos, text=text):
                        enc = [float(pos[j]) for j in joints]
                        reached[0], reached[1] = min(reached[0], enc[k]), max(reached[1], enc[k])
                        show(enc, text, markers())
                    stop_at, hit = sweep(brick, joints, p, direction, live, rt)
                    ends[word] = (float(stop_at), hit)
                    print("   stopped at {:+d}{}".format(int(stop_at), " (hard stop)" if hit else " (as far as it goes)"))
                lo, lo_hit = ends["low"]
                hi, hi_hit = ends["high"]
                rng = (min(lo + rt.MARGIN if lo_hit else lo, 0.0), max(hi - rt.MARGIN if hi_hit else hi, 0.0))
                record["range"][p] = {"min": int(lo), "min_is_limit": lo_hit, "max": int(hi), "max_is_limit": hi_hit}
                safe.append([rng[0], rng[1]])
                print("   motor {}: {:+.0f} .. {:+.0f}  -> uses {:+.0f} .. {:+.0f} ({} deg inside a hard stop)".format(
                    p, lo, hi, rng[0], rng[1], rt.MARGIN))

                # 3. the range, arm locked -----------------------------------------------------
                text = ("3) Motor {} = joint {}: range {:+.0f} .. {:+.0f} motor deg (stopped at {:+.0f}{} / {:+.0f}{}). "
                        "Arm locked; RViz shows the joint through its range".format(
                            p, k + 1, rng[0], rng[1], lo, " stop" if lo_hit else "", hi, " stop" if hi_hit else ""))
                print(text)
                fixed = cr.joint_scene(view, arm, k, rng[0], rng[1], None, home, shown) + \
                    cr.marker_labels(view, arm, home, shown=shown)
                play = cr.Player(view, arm)
                route = []
                for v in (rng[0], rng[1], 0.0):
                    e = list(home)
                    e[k] = v
                    route.append(e)

                def trail(e, done, fixed=fixed, shown=shown):
                    return fixed + [view.line(cr.link_end(arm, done, shown), ls.YELLOW, 0.5, h=2.5)]
                play.hold(home, text, fixed, 1.0)
                play.move([home] + route, args.show_dps, text, trail)
                play.hold(home, text, fixed, 1.0)
            record["safe"] = safe

            text = "Ranges measured: " + ", ".join("{} {:+.0f}..{:+.0f}".format(p, *r) for p, r in zip(joints, safe))
            print(text)
            arm.ranges = [list(r) for r in safe]          # the reach map of the ranges just measured
            view.urdf = ut.to_urdf(arm)
            mk, summary = cr.reach_markers(view, arm)
            print(summary)
            show(home, text + "\n" + summary, mk)
            brick.coast()
    except Stop as e:
        print("\nSTOPPED: {}".format(e))
        record["stopped"] = str(e)
    except KeyboardInterrupt:
        print("\nStopped (Ctrl-C).")
        record["stopped"] = "ctrl-c"
        try:
            brick_cm.stop()
        except Exception:
            pass
    finally:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1))
        print("Saved {}".format(out.relative_to(ROOT)))


if __name__ == "__main__":
    main()
