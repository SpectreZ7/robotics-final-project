#!/usr/bin/env python3
"""Replay how the arm calibrated itself, in RViz, from the arm file and the robot's logs.

    python simulator/calibration_replay.py --start                 # start RViz, replay the newest arm
    python simulator/calibration_replay.py --model 10-11-30        # another arm the robot learned
    python simulator/calibration_replay.py --joint B --range B -50 100   # one motor, an example range
    python simulator/calibration_replay.py --stages 3 --loop

Works for any arm: however many joints, on whichever motors (URDF_translator.py).
What it shows (http://localhost:6080, the container's desktop):
  1. joints found   each motor was turned a little; the markers it turned tell which joint
                    it drives (the first joint turns every link) -- from the discovery
                    record of the run that learned the arm (lab/chain_pick_place.py).
                    The arm appears link by link: motor of joint 1 -> link 1 shown, joint 2
                    -> links 1-2, ..., the last joint -> the whole arm
  2. each motor     the other joints locked at home, this one swept home -> low end -> high
                    end -> home, the arm drawn up to this joint's link (joint k: links 1..k):
                    the area the end of that link covers (blue), the ends in motor
                    degrees, and (orange) a range measured by sweeping to the hard stops in
                    another run when the logs have one. Every run zeroes the encoders
                    wherever the arm was put by hand, so those numbers line up only if the
                    home pose was the same.
  3. learning       the poses the arm visited while learning its shape: each link marker
                    where the camera saw it (green) and where the learned arm puts it (red)
  4. reach map      every spot on the table the grab point can reach with all joints inside
                    their ranges (green tiles, 1 cm; --reach-cell), the arm at home: the
                    map knowthyself/reachmap.py draws in the camera window
The arm file gives the result; only the logs (data/) say how it got there
(URDF_translator.find_calibration). --range PORT LO HI shows a joint with another range.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import live_scene as ls
import URDF_translator as ut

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
    return ut.gripper_port()


def link_end(arm, enc, shown=None):
    """(N, 2): the end of the last link shown (link `shown`; None or n = the grab point)."""
    f = arm.frames(np.atleast_2d(np.asarray(enc, float)))
    return f["grab"] if shown is None or shown >= arm.n else f["pivots"][:, shown]


def arm_line(view, arm, enc, colour, width=0.5, shown=None):
    if shown is None or shown >= arm.n:
        return view.line(arm.skeleton(enc)[:-1], colour, width, h=2.0)
    f = arm.frames([enc])
    return view.line(f["pivots"][0, :shown + 1], colour, width, h=2.0)


def show_links(view, arm, k):
    """Draw only links 1 .. k in RViz (None: all of them)."""
    view.urdf = ut.to_urdf(arm, show_links=k)


def sweep_fan(view, arm, k, lo, hi, home, colour, shown=None):
    """Area the end of the arm shown (default: the grab point) covers while joint k turns
    lo..hi (others at `home`)."""
    es = []
    for v in np.linspace(lo, hi, 41):
        e = list(home)
        e[k] = float(v)
        es.append(e)
    f = arm.frames(np.array(es))
    pivot, grabs = f["pivots"][0, k], link_end(arm, es, shown)
    pts = []
    for g0, g1 in zip(grabs[:-1], grabs[1:]):
        a, b, c = ([q[0], q[1], view.up(0.3)] for q in (pivot, g0, g1))
        pts += [a, b, c, a, c, b]          # both windings: RViz only lights a triangle's front
    return {"type": "triangles", "points_cm": pts, "color": colour}, grabs


def joint_scene(view, arm, k, lo, hi, measured, home, shown=None):
    """Markers that stay up while joint k is shown: fans, end poses, labels. shown: the
    links drawn (the fan and end poses follow the last of them)."""
    mk = []
    fan, grabs = sweep_fan(view, arm, k, lo, hi, home, ls.faded(ls.BLUE, 0.25), shown)
    mk.append(fan)
    if measured:
        mlo, mhi = measured
        _, mg = sweep_fan(view, arm, k, mlo, mhi, home, ls.ORANGE, shown)
        mk.append(view.line(mg, ls.ORANGE, 0.8, h=0.8))
        mk.append(view.label(mg[-1] + [0, 3], "other run {:+.0f}".format(mhi), ls.ORANGE, 1.6))
        mk.append(view.label(mg[0] + [0, 3], "other run {:+.0f}".format(mlo), ls.ORANGE, 1.6))
    for v, g in ((lo, grabs[0]), (hi, grabs[-1])):
        e = list(home)
        e[k] = v
        mk.append(arm_line(view, arm, e, ls.faded(ls.WHITE, 0.35), shown=shown))
        mk.append(view.label(g - [0, 3], "{:+.0f}".format(v), ls.CYAN, 2.2))
    return mk


def marker_labels(view, arm, enc, colour=ls.WHITE, shown=None):
    """'marker 30: link 1 (motor B)' next to each link marker (of links 1 .. shown)."""
    f = arm.frames([enc])
    return [view.label(f["markers"][0, k] + [0, -4], "marker {}: link {} (motor {})".format(m, k + 1, p), colour, 1.6, h=14)
            for k, (m, p) in enumerate(zip(arm.markers, arm.joints)) if shown is None or k < shown]


def stage_discover(view, play, arm, cal, home, grip):
    disc = cal.get("discover") or {}
    tb = disc.get("turned_by") or {}
    base = "1) {} joint(s) found: {}{}".format(
        arm.n, ", ".join("joint {} = motor {}".format(k + 1, p) for k, p in enumerate(arm.joints)),
        "; gripper motor {} ignored".format(grip) if grip else "")
    print(base)
    if not tb:
        play.hold(home, base + "\n(no discovery record in the logs: from the arm file)", marker_labels(view, arm, home), 3)
        return
    found = 0                       # links shown so far: one more for each motor that is a joint
    show_links(view, arm, 0)
    # the joint motors base first (each one finds the next link), then any that is not a joint
    order = [p for p in arm.joints if p in tb] + sorted((p for p in tb if p not in arm.joints),
                                                         key=lambda p: -sum(tb[p].values()))
    for p in order:
        turned = ", ".join("marker {} by {:.0f} deg".format(m, d) for m, d in sorted(tb[p].items(), key=lambda x: -x[1]))
        if p in arm.joints:
            k = arm.joints.index(p)
            why = "turns {} link(s) fully -> joint {}".format(arm.n - k, k + 1)
        else:
            why = "turns no link -> not a joint"
        text = "{}\nmotor {} turned {}: {}".format(base, p, turned or "nothing", why)
        print("   motor {}: {} -> {}".format(p, turned or "nothing", why))
        if p in arm.joints:
            found = min(found + 1, arm.n)
            show_links(view, arm, found)
            text += "\n{} of {} link(s) found".format(found, arm.n)
        mk = marker_labels(view, arm, home, shown=found)
        if p in arm.joints:
            mk.append(view.dots([arm.frames([home])["pivots"][0, arm.joints.index(p)]], ls.CYAN, 2.5, h=14))
        play.hold(home, text, mk, 2.5)
    for p in disc.get("still") or []:
        print("   motor {}: moved no marker -> not a joint".format(p))
    if disc.get("note"):
        print("   note: {}".format(disc["note"]))


def reach_markers(view, arm, cell_cm=1.0, obstacles=(), q_now=None, body=None, margin=1.5):
    """knowthyself/reachmap.py's map of where the object can go, as markers + a one-line
    summary: green = in reach (with obstacles: and clear of them from q_now), amber = in
    reach but not clear of the obstacles from there."""
    import collide_bridge as kb
    reg = kb.region(arm, obstacles, q_now, body, margin, cell_cm)
    cells = kb.region_cells(reg)
    if not len(cells["clear"]) and not len(cells["blocked"]):
        return [], "reach map: nowhere (no joint range?)"
    mk = [view.cells(cells["clear"], cell_cm, ls.faded(ls.GREEN, 0.45))] if len(cells["clear"]) else []
    if len(cells["blocked"]):
        mk.append(view.cells(cells["blocked"], cell_cm, ls.faded(ls.ORANGE, 0.75)))
    allc = np.vstack([c for c in cells.values() if len(c)])
    lo, hi = allc.min(0) - cell_cm / 2, allc.max(0) + cell_cm / 2
    return mk, "reach map: {}, x {:.0f}..{:.0f}, y {:.0f}..{:.0f} cm".format(
        kb.region_summary(reg, arm), lo[0], hi[0], lo[1], hi[1])


def stage_reach(view, play, arm, home, cell_cm=1.0, seconds=6.0):
    mk, summary = reach_markers(view, arm, cell_cm)
    print("4) " + summary)
    play.hold(home, "4) Where this arm can reach (green): {} joints on motors {}\n{}".format(
        arm.n, ", ".join(arm.joints), summary[len("reach map: "):]), mk + marker_labels(view, arm, home), seconds)
    return mk, summary


def stage_learn(view, play, arm, cal, home, dps):
    rows = cal["learn"]
    errs, prev = [], home
    check = arm.markers if arm.kind == "chain" else arm.markers[-1:]   # the old 2-joint file knows only the tip marker
    for i, r in enumerate(rows):
        enc = [float(v) for v in r["enc"]]
        f = arm.frames([enc])
        mk = [arm_line(view, arm, enc, ls.faded(ls.WHITE, 0.25))]
        worst = None
        for m in check:
            seen = r["seen"].get(str(m))
            if seen is None:
                continue
            model = f["markers"][0, arm.markers.index(m)]
            err = float(np.hypot(*(np.asarray(seen[:2]) - model)))
            errs.append(err)
            worst = err if worst is None else max(worst, err)
            mk += [view.dots([seen[:2]], ls.GREEN, 1.6, h=12), view.dots([model], ls.RED, 1.6, h=12),
                   view.line([seen[:2], model], ls.YELLOW, 0.3, h=12)]   # above the links, which carry the markers
        text = "3) Learning pose {}/{} ({}): {}\nlink markers seen (green) vs the learned arm (red): {}".format(
            i + 1, len(rows), cal["learn_file"], arm.pose_str(enc),
            "worst {:.1f} cm".format(worst) if worst is not None else "NOT SEEN")
        play.move([prev, enc], dps * 2, text, lambda e, d: [])   # marks once it is there
        play.hold(enc, text, mk, 1.2)
        prev = enc
    play.move([prev, home], dps * 2, "3) back home", lambda e, d: [])
    if errs:
        print("3) {} learning poses: markers seen {:.1f} cm (median) from where the learned arm puts them, worst {:.1f}".format(
            len(rows), float(np.median(errs)), max(errs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ut.add_arm_args(ap)
    ap.add_argument("--start", action="store_true", help="(re)start RViz + the live view in the container first")
    ap.add_argument("--joint", action="append", default=[], metavar="PORT", help="only show these motors")
    ap.add_argument("--no-learn", action="store_true", help="skip the learning poses")
    ap.add_argument("--stages", default="1234", help="which stages to play, e.g. 4 = only the reach map")
    ap.add_argument("--reach-cell", type=float, default=1.0, help="reach map tile size, cm")
    ap.add_argument("--dps", type=float, default=40, help="display speed of the sweeps, deg/s")
    ap.add_argument("--speed", type=float, default=1.0, help="play faster (2 = twice as fast)")
    ap.add_argument("--loop", action="store_true", help="repeat until Ctrl-C")
    args = ap.parse_args()

    arm = ut.arm_from_args(args)
    model = json.loads(Path(arm.source).read_text())
    cal = ut.find_calibration(model)
    override = {p.upper() for p, _, _ in args.range}
    unknown = sorted({p.upper() for p in args.joint} - set(arm.joints))
    if unknown:
        raise SystemExit("error: motor(s) {} are not joints of this arm (joints: {})".format(unknown, arm.joints))
    only = [p.upper() for p in args.joint] or arm.joints
    home = [0.0] * arm.n

    print(arm.describe())
    print("logs      discovery + learning: {}; range sweeps: {}".format(
        "{} ({} poses)".format(cal["learn_file"], len(cal["learn"])) if cal["learn"] else "none found",
        cal["sweeps_file"] or "none found"))
    if args.start:
        print(ls.start_viewer())
        time.sleep(3)

    view = ls.Scene(ut.to_urdf(arm))
    play = Player(view, arm, args.speed)
    try:
        while True:
            show_links(view, arm, None)
            if "1" in args.stages:
                stage_discover(view, play, arm, cal, home, arm.gripper)
            for k, p in enumerate(arm.joints):
                if p not in only or "2" not in args.stages:
                    continue
                lo, hi = arm.ranges[k]
                sw = cal["sweeps"].get(p)
                measured = (sw["min"], sw["max"]) if sw else None
                mtext = ("" if not sw else "\nmeasured to its stops in another run: {:+d}{} .. {:+d}{} ({}; "
                         "that run's zero may differ: every run homes by hand)".format(
                             sw["min"], " (stop)" if sw["min_is_limit"] else "", sw["max"],
                             " (stop)" if sw["max_is_limit"] else "", cal["sweeps_file"]))
                text = "2) Motor {} = joint {} of {}, other joints locked: range {:+.0f} .. {:+.0f} motor deg{}{}".format(
                    p, k + 1, arm.n, lo, hi, " (example)" if p in override else "", mtext)
                print(text)
                shown = k + 1                       # links 1 .. k+1: as far as this motor's test goes
                show_links(view, arm, None if shown >= arm.n else shown)
                text += "\nshowing link{} 1{}".format("s" if shown > 1 else "", " .. {}".format(shown) if shown > 1 else "")
                fixed = joint_scene(view, arm, k, lo, hi, measured, home, shown) + marker_labels(view, arm, home, shown=shown)
                route = []
                for v in (lo, hi, 0.0):
                    e = list(home)
                    e[k] = v
                    route.append(e)

                def markers_at(e, done, fixed=fixed, shown=shown):
                    return fixed + [view.line(link_end(arm, done, shown), ls.YELLOW, 0.5, h=2.5)]
                play.hold(home, text, fixed, 1.5)
                play.move([home] + route, args.dps, text, markers_at)
                play.hold(home, text, fixed, 1.0)
            show_links(view, arm, None)            # learning on: the whole arm
            if cal["learn"] and not args.no_learn and "3" in args.stages:
                stage_learn(view, play, arm, cal, home, args.dps)
            end_mk = []
            if "4" in args.stages:
                end_mk, _ = stage_reach(view, play, arm, home, args.reach_cell)
            play.hold(home, "Calibration replayed: {} ({} joints, learned {}); green = where it can reach".format(
                Path(arm.source).name, arm.n, arm.saved), end_mk, 2)
            if not args.loop:
                break
    except KeyboardInterrupt:
        pass
    print("done; RViz keeps showing the last scene")


if __name__ == "__main__":
    main()
