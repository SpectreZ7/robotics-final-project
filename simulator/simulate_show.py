#!/usr/bin/env python3
"""Play a solved mission (simulate_solve.py) in RViz: http://localhost:6080.

    python simulator/simulate_show.py                     # the newest solution
    python simulator/simulate_show.py simulator/solutions/solution_X.json --start --loop

Shows the obstacles (grey; markers-type ones as the capsules knowthyself/collide.py plans
round, their markers as white dots) with their safety margin, the reach map behind it all
(knowthyself/reachmap.py, from the start pose: green = the object can go there, amber = in
reach but not clear of the obstacles from here; --no-reach), each step's goal and the
path the grab point will take, the verdict (GO / REFUSED, collision detected or not), then
moves the arm through the plan in real time (--speed to change): the gripper's open /
close as a pause, the carried object as a disc at the grab point. Any arm: it is the one
the solution was made for.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import live_scene as ls
import URDF_translator as ut

SOLUTIONS = ut.SIM / "solutions"
RATE_HZ = 20
STEP_COLOURS = [ls.CYAN, ls.YELLOW, ls.GREEN, ls.ORANGE, ls.BLUE]


def newest():
    files = sorted(SOLUTIONS.glob("solution_*.json"))
    if not files:
        raise SystemExit("error: no solutions in {}: run simulate_solve.py first".format(SOLUTIONS))
    return files[-1]


def arm_of(sol):
    """The arm the solution was made for (its file, or the container's copy of it)."""
    src = Path(sol["arm"]["source"])
    for p in (src, ut.GENERATED / src.name, ut.CONFIG / src.name):
        if p.exists():
            arm = ut.load_arm(str(p))
            arm.ranges = [list(r) for r in sol["arm"]["ranges"]]
            return arm
    raise SystemExit("error: the arm file {} is not here (in the container: URDF_translator.py --sync)".format(src))


def obstacle_markers(view, mission):
    mk = []
    pad = mission["padding_cm"]
    for ob in mission["obstacles"]:
        c = np.asarray(ob["center_cm"], float)
        h = float(ob.get("height_cm", 10))
        if ob["type"] in ("capsule", "markers"):
            import collide_bridge as kb
            caps = ob.get("capsules") or []
            if not caps:
                kb.obstacles_of({"obstacles": [ob]})
                caps = ob["capsules"]
            for k in caps:
                mk += view.capsule(k["a_cm"], k["b_cm"], k["radius_cm"], ls.GREY, h)
                ring = kb.capsule_outline(k["a_cm"], k["b_cm"], k["radius_cm"] + pad).tolist()
                mk.append(view.line(ring, ls.faded(ls.GREY, 0.8), 0.3, h=0.5))
            if ob.get("markers"):
                mk.append(view.dots([m["xy_cm"] for m in ob["markers"]], ls.WHITE, 1.5, h=h + 0.5))
            mk.append(view.label(c, ob["name"], ls.WHITE, 1.6, h=h + 2))
            continue
        if ob["type"] == "circle":
            r = ob["radius_cm"]
            mk.append(view.disc(c, r, ls.GREY, h))
            ring = [c + (r + pad) * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 49)]
        else:
            yaw = math.radians(ob["yaw_deg"])
            mk.append(view.box(c, ob["size_cm"], yaw, ls.GREY, h))
            R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            hx, hy = (0.5 * s + pad for s in ob["size_cm"])
            ring = [c + R @ np.array(p) for p in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy), (hx, hy))]
        mk.append(view.line(ring, ls.faded(ls.GREY, 0.8), 0.3, h=0.5))
        mk.append(view.label(c, ob["name"], ls.WHITE, 1.6, h=h + 2))
    return mk


def plan_markers(view, sol):
    mk = []
    for k, s in enumerate(sol["steps"]):
        col = STEP_COLOURS[k % len(STEP_COLOURS)]
        goal = s["goal"].get("point_cm")
        if s["status"] != "ok":
            if goal:
                mk.append(view.dots([goal], ls.RED, 2.5, h=3))
                mk.append(view.label(np.asarray(goal) + [0, 4], "{}: REFUSED".format(s["name"]), ls.RED, 1.8))
            continue
        mk.append(view.line(s["grab_path_cm"], ls.faded(col, 0.7), 0.5, h=1.5))
        if goal:
            mk.append(view.dots([goal], col, 2.0, h=3))
            mk.append(view.label(np.asarray(goal) + [0, 4], s["name"] + (" (then {})".format(s["action"]) if s["action"] else ""),
                                 col, 1.8))
    return mk


def verdict_text(sol):
    hit = sol.get("collision")
    gaps = [s["min_clearance_cm"] for s in sol["steps"] if s.get("min_clearance_cm") is not None]
    v = "Collision detected" if hit else "Collision not detected"
    if sol["status"] != "ok":
        return "{}: REFUSED ({})".format(v, sol["reason"])
    return "{}: path found, {:.1f} s{}".format(v, sol["duration_s"], ", closest {:.1f} cm to an obstacle".format(min(gaps))
                                               if gaps else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("solution", nargs="?", help="default: the newest in simulator/solutions/")
    ap.add_argument("--start", action="store_true", help="(re)start RViz + the live view first")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--no-reach", action="store_true", help="leave the reach map out")
    ap.add_argument("--reach-cell", type=float, default=1.0, help="reach map tile size, cm")
    args = ap.parse_args()
    path = Path(args.solution) if args.solution else newest()
    sol = json.loads(path.read_text())
    arm = arm_of(sol)
    mission = sol["mission"]
    if args.start:
        print(ls.start_viewer())
        time.sleep(3)
    view = ls.Scene(ut.to_urdf(arm))
    start = sol["steps"][0]["waypoints"][0][1:] if sol["steps"] and sol["steps"][0].get("waypoints") else [0.0] * arm.n
    behind = []
    if not args.no_reach:
        import calibration_replay as cr
        import collide_bridge as kb
        body = kb.body_of(arm, mission)
        behind, summary = cr.reach_markers(view, arm, args.reach_cell, kb.obstacles_of(mission),
                                           body.chain.q_from_enc(start), body, mission["padding_cm"])
        print(summary)
    fixed = behind + obstacle_markers(view, mission) + plan_markers(view, sol)
    verdict = verdict_text(sol)
    title = "{} ({} planner)\n{}".format(mission["name"], sol.get("planner", "sim"), verdict)
    print(verdict)

    def show(enc, text, extra=()):
        view.show(arm.joint_values(enc), text=text, markers=fixed + list(extra))

    try:
        while True:
            show(start, title)
            time.sleep(3 / args.speed)
            trail = []
            for k, s in enumerate(sol["steps"]):
                if s["status"] != "ok":
                    show(start if not trail else pose, "{}\nstep {}: REFUSED -- {}".format(title, s["name"], s["reason"]))
                    time.sleep(4 / args.speed)
                    break
                col = STEP_COLOURS[k % len(STEP_COLOURS)]
                w = np.asarray(s["waypoints"], float)
                t0, t1 = w[0, 0], w[-1, 0]
                n = max(2, int(math.ceil((t1 - t0) * RATE_HZ)) + 1)
                for t in np.linspace(t0, t1, n):
                    pose = [float(np.interp(t, w[:, 0], w[:, j + 1])) for j in range(arm.n)]
                    g = arm.grab([pose])[0]
                    trail.append(g)
                    extra = [view.line(trail, ls.WHITE, 0.4, h=4)]
                    if s["carrying"] and mission["object_radius_cm"] > 0:
                        extra.append(view.disc(g, mission["object_radius_cm"], ls.faded(ls.RED, 0.8), 3))
                    show(pose, "{}\nstep {}: {} ({})  t = {:.1f} s".format(title, s["name"], arm.pose_str(pose),
                                                                           "carrying" if s["carrying"] else "empty", t), extra)
                    time.sleep((t1 - t0) / max(n - 1, 1) / args.speed)
                if s["action"]:
                    g = arm.grab([pose])[0]
                    extra = [view.line(trail, ls.WHITE, 0.4, h=4)]
                    if mission["object_radius_cm"] > 0:
                        extra.append(view.disc(g, mission["object_radius_cm"], ls.faded(ls.RED, 0.8), 3))
                    show(pose, "{}\nstep {}: gripper {}".format(title, s["name"], s["action"]), extra)
                    time.sleep(min(sol.get("gripper_s", 2.0), 2.0) / args.speed)
                for w_ in s.get("warnings", []):
                    print("   CAUTION {}".format(w_))
            show(pose if trail else start, "{}\ndone".format(title), [view.line(trail, ls.WHITE, 0.4, h=4)] if trail else [])
            time.sleep(2 / args.speed)
            if not args.loop:
                break
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
