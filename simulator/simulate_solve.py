#!/usr/bin/env python3
"""Solve a mission for the learned arm and simulate it before the robot moves.

    python simulator/simulate_solve.py simulator/missions/example_mission.json
    python simulator/simulate_solve.py MISSION --obstacles seen_today.json --plot sim.png
    python simulator/simulate_solve.py MISSION --model data/arm_model_bad_fit_20261204_1621.json --show

The arm is whatever the robot learned about itself (URDF_translator.py): any number of
joints, on any motor ports. For every step:
  1. goal -> joint poses: a table point becomes the joint poses that put the GRAB POINT
     there, inside the allowed joint ranges (URDF_translator.ChainArm.ik); "home" = all
     encoders 0; or explicit encoder degrees, one per joint.
  2. route: if the straight joint-space move is clear, take it; otherwise search the
     joint-space grid (encoder degrees, --res apart; coarser with more joints, so the grid
     stays under MAX_CELLS) for a route that keeps the whole arm
     (links, jaws, and the object while it is carried) at least padding_cm from every
     obstacle, then straighten it into as few straight moves as possible.
     Straight in joint space is what brick/server.py's move_many does (all joints arrive
     together), so the simulated motion is the motion the robot will make.
  3. simulate: time it at the mission's speed, sample it, and re-check the clearance.

Each step ends GO, or REFUSED with the reason (out of reach, outside the joint ranges,
goal or start inside the safety margin, no route around the obstacles). The mission
stops at the first refusal; exit code 2.

Output: simulator/solutions/solution_<time>.json, the input of simulate_export.py.
"""
import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import mission_translator as mt
import URDF_translator as ut

ut.quiet_scipy()

SIM = Path(__file__).resolve().parent
SOLUTIONS = SIM / "solutions"
FORMAT = "ev3-solution/1"
CHECK_STEP_DEG = 0.5     # straight moves are collision-checked at least this finely
GRIPPER_S = 5.0          # time allowed for an open / close (worm gear, ~1100 motor deg)
MAX_CELLS = 200000       # joint-space grid size limit (3 joints: ~4 deg cells)


# ----------------------------------------------------------------------------------------
# Distances (cm), vectorised over N poses
# ----------------------------------------------------------------------------------------
def _seg_point(P, Q, X):
    v = Q - P
    w = X - P
    t = np.clip((w * v).sum(1) / np.maximum((v * v).sum(1), 1e-12), 0.0, 1.0)
    return np.hypot(*(X - (P + t[:, None] * v)).T)


def _point_rect(P, hx, hy):
    return np.hypot(np.maximum(np.abs(P[:, 0]) - hx, 0.0), np.maximum(np.abs(P[:, 1]) - hy, 0.0))


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _seg_rect(P, Q, hx, hy):
    """Segment PQ (N,2) to the axis-aligned rectangle |x|<=hx, |y|<=hy: 0 if they touch."""
    d = np.minimum(_point_rect(P, hx, hy), _point_rect(Q, hx, hy))
    corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    for c in corners:
        d = np.minimum(d, _seg_point(P, Q, c))
    for i in range(4):
        a = np.broadcast_to(corners[i], P.shape)
        b = np.broadcast_to(corners[(i + 1) % 4], P.shape)
        crosses = ((_cross(P, Q, a) * _cross(P, Q, b) < 0) & (_cross(a, b, P) * _cross(a, b, Q) < 0))
        d = np.where(crosses, 0.0, d)
    return d


def seg_obstacle(P, Q, ob):
    """Distance from each segment to the obstacle's outline (negative = inside a circle)."""
    c = np.asarray(ob["center_cm"], float)
    if ob["type"] == "circle":
        return _seg_point(P, Q, c) - ob["radius_cm"]
    yaw = math.radians(ob["yaw_deg"])
    R = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])  # table -> box frame
    hx, hy = (0.5 * s for s in ob["size_cm"])
    return _seg_rect((P - c) @ R.T, (Q - c) @ R.T, hx, hy)


class Scene:
    def __init__(self, arm, mission, slop=True):
        self.slop = slop
        self.arm = arm
        self.obstacles = mission["obstacles"]
        self.padding = mission["padding_cm"]
        self.r_obj = mission["object_radius_cm"]

    def clearance(self, enc, carrying=False):
        """Smallest gap (cm) between the arm's outline and any obstacle, per pose."""
        enc = np.atleast_2d(np.asarray(enc, float))
        out = np.full(len(enc), np.inf)
        for P, Q, r in self.arm.capsules(enc, carrying, self.r_obj, self.slop):
            for ob in self.obstacles:
                out = np.minimum(out, seg_obstacle(P, Q, ob) - r)
        return out

    def line(self, a, b, carrying):
        """Smallest gap along the straight joint-space move a -> b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(math.ceil(np.abs(b - a).max() / CHECK_STEP_DEG)) + 1)
        return float(self.clearance(np.linspace(a, b, n), carrying).min())

    def line_ok(self, a, b, carrying):
        return self.line(a, b, carrying) >= self.padding


# ----------------------------------------------------------------------------------------
# Joint-space grid search
# ----------------------------------------------------------------------------------------
class Grid:
    """The joint-space grid: every cell free or not (the whole arm at least padding_cm from
    every obstacle there), any number of joints."""

    def __init__(self, scene, res, carrying):
        self.scene, self.carrying = scene, carrying
        ranges = scene.arm.ranges
        self.res = grid_res(ranges, res)
        self.axes = [np.linspace(lo, hi, max(2, int(round((hi - lo) / self.res)) + 1)) for lo, hi in ranges]
        self.shape = tuple(len(a) for a in self.axes)
        mesh = np.meshgrid(*self.axes, indexing="ij")
        self.clear = scene.clearance(np.stack([m.ravel() for m in mesh], -1), carrying).reshape(self.shape)
        self.free = self.clear >= scene.padding
        self.step = np.array([ax[1] - ax[0] for ax in self.axes])
        self._graph = None

    def pose(self, ij):
        return [float(ax[i]) for ax, i in zip(self.axes, ij)]

    def attach(self, pose):
        """A free grid cell next to `pose` that a straight move reaches safely, or None."""
        base = [int(np.abs(ax - v).argmin()) for ax, v in zip(self.axes, pose)]
        near = []
        for d in itertools.product((-1, 0, 1), repeat=len(base)):
            ij = tuple(b + o for b, o in zip(base, d))
            if all(0 <= i < n for i, n in zip(ij, self.shape)):
                near.append(ij)
        near.sort(key=lambda ij: float(np.abs(np.subtract(self.pose(ij), pose)).max()))
        for ij in near:
            if self.free[ij] and self.scene.line_ok(pose, self.pose(ij), self.carrying):
                return ij
        return None

    def graph(self):
        """Free cells and their neighbours (all 3^n - 1 directions), as a sparse graph."""
        if self._graph is None:
            from scipy.sparse import coo_matrix
            idx = np.arange(self.free.size).reshape(self.shape)
            rows, cols, cost = [], [], []
            for off in itertools.product((-1, 0, 1), repeat=len(self.shape)):
                if off <= (0,) * len(off):            # each pair of directions once (undirected)
                    continue
                a = tuple(slice(max(0, -o), n - max(0, o)) for o, n in zip(off, self.shape))
                b = tuple(slice(max(0, o), n - max(0, -o)) for o, n in zip(off, self.shape))
                ok = self.free[a] & self.free[b]
                rows.append(idx[a][ok])
                cols.append(idx[b][ok])
                cost.append(np.full(int(ok.sum()), float(np.linalg.norm(np.asarray(off) * self.step))))
            r, c, w = (np.concatenate(v) for v in (rows, cols, cost))
            self._graph = coo_matrix((w, (r, c)), shape=(self.free.size,) * 2).tocsr()
        return self._graph

    def search(self, start, goals):
        """Shortest route over free cells. goals: {ij: k}. -> ([ij, ...], k) or (None, None)."""
        from scipy.sparse.csgraph import dijkstra
        s = int(np.ravel_multi_index(start, self.shape))
        dist, pred = dijkstra(self.graph(), directed=False, indices=s, return_predecessors=True)
        best = min(goals, key=lambda ij: dist[np.ravel_multi_index(ij, self.shape)])
        g = int(np.ravel_multi_index(best, self.shape))
        if not np.isfinite(dist[g]):
            return None, None
        path = [g]
        while path[-1] != s:
            path.append(int(pred[path[-1]]))
        return [tuple(int(v) for v in np.unravel_index(i, self.shape)) for i in path[::-1]], goals[best]


def grid_res(ranges, res):
    """The grid step (deg): res, or coarser so the grid has at most MAX_CELLS cells."""
    span = np.prod([max(hi - lo, 1.0) for lo, hi in ranges])
    need = (span / MAX_CELLS) ** (1.0 / len(ranges))
    return max(float(res), math.ceil(need * 2) / 2)


def shortcut(scene, poses, carrying):
    """Fewest straight moves through `poses` that stay clear. None if a gap can't be bridged."""
    out = [poses[0]]
    i = 0
    while i < len(poses) - 1:
        if scene.line_ok(poses[i], poses[-1], carrying):
            out.append(poses[-1])
            break
        j = i + 1
        if not scene.line_ok(poses[i], poses[j], carrying):
            return None
        while j + 1 < len(poses) and scene.line_ok(poses[i], poses[j + 1], carrying):
            j += 1
        out.append(poses[j])
        i = j
    k = 1                       # drop corners the greedy pass kept but a straight move can skip
    while k < len(out) - 1:
        if scene.line_ok(out[k - 1], out[k + 1], carrying):
            del out[k]
        else:
            k += 1
    return out


class Solver:
    def __init__(self, scene, res):
        self.scene, self.res = scene, res
        self._grids = {}

    def grid(self, carrying):
        if carrying not in self._grids:
            self._grids[carrying] = Grid(self.scene, self.res, carrying)
        return self._grids[carrying]

    def goal_poses(self, goal, near=None):
        arm = self.scene.arm
        pose, why = joint_goal(arm, goal)
        if why:
            return [], why
        if pose is not None:
            return [pose], ""
        return arm.ik(goal["point_cm"], near=near)

    def step(self, start, goal, carrying):
        """-> (waypoints [[e1, e2], ...], "", False) or (None, reason, collision).
        collision is True when an obstacle (within the safety margin) is what stops the step,
        False when the goal is out of reach or outside the joint ranges."""
        sc = self.scene
        with_obj = " (carrying the object)" if carrying else ""
        cands, why = self.goal_poses(goal, near=start)
        if not cands:
            return None, why, False
        gaps = sc.clearance(np.array(cands), carrying)
        cands = [c for c, g in zip(cands, gaps) if g >= sc.padding]
        if not cands:
            return None, "the goal pose is inside the {:.1f} cm safety margin: {:.1f} cm from an obstacle{}".format(
                sc.padding, float(gaps.max()), with_obj), True
        gap0 = float(sc.clearance(start, carrying)[0])
        if gap0 < sc.padding:
            return None, "the start pose is inside the {:.1f} cm safety margin: {:.1f} cm from an obstacle{}".format(
                sc.padding, gap0, with_obj), True
        cands.sort(key=lambda c: np.abs(np.subtract(c, start)).max())
        for c in cands:                                  # the plain straight move first
            if sc.line_ok(start, c, carrying):
                return [list(start), c], "", False
        grid = self.grid(carrying)
        s = grid.attach(start)
        goals = {}
        for k, c in enumerate(cands):
            ij = grid.attach(c)
            if ij is not None:
                goals.setdefault(ij, k)
        if s is None or not goals:
            return None, "start or goal is too close to an obstacle to join the {:g} deg grid: try a finer --res".format(grid.res), True
        cells, k = grid.search(s, goals)
        if cells is None:
            return None, "no route around the obstacles{}: start and goal are cut off from each other within the joint ranges".format(with_obj), True
        route = shortcut(sc, [list(start)] + [grid.pose(ij) for ij in cells] + [cands[k]], carrying)
        if route is None:
            return None, "the grid route clips an obstacle between cells: try a finer --res", True
        return route, "", False


# ----------------------------------------------------------------------------------------
# Solve + simulate
# ----------------------------------------------------------------------------------------
def joint_goal(arm, goal):
    """{"home": true} or {"joints_deg": [...]} -> (pose, ""); a point goal -> (None, "");
    a wrong one -> (None, reason)."""
    if goal.get("home"):
        return [0.0] * arm.n, ""
    if "joints_deg" in goal:
        pose = [float(v) for v in goal["joints_deg"]]
        if len(pose) != arm.n:
            return None, "joints_deg {} gives {} joint(s), the arm has {} ({})".format(
                pose, len(pose), arm.n, ", ".join(arm.joints))
        if not arm.in_range(pose):
            return None, "joints ({}) are outside the ranges ({})".format(
                arm.pose_str(pose), ", ".join("{} {:.0f}..{:.0f}".format(p, *r) for p, r in zip(arm.joints, arm.ranges)))
        return pose, ""
    return None, ""


def resolve_start(arm, mission):
    s = mission["start"]
    pose, why = joint_goal(arm, s)
    if why or pose is not None:
        return pose, ("start: " + why) if why else ""
    cands, why = arm.ik(s["point_cm"])
    return (cands[0], "") if cands else (None, "start: " + why)


def slop_margin(arm):
    """What the slop adds to the outline at full stretch, cm: (first link, last link)."""
    d = arm.slop_rad()
    L = arm.link_lengths()
    L[-1] += arm.geometry["tool_extra_cm"]
    out = []
    for k in range(arm.n):
        out.append(sum(sum(L[j:k + 1]) * d[j] for j in range(k + 1)))
    return out[0], out[-1]


def solve(arm, mission, res=1.0, gripper_s=GRIPPER_S, dt=0.05, slop=True):
    """-> (result, solver). result: status ok / refused, reason, collision, steps, duration_s."""
    scene = Scene(arm, mission, slop)
    solver = Solver(scene, res)
    dps = mission["dps"]
    pose, why = resolve_start(arm, mission)
    steps, t, status = [], 0.0, "ok"
    if pose is None:
        return {"status": "refused", "reason": why, "collision": False, "steps": [], "duration_s": 0.0}, solver
    for st in mission["steps"]:
        route, why, hit = solver.step(pose, st["goal"], st["carrying"])
        rec = {"name": st["name"], "goal": st["goal"], "action": st["action"], "carrying": st["carrying"]}
        if route is None:
            rec.update(status="refused", reason=why, collision=hit)
            steps.append(rec)
            status = "refused"
            break
        wps, samples = [[t] + route[0]], []
        for a, b in zip(route, route[1:]):
            dur = float(np.abs(np.subtract(b, a)).max()) / dps
            n = max(2, int(math.ceil(dur / dt)) + 1)
            samples.append(np.linspace(a, b, n))
            t += dur
            wps.append([t] + list(b))
        samp = np.vstack(samples) if samples else np.atleast_2d(route[0])
        gap = float(scene.clearance(samp, st["carrying"]).min())
        grab = arm.points(samp)["grab"]
        spots = {}
        for s in arm.stalls_hit(samp):
            key = (s["port"], tuple(s["stopped_at"]))
            spots[key] = spots.get(key, 0) + 1
        warnings = ["passes where the real arm stalled: motor {} stopped at ({}) ({} time{})".format(
            port, arm.pose_str(stop), n, "" if n == 1 else "s") for (port, stop), n in spots.items()]
        rec.update(status="ok", reason="", collision=gap < scene.padding,   # re-check of the sampled motion
                   warnings=warnings, waypoints=_round(wps), moves=len(route) - 1,
                   min_clearance_cm=None if math.isinf(gap) else round(gap, 2),
                   grab_end_cm=_round(grab[-1].tolist()), grab_path_cm=_round(grab[::max(1, len(grab) // 60)].tolist()))
        if "point_cm" in st["goal"]:
            rec["goal_error_cm"] = round(float(np.hypot(*(grab[-1] - st["goal"]["point_cm"]))), 3)
        steps.append(rec)
        pose = list(route[-1])
        if st["action"]:
            t += gripper_s
    return {"status": status, "reason": "" if status == "ok" else steps[-1]["reason"],
            "collision": any(s["collision"] for s in steps),
            "steps": steps, "duration_s": round(t, 3)}, solver


def _round(x, nd=3):
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return round(float(x), nd)


def report(result, arm):
    lines = []
    for s in result["steps"]:
        if s["status"] == "ok":
            gap = "no obstacles" if s["min_clearance_cm"] is None else "closest {:.1f} cm".format(s["min_clearance_cm"])
            end = s["waypoints"][-1]
            lines.append("GO       {:<10} {} move{} to ({}) by t={:.1f} s, {}{}".format(
                s["name"], s["moves"], "" if s["moves"] == 1 else "s", arm.pose_str(end[1:]), end[0], gap,
                ", then " + s["action"] if s["action"] else ""))
            lines += ["  CAUTION {}".format(w) for w in s.get("warnings", [])]
        else:
            lines.append("REFUSED  {:<10} {}".format(s["name"], s["reason"]))
    if result["status"] != "ok" and not result["steps"]:
        lines.append("REFUSED  " + result["reason"])
    lines.append("{}: {:.1f} s".format("mission OK" if result["status"] == "ok" else "mission REFUSED",
                                       result["duration_s"]))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------
# Picture
# ----------------------------------------------------------------------------------------
def plot(arm, mission, result, solver, path=None, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    fig, (cs, tb) = plt.subplots(1, 2, figsize=(13, 6))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    if arm.n == 2:      # the whole joint space fits in a picture
        grid = solver.grid(False)
        (lo1, hi1), (lo2, hi2) = arm.ranges
        cs.imshow(~grid.free.T, origin="lower", extent=[lo1, hi1, lo2, hi2], cmap="Greys", vmin=0, vmax=2.5, aspect="auto")
        cs.set(xlabel="{} (encoder deg)".format(arm.label(0)), ylabel="{} (encoder deg)".format(arm.label(1)),
               title="joint space: grey = closer than {:.1f} cm (not carrying)".format(mission["padding_cm"]))
    else:               # more joints: each joint over time
        cs.set(xlabel="time (s)", ylabel="encoder deg", title="joints over time ({} joints)".format(arm.n))

    tb.set_aspect("equal")
    tb.invert_yaxis()   # as the camera sees it
    title = "table: {}".format(mission["name"])
    if solver.scene.slop and arm.slop_deg:
        title += "\n(arm drawn where the encoders say; planned with its outline widened up to {:.0f} cm for slop)".format(
            slop_margin(arm)[1])
    tb.set(xlabel="table x (cm)", ylabel="table y (cm)", title=title)
    pad = mission["padding_cm"]
    for ob in mission["obstacles"]:
        c = np.asarray(ob["center_cm"])
        if ob["type"] == "circle":
            tb.add_patch(Circle(c, ob["radius_cm"], color="0.4"))
            tb.add_patch(Circle(c, ob["radius_cm"] + pad, fill=False, ls="--", color="0.4"))
        else:
            yaw = math.radians(ob["yaw_deg"])
            R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            hx, hy = (0.5 * s for s in ob["size_cm"])
            corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
            tb.add_patch(Polygon(c + corners @ R.T, color="0.4"))
            tb.add_patch(Polygon(c + (corners + np.sign(corners) * pad) @ R.T, fill=False, ls="--", color="0.4"))
        tb.annotate(ob["name"], c, ha="center", va="center", color="w", fontsize=8)
    tb.plot(*arm.base, "ks")

    for k, s in enumerate(result["steps"]):
        col = colours[k % len(colours)]
        if "point_cm" in s["goal"]:
            tb.plot(*s["goal"]["point_cm"], "x", color=col, ms=10, mew=2)
        if s["status"] != "ok":
            tb.plot([], [], "x", color=col, label="{}: REFUSED".format(s["name"]))
            continue
        w = np.array(s["waypoints"])
        if arm.n == 2:
            cs.plot(w[:, 1], w[:, 2], "-o", color=col, ms=3, label=s["name"])
        else:
            for k in range(arm.n):
                cs.plot(w[:, 0], w[:, k + 1], ["-o", "-s", "-^", "-v", "-d"][k % 5], color=col, ms=3,
                        label="{}: motor {}".format(s["name"], arm.joints[k]))
        for e in w[:, 1:]:
            xy = arm.skeleton(e)
            tb.plot(xy[:, 0], xy[:, 1], "-", color=col, alpha=0.35, lw=3)
        g = np.array(s["grab_path_cm"])
        tb.plot(g[:, 0], g[:, 1], "-", color=col, label=s["name"] + (" (carrying)" if s["carrying"] else ""))
    cs.legend(loc="best", fontsize=8)
    tb.legend(loc="best", fontsize=8)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
        print("wrote", path)
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mission")
    ap.add_argument("--obstacles", action="append", default=[], help="extra obstacle file (repeatable)")
    ut.add_arm_args(ap)
    ap.add_argument("--res", type=float, default=1.0,
                    help="joint-space grid step, deg (default 1; coarser automatically with more joints)")
    ap.add_argument("--dps", type=float, help="joint speed, deg/s (default: the mission's)")
    ap.add_argument("--gripper-s", type=float, default=GRIPPER_S, help="time allowed per open / close")
    ap.add_argument("--no-slop", action="store_true",
                    help="plan as if the links were exactly where the encoders say (ignore the measured slop)")
    ap.add_argument("-o", "--output", help="solution file (default simulator/solutions/solution_<time>.json)")
    ap.add_argument("--plot", help="save a picture of the solution (PNG)")
    ap.add_argument("--show", action="store_true", help="open the picture in a window")
    args = ap.parse_args()

    arm = ut.arm_from_args(args)
    try:
        mission = mt.load_mission(args.mission, args.obstacles)
    except mt.MissionError as e:
        raise SystemExit("error: {}".format(e))
    if args.dps:
        mission["dps"] = args.dps
    print(arm.describe())
    print(mt.describe(mission))
    if arm.slop_deg and not args.no_slop:
        m1, m2 = slop_margin(arm)
        print("slop      outline widened by {:.1f} cm (first link) .. {:.1f} cm (last link, stretched out), "
              "on top of the {:.1f} cm padding".format(m1, m2, mission["padding_cm"]))
    elif arm.slop_deg:
        print("slop      IGNORED (--no-slop): plans assume the links are where the encoders say")
    print()

    result, solver = solve(arm, mission, args.res, args.gripper_s, slop=not args.no_slop)
    print(report(result, arm))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    sol = {"format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "status": result["status"], "reason": result["reason"], "collision": result["collision"],
           "duration_s": result["duration_s"],
           "mission": mission, "arm": arm.as_dict(), "joint_names": arm.names,
           "dps": mission["dps"], "gripper_s": args.gripper_s, "resolution_deg": args.res,
           "slop_used": bool(arm.slop_deg) and not args.no_slop,
           "steps": result["steps"]}
    out = Path(args.output) if args.output else SOLUTIONS / "solution_{}.json".format(stamp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sol, indent=1))
    print("wrote", out)
    if args.plot or args.show:
        plot(arm, mission, result, solver, args.plot, args.show)
    sys.exit(0 if result["status"] == "ok" else 2)


if __name__ == "__main__":
    main()
