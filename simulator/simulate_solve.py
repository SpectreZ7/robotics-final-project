#!/usr/bin/env python3
"""Solve a mission for the learned arm and simulate it before the robot moves.

    python simulator/simulate_solve.py simulator/missions/example_mission.json
    python simulator/simulate_solve.py MISSION --obstacles seen_today.json --plot sim.png
    python simulator/simulate_solve.py MISSION --model data/arm_model_bad_fit_20261204_1621.json --show

The arm is whatever the robot learned about itself (URDF_translator.py): any number of
joints, on any motor ports. Planner (--planner):
  collide (default) knowthyself/collide.py, what lab/chain_pick_place.py runs on the robot
          (collide_bridge.py): the arm as capsules round its learned skeleton (links
          --link-radius 3.5 cm, jaws 3 cm past the grab point, the carried object), every
          obstacle as capsules, the joint ranges less half the slop at each end; straight
          joint move if it is clear, else a joint-space grid search (2 deg, coarser for 3
          joints) with every step checked, shortcut; near an obstacle each move is cut into
          small steps (collide.steps) so joints not arriving together cannot cut a corner.
  sim     the simulator's own: the outline widened for the slop, the full joint ranges,
          a --res deg grid (kept for comparison).
For every step:
  1. goal -> joint poses: a table point becomes the joint poses that put the GRAB POINT
     there, inside the joint ranges; "home" = all encoders 0; or explicit encoder degrees,
     one per joint.
  2. route: a path that keeps the whole arm (links, jaws, and the object while it is
     carried) at least padding_cm from every obstacle, in straight joint-space moves.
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
DEG = math.pi / 180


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
    """Distance from each segment to the obstacle's outline (negative = inside a circle or capsule)."""
    if ob["type"] in ("capsule", "markers"):     # their capsules (collide_bridge.obstacles_of)
        import collide_bridge as kb
        return np.min([kb.COLLIDE.seg_seg(P, Q, np.asarray(k["a_cm"], float), np.asarray(k["b_cm"], float)) - k["radius_cm"]
                       for k in ob["capsules"]], axis=0)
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
        if any(ob["type"] in ("capsule", "markers") for ob in self.obstacles):
            import collide_bridge as kb
            kb.obstacles_of(mission)        # notes each one's capsules in ob["capsules"]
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
    """The simulator's own planner (--planner sim)."""
    name = "sim"

    def __init__(self, scene, res):
        self.scene, self.res = scene, res
        self.margin = scene.padding
        self._grids = {}

    def clearance(self, enc, carrying):
        return self.scene.clearance(enc, carrying)

    def free_map(self):
        """(encoder axes per joint, free) of the not-carrying grid."""
        g = self.grid(False)
        return g.axes, g.free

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
        """-> (waypoints [[e1, e2], ...], "", False, moves) or (None, reason, collision, 0).
        collision is True when an obstacle (within the safety margin) is what stops the step,
        False when the goal is out of reach or outside the joint ranges."""
        sc = self.scene
        with_obj = " (carrying the object)" if carrying else ""
        cands, why = self.goal_poses(goal, near=start)
        if not cands:
            return None, why, False, 0
        gaps = sc.clearance(np.array(cands), carrying)
        cands = [c for c, g in zip(cands, gaps) if g >= sc.padding]
        if not cands:
            return None, "the goal pose is inside the {:.1f} cm safety margin: {:.1f} cm from an obstacle{}".format(
                sc.padding, float(gaps.max()), with_obj), True, 0
        gap0 = float(sc.clearance(start, carrying)[0])
        if gap0 < sc.padding:
            return None, "the start pose is inside the {:.1f} cm safety margin: {:.1f} cm from an obstacle{}".format(
                sc.padding, gap0, with_obj), True, 0
        cands.sort(key=lambda c: np.abs(np.subtract(c, start)).max())
        for c in cands:                                  # the plain straight move first
            if sc.line_ok(start, c, carrying):
                return [list(start), c], "", False, 1
        grid = self.grid(carrying)
        s = grid.attach(start)
        goals = {}
        for k, c in enumerate(cands):
            ij = grid.attach(c)
            if ij is not None:
                goals.setdefault(ij, k)
        if s is None or not goals:
            return None, "start or goal is too close to an obstacle to join the {:g} deg grid: try a finer --res".format(grid.res), True, 0
        cells, k = grid.search(s, goals)
        if cells is None:
            return None, "no route around the obstacles{}: start and goal are cut off from each other within the joint ranges".format(with_obj), True, 0
        route = shortcut(sc, [list(start)] + [grid.pose(ij) for ij in cells] + [cands[k]], carrying)
        if route is None:
            return None, "the grid route clips an obstacle between cells: try a finer --res", True, 0
        return route, "", False, len(route) - 1


class CollideSolver:
    """knowthyself/collide.py, the planner the robot runs (--planner collide)."""
    name = "collide"

    def __init__(self, arm, mission, res=2.0):
        import collide_bridge as kb
        self.kb, self.arm, self.res = kb, arm, res
        self.body = kb.body_of(arm, mission)
        self.chain = self.body.chain
        self.obstacles = kb.obstacles_of(mission)
        self.margin = mission["padding_cm"]

    def clearance(self, enc, carrying):
        Q = self.chain.q_from_enc(np.atleast_2d(np.asarray(enc, float)))
        return self.body.clearance(Q, self.obstacles, carrying)

    def free_map(self):
        axes, free = self.kb.free_map(self.body, self.obstacles, self.margin, False, self.res)
        enc = [(ax - o) / (sl * DEG) for ax, o, sl in zip(axes, self.chain.offset, self.chain.slope)]
        return enc, free

    def step(self, start, goal, carrying):
        """-> (waypoints in encoder deg, "", False, planned moves) or (None, reason, collision, 0)."""
        kb, ch = self.kb, self.chain
        with_obj = " (carrying the object)" if carrying else ""
        pose, why = joint_goal(self.arm, goal)
        if why:
            return None, why, False, 0
        q0 = ch.q_from_enc(start)
        if pose is not None:
            path, why = kb.plan(self.body, self.obstacles, q0, self.margin, carrying,
                                q_goal=ch.q_from_enc(pose), res_deg=self.res)
        else:
            path, why = kb.plan(self.body, self.obstacles, q0, self.margin, carrying,
                                point=goal["point_cm"], res_deg=self.res)
        if path is None:
            if why.startswith("out of reach"):
                cands, why2 = self.arm.ik(goal["point_cm"])
                if not cands:
                    return None, why2, False, 0
                lo, hi = kb.COLLIDE.bounds(ch)
                ends = np.sort(np.stack([ch.enc_from_q(lo), ch.enc_from_q(hi)]), axis=0)
                keep = ", ".join("{} {:.0f}..{:.0f}".format(p, a, b) for p, a, b in zip(ch.joints, *ends))
                return None, "out of reach inside the joint ranges less half the slop at each end ({})".format(keep), False, 0
            return None, why + with_obj, True, 0
        route = [list(map(float, ch.enc_from_q(q))) for q in kb.refine(self.body, self.obstacles, path, carrying)]
        # the planner starts from the start clipped into its ranges: the robot starts where it is
        if np.abs(np.subtract(route[0], start)).max() > 0.05:
            route.insert(0, list(start))
        else:
            route[0] = list(start)
        return route, "", False, len(path) - 1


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


def make_solver(arm, mission, planner="collide", res=None, slop=True):
    if planner == "collide":
        return CollideSolver(arm, mission, res or 2.0)
    return Solver(Scene(arm, mission, slop), res or 1.0)


def solve(arm, mission, res=None, gripper_s=GRIPPER_S, dt=0.05, slop=True, planner="collide"):
    """-> (result, solver). result: status ok / refused, reason, collision, steps, duration_s."""
    solver = make_solver(arm, mission, planner, res, slop)
    dps = mission["dps"]
    pose, why = resolve_start(arm, mission)
    steps, t, status = [], 0.0, "ok"
    if pose is None:
        return {"status": "refused", "reason": why, "collision": False, "steps": [], "duration_s": 0.0}, solver
    for st in mission["steps"]:
        route, why, hit, moves = solver.step(pose, st["goal"], st["carrying"])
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
        gap = float(solver.clearance(samp, st["carrying"]).min())
        grab = arm.points(samp)["grab"]
        spots = {}
        for s in arm.stalls_hit(samp):
            key = (s["port"], tuple(s["stopped_at"]))
            spots[key] = spots.get(key, 0) + 1
        warnings = ["passes where the real arm stalled: motor {} stopped at ({}) ({} time{})".format(
            port, arm.pose_str(stop), n, "" if n == 1 else "s") for (port, stop), n in spots.items()]
        rec.update(status="ok", reason="", collision=gap < solver.margin - 0.05,   # re-check of the sampled motion
                   warnings=warnings, waypoints=_round(wps), moves=moves, steps=len(route) - 1,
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
            n_steps = s.get("steps", s["moves"])
            lines.append("GO       {:<10} {} move{}{} to ({}) by t={:.1f} s, {}{}".format(
                s["name"], s["moves"], "" if s["moves"] == 1 else "s",
                " (run in {} steps: collide.steps)".format(n_steps) if n_steps > s["moves"] else "",
                arm.pose_str(end[1:]), end[0], gap,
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
def obstacle_outlines(ob, pad=0.0):
    """Table outlines (closed point lists) of an obstacle, grown by pad cm."""
    c = np.asarray(ob["center_cm"], float)
    if ob["type"] == "circle":
        t = np.linspace(0, 2 * math.pi, 49)
        return [c + (ob["radius_cm"] + pad) * np.c_[np.cos(t), np.sin(t)]]
    if ob["type"] == "box":
        yaw = math.radians(ob["yaw_deg"])
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        hx, hy = (0.5 * v + pad for v in ob["size_cm"])
        return [c + np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy], [hx, hy]]) @ R.T]
    import collide_bridge as kb
    caps = ob.get("capsules") or [{"a_cm": a.a, "b_cm": a.b, "radius_cm": a.r} for a in kb.capsules_of(ob)]
    return [kb.capsule_outline(k["a_cm"], k["b_cm"], k["radius_cm"] + pad) for k in caps]


def plot(arm, mission, result, solver, path=None, show=False, reach=True):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Polygon

    fig, (cs, tb) = plt.subplots(1, 2, figsize=(13, 6))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    if arm.n == 2:      # the whole joint space fits in a picture
        axes, free = solver.free_map()
        cs.set_facecolor("#f6d6d6")       # outside the grid: the ends of the ranges the planner keeps off
        cs.pcolormesh(axes[0], axes[1], (~free).T.astype(float), cmap="Greys", vmin=0, vmax=2.5, shading="nearest")
        cs.set(xlim=arm.ranges[0], ylim=arm.ranges[1],
               xlabel="{} (encoder deg)".format(arm.label(0)), ylabel="{} (encoder deg)".format(arm.label(1)),
               title="joint space: grey = closer than {:.1f} cm (not carrying){}".format(
                   mission["padding_cm"], "\npink: the ends of the ranges kept off (half the slop)" if solver.name == "collide" else ""))
    else:               # more joints: each joint over time
        cs.set(xlabel="time (s)", ylabel="encoder deg", title="joints over time ({} joints)".format(arm.n))

    tb.set_aspect("equal")
    title = "table: {}  (planner: {})".format(mission["name"], solver.name)
    if solver.name == "sim" and solver.scene.slop and arm.slop_deg:
        title += "\n(arm drawn where the encoders say; planned with its outline widened up to {:.0f} cm for slop)".format(
            slop_margin(arm)[1])
    tb.set(xlabel="table x (cm)", ylabel="table y (cm)", title=title)

    if reach and solver.name == "collide":     # knowthyself/reachmap.py: where the object can go
        import collide_bridge as kb
        start = result["steps"][0]["waypoints"][0][1:] if result["steps"] and result["steps"][0].get("waypoints") \
            else [0.0] * arm.n
        reg = kb.region(arm, solver.obstacles, solver.chain.q_from_enc(start), solver.body, solver.margin, cell_cm=0.5)
        reachm = reg.masks["reach"]
        clear = reg.masks.get("clear", reachm)
        img = np.zeros(reachm.shape, int)
        img[reachm] = 1
        img[clear] = 2
        ext = [reg.lo_cm[0] - reg.cell / 2, reg.lo_cm[0] + (reachm.shape[1] - 0.5) * reg.cell,
               reg.lo_cm[1] - reg.cell / 2, reg.lo_cm[1] + (reachm.shape[0] - 0.5) * reg.cell]
        tb.imshow(np.ma.masked_equal(img, 0), origin="lower", extent=[ext[0], ext[1], ext[2], ext[3]],
                  cmap=ListedColormap(["#ffb000", "#3cc83c"]), vmin=1, vmax=2, alpha=0.25, interpolation="nearest")
        tb.plot([], [], "s", color="#3cc83c", alpha=0.5, label="reach, clear from the start")
        if "clear" in reg.masks:
            tb.plot([], [], "s", color="#ffb000", alpha=0.5, label="reach, not clear")

    pad = mission["padding_cm"]
    for ob in mission["obstacles"]:
        for out in obstacle_outlines(ob):
            tb.add_patch(Polygon(out, closed=True, color="0.4"))
        for out in obstacle_outlines(ob, pad):
            tb.add_patch(Polygon(out, closed=True, fill=False, ls="--", color="0.4"))
        for m in ob.get("markers", []):
            tb.plot(*m["xy_cm"], "w+", ms=6)
        tb.annotate(ob["name"], ob["center_cm"], ha="center", va="center", color="w", fontsize=8)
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
            for j in range(arm.n):
                cs.plot(w[:, 0], w[:, j + 1], ["-o", "-s", "-^", "-v", "-d"][j % 5], color=col, ms=3,
                        label="{}: motor {}".format(s["name"], arm.joints[j]))
        for e in w[::max(1, len(w) // 12), 1:].tolist() + [w[-1, 1:].tolist()]:   # at most ~12 poses a step
            xy = arm.skeleton(e)
            tb.plot(xy[:, 0], xy[:, 1], "-", color=col, alpha=0.35, lw=3)
        g = np.array(s["grab_path_cm"])
        tb.plot(g[:, 0], g[:, 1], "-", color=col, label=s["name"] + (" (carrying)" if s["carrying"] else ""))
    tb.autoscale_view()
    if not tb.yaxis_inverted():
        tb.invert_yaxis()   # as the camera sees it
    cs.legend(loc="best", fontsize=8)
    tb.legend(loc="best", fontsize=7)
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
    ap.add_argument("--planner", choices=("collide", "sim"), default="collide",
                    help="collide: knowthyself/collide.py, what the robot runs (default); sim: the simulator's own")
    ap.add_argument("--res", type=float,
                    help="joint-space grid step, deg (default 2 for collide, 1 for sim; coarser automatically with more joints)")
    ap.add_argument("--dps", type=float, help="joint speed, deg/s (default: the mission's)")
    ap.add_argument("--gripper-s", type=float, default=GRIPPER_S, help="time allowed per open / close")
    ap.add_argument("--no-slop", action="store_true",
                    help="(--planner sim) plan as if the links were exactly where the encoders say")
    ap.add_argument("-o", "--output", help="solution file (default simulator/solutions/solution_<time>.json)")
    ap.add_argument("--plot", help="save a picture of the solution (PNG)")
    ap.add_argument("--no-reach", action="store_true", help="leave the reach map out of the picture")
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
    result, solver = solve(arm, mission, args.res, args.gripper_s, slop=not args.no_slop, planner=args.planner)
    if solver.name == "collide":
        b = solver.body
        print("planner   knowthyself/collide.py: links {:.1f} cm either side, jaws {:.1f} cm past the grab point, "
              "object r {:.1f} cm, {:.1f} cm clear; joint ranges less half the slop ({})".format(
                  b.link_r, b.jaw_cm, b.object_r, solver.margin,
                  " / ".join("{:.1f}".format(v / 2) for v in (arm.slop_deg or [0.0] * arm.n)) + " deg"))
        for o in solver.obstacles:
            if o.ids:
                print("          {}".format(o))
    elif arm.slop_deg and not args.no_slop:
        m1, m2 = slop_margin(arm)
        print("planner   simulator's own; slop: outline widened by {:.1f} cm (first link) .. {:.1f} cm (last link, "
              "stretched out), on top of the {:.1f} cm padding".format(m1, m2, mission["padding_cm"]))
    elif arm.slop_deg:
        print("planner   simulator's own; slop IGNORED (--no-slop): plans assume the links are where the encoders say")
    print()
    print(report(result, arm))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    sol = {"format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "status": result["status"], "reason": result["reason"], "collision": result["collision"],
           "duration_s": result["duration_s"],
           "mission": mission, "arm": arm.as_dict(), "joint_names": arm.names,
           "dps": mission["dps"], "gripper_s": args.gripper_s, "resolution_deg": solver.res,
           "planner": solver.name,
           "slop_used": bool(arm.slop_deg) and (solver.name == "collide" or not args.no_slop),
           "steps": result["steps"]}
    if solver.name == "collide":
        sol["body"] = {"link_radius_cm": solver.body.link_r, "jaw_cm": solver.body.jaw_cm,
                       "object_radius_cm": solver.body.object_r, "gripper_width_cm": 2 * solver.body.grip_r}
    out = Path(args.output) if args.output else SOLUTIONS / "solution_{}.json".format(stamp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sol, indent=1))
    print("wrote", out)
    if args.plot or args.show:
        plot(arm, mission, result, solver, args.plot, args.show, reach=not args.no_reach)
    sys.exit(0 if result["status"] == "ok" else 2)


if __name__ == "__main__":
    main()
