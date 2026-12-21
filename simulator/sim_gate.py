#!/usr/bin/env python3
"""Simulate a fetch before the real arm moves (lab/chain_pick_place.py --simulate).

When the object and the destination are down, chain_pick_place hands this the arm it has
just learned, where the arm is now (encoders), the object, the destination and the
obstacles the camera sees. This turns them into a mission

    start (the encoders now) -> pick (the object, then close) -> place (the destination,
    carrying it, then open) -> home

and runs it through the simulator (simulate_solve.solve, the collide planner: the robot's
own knowthyself/collide.py with the same body, margin and object radius). The verdict:

    ok       every step planned, and the sampled motion keeps the margin everywhere:
             "Collision not detected" -> the real arm may go
    refused  a step has no way (out of reach, every way hits an obstacle), or the
             motion comes closer than the margin: the real arm stays where it is

The solution is saved like simulate_solve.py's (simulator/solutions/), so it can be
looked at again (simulate_show.py) or exported (simulate_export.py).

It only decides whether the arm may go. It never moves the arm, never talks to the brick
or the camera, and the real run plans its own motion as before.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
if str(SIM) not in sys.path:
    sys.path.append(str(SIM))

import simulate_solve as ss  # noqa: E402

SOLUTIONS = SIM / "solutions"
CLIP_DEG = 3.0            # encoders this far past a range end count as at the end (settling)


def mission_for(arm, enc_now, obj, dest, obstacles, margin, object_radius, link_radius, jaw_cm, dps,
                gripper_width=None):
    """The fetch as a mission dict (as mission_translator.load_mission makes them).
    obstacles: [(a, b, r, ids)] capsules, as chain_pick_place's AVOID["obstacles"].
    -> (mission, why): why is not "" if the start is outside the joint ranges."""
    start, why = [], ""
    for p, v, (lo, hi) in zip(arm.joints, enc_now, arm.ranges):
        v = float(v)
        if v < lo - CLIP_DEG or v > hi + CLIP_DEG:
            why = "motor {} is at {:+.0f}, outside its range {:+.0f}..{:+.0f}".format(p, v, lo, hi)
        start.append(min(max(v, lo), hi))
    obs = []
    for i, (a, b, r, ids) in enumerate(obstacles):
        a, b = [float(x) for x in a], [float(x) for x in b]
        name = "markers {}".format("-".join(str(int(m)) for m in ids)) if ids else "obstacle {}".format(i + 1)
        obs.append({"name": name, "type": "capsule", "a_cm": a, "b_cm": b, "radius_cm": float(r),
                    "center_cm": [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], "height_cm": 12.0})
    mission = {
        "name": "fetch", "source": "lab/chain_pick_place.py --simulate",
        "start": {"joints_deg": start},
        "steps": [{"name": "pick", "goal": {"point_cm": [float(v) for v in obj]}, "action": "close", "carrying": False},
                  {"name": "place", "goal": {"point_cm": [float(v) for v in dest]}, "action": "open", "carrying": True},
                  {"name": "home", "goal": {"home": True}, "action": None, "carrying": False}],
        "obstacles": obs, "padding_cm": float(margin), "dps": float(dps),
        "object_radius_cm": float(object_radius),
        "body": {"link_radius_cm": float(link_radius), "jaw_cm": float(jaw_cm)},
    }
    if gripper_width is not None:
        mission["body"]["gripper_width_cm"] = float(gripper_width)
    return mission, why


def check(arm, enc_now, obj, dest, obstacles, margin, object_radius, link_radius, jaw_cm, dps, save=True,
          gripper_width=None):
    """Simulate the fetch. -> verdict dict:
       ok (bool), verdict (one line), reason, report (lines), steps (the solution's),
       duration_s, closest_cm, solution (path or None)."""
    mission, why = mission_for(arm, enc_now, obj, dest, obstacles, margin, object_radius, link_radius, jaw_cm, dps,
                               gripper_width)
    if why:
        return {"ok": False, "verdict": "REFUSED: " + why, "reason": why, "report": [], "steps": [],
                "duration_s": 0.0, "closest_cm": None, "solution": None}
    result, solver = ss.solve(arm, mission, planner="collide")
    gaps = [s["min_clearance_cm"] for s in result["steps"] if s.get("min_clearance_cm") is not None]
    closest = min(gaps) if gaps else None
    ok = result["status"] == "ok" and not result["collision"]
    if ok:
        verdict = "Collision not detected ({}, {:.1f} s)".format(
            "no obstacles" if closest is None else "closest {:.1f} cm".format(closest), result["duration_s"])
        reason = ""
    elif result["status"] == "ok":       # planned, but the sampled motion came too close
        bad = [s for s in result["steps"] if s.get("collision")]
        reason = "the simulated motion comes {:.1f} cm from an obstacle in step {} (keeps {:.1f})".format(
            bad[0]["min_clearance_cm"], bad[0]["name"], margin)
        verdict = "COLLISION: " + reason
    else:
        bad = result["steps"][-1] if result["steps"] else {"name": "start"}
        reason = "{}: {}".format(bad["name"], result["reason"])
        verdict = ("COLLISION: " if bad.get("collision") else "REFUSED: ") + reason
    out = None
    if save:
        try:
            b = solver.body
            sol = {"format": ss.FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "status": result["status"], "reason": result["reason"], "collision": result["collision"],
                   "duration_s": result["duration_s"], "mission": mission, "arm": arm.as_dict(),
                   "joint_names": arm.names, "dps": mission["dps"], "gripper_s": ss.GRIPPER_S,
                   "resolution_deg": solver.res, "planner": solver.name,
                   "slop_used": bool(arm.slop_deg), "steps": result["steps"],
                   "body": {"link_radius_cm": b.link_r, "jaw_cm": b.jaw_cm, "object_radius_cm": b.object_r,
                            "gripper_width_cm": 2 * b.grip_r}}
            SOLUTIONS.mkdir(parents=True, exist_ok=True)
            out = SOLUTIONS / "gate_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))
            out.write_text(json.dumps(sol, indent=1))
        except Exception:           # a file not saved is no reason to change the verdict
            out = None
    return {"ok": ok, "verdict": verdict, "reason": reason, "report": ss.report(result, arm).splitlines(),
            "steps": result["steps"], "duration_s": result["duration_s"], "closest_cm": closest,
            "solution": out}


def timeline(steps, gripper_s=ss.GRIPPER_S):
    """The solution's steps -> [(t, enc, step name, carrying)] for playing it back, the
    gripper's open / close as a pause (the waypoint times already leave room for it)."""
    out = []
    for s in steps:
        if s.get("status") != "ok":
            break
        for w in s["waypoints"]:
            out.append((float(w[0]), [float(v) for v in w[1:]], s["name"], bool(s["carrying"])))
        if s.get("action"):
            t, enc = out[-1][0], out[-1][1]
            out.append((t + gripper_s, enc, s["name"], s["action"] == "close"))
    return out


def at(tl, t):
    """Encoder pose at time t along timeline() (linear between waypoints) -> (enc, name, carrying)."""
    if t <= tl[0][0]:
        return np.asarray(tl[0][1]), tl[0][2], tl[0][3]
    for (t0, e0, n0, c0), (t1, e1, n1, c1) in zip(tl, tl[1:]):
        if t <= t1:
            f = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            return np.asarray(e0) + f * (np.asarray(e1) - np.asarray(e0)), n1, c1
    return np.asarray(tl[-1][1]), tl[-1][2], tl[-1][3]
