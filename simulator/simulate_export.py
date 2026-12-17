#!/usr/bin/env python3
"""A solved mission (simulate_solve.py) -> the files the robot side runs.

    python simulator/simulate_export.py                                   # newest solution
    python simulator/simulate_export.py simulator/solutions/solution_X.json
    python simulator/simulate_export.py SOLUTION --no-trajectory          # robot plan only

Writes
  1. simulator/exports/robot_plan_<time>.json, for the laptop + brick/server.py route the rest
     of the project uses. An ordered list of brick ops in ENCODER degrees on the real ports:
         {"op": "move_many", "targets": {"D": -12, "C": 85}, "dps": 30}
         {"op": "wait", "ports": ["D", "C"], "timeout": 9.0}
         {"op": "gripper", "action": "close"}        (knowthyself.gripper.Gripper, not a server op)
         {"op": "note", "text": "step pick"}         (for the log only)
     A player sends the move_many / wait ops with knowthyself.brick_client.Brick.call(**op),
     runs Gripper.open() / close() for the gripper ops, and prints the notes.
  2. simulator/ev3/trajectory.json, the ev3-arm-trajectory/1 file ev3/main.py (Pybricks) plays,
     sampled every --dt. main.py cannot run the gripper: the actions are listed under
     "actions" and the arm holds still for their duration.

Only solutions whose every step is GO are exported.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

SIM = Path(__file__).resolve().parent
ROOT = SIM.parent
SOLUTIONS = SIM / "solutions"
EXPORTS = SIM / "exports"
TRAJECTORY = SIM / "ev3" / "trajectory.json"
ARM_CONFIG = SIM / "ev3" / "arm_config.py"
GRIPPER_CONFIG = ROOT / "config" / "gripper.json"
PLAN_FORMAT = "ev3-robot-plan/1"

sys.path.insert(0, str(SIM / "ros2_ws" / "src" / "ev3_arm_tools"))
from ev3_arm_tools.trajectory_io import FORMAT as TRAJ_FORMAT, resample  # noqa: E402  (pure Python, no ROS)


def newest_solution():
    files = sorted(SOLUTIONS.glob("solution_*.json"))
    if not files:
        raise SystemExit("no solutions in {}: run simulate_solve.py first".format(SOLUTIONS))
    return files[-1]


def load_solution(path):
    sol = json.loads(Path(path).read_text())
    if sol.get("format") != "ev3-solution/1":
        raise SystemExit("{} is not an ev3-solution/1 file".format(path))
    return sol


def collision_verdict(sol):
    """Did the simulation find a collision? -> (True/False, detail lines).
    A collision = some part of the arm (or the carried object) would come closer to an
    obstacle than the mission's safety margin. Out of reach / outside the joint ranges is
    a refusal, but not a collision."""
    pad = sol["mission"]["padding_cm"]
    hit = []
    for s in sol["steps"]:
        if "collision" in s:
            collided = s["collision"]
        else:   # solution written before the collision flag existed
            collided = s["status"] != "ok" and ("safety margin" in s["reason"] or "obstacle" in s["reason"])
        if collided:
            hit.append("step {}: {}".format(s["name"], s["reason"] or "the simulated motion comes closer than "
                                            "{:.1f} cm to an obstacle".format(pad)))
    if hit:
        return True, hit
    gaps = [s["min_clearance_cm"] for s in sol["steps"] if s.get("min_clearance_cm") is not None]
    if not sol["mission"]["obstacles"]:
        return False, ["no obstacles in the mission"]
    if sol.get("planner") == "collide":
        slop = ", planned with knowthyself/collide.py (joint ranges less half the slop)"
    else:
        slop = (", outline widened for the joints' slop" if sol.get("slop_used")
                else ", slop NOT included" if sol["arm"].get("slop_deg") else "")
    return False, ["closest the arm gets to an obstacle: {:.1f} cm (safety margin {:.1f} cm{})".format(min(gaps), pad, slop)
                   if gaps else "no simulated motion to check"]


def arm_ports(sol):
    a = sol["arm"]
    return list(a.get("joints") or a["ports"])


def robot_plan(sol, settle_s=5.0):
    ports = arm_ports(sol)
    dps = sol["dps"]
    gripper = sol["arm"].get("gripper")
    if gripper is None and GRIPPER_CONFIG.exists():
        gripper = json.loads(GRIPPER_CONFIG.read_text()).get("port")
    ops = []
    for s in sol["steps"]:
        ops.append({"op": "note", "text": "step {}".format(s["name"])})
        w = s["waypoints"]
        for (t0, *a), (t1, *b) in zip(w, w[1:]):
            ops.append({"op": "move_many", "targets": {p: int(round(v)) for p, v in zip(ports, b)}, "dps": dps})
            ops.append({"op": "wait", "ports": ports, "timeout": round(t1 - t0 + settle_s, 1)})
        if s["action"]:
            ops.append({"op": "gripper", "action": s["action"]})
    first = sol["steps"][0]["waypoints"][0][1:]
    return {
        "format": PLAN_FORMAT,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mission": sol["mission"]["name"],
        "model": sol["arm"]["source"],
        "joints": {n: p for n, p in zip(sol["joint_names"], ports)},
        "gripper_port": gripper,
        "dps": dps,
        "units": "encoder deg from home",
        "start_deg": {p: round(v, 1) for p, v in zip(ports, first)},
        "ranges_deg": {p: r for p, r in zip(ports, sol["arm"]["ranges"])},
        "duration_s": sol["duration_s"],
        "ops": ops,
    }


def trajectory(sol, dt):
    """Joint-side degrees (|slope| * encoder), the convention of trajectory.json / the URDF."""
    a = sol["arm"]
    g = [abs(v) for v in a["slope"]] if "slope" in a else [a["g1"], a["g2"]]
    times, rows, actions = [], [], []
    for s in sol["steps"]:
        for t, *e in s["waypoints"]:
            q = [gi * v for gi, v in zip(g, e)]
            if times and abs(t - times[-1]) < 1e-9:
                continue
            times.append(t)
            rows.append(q)
        if s["action"]:
            actions.append({"t": s["waypoints"][-1][0], "gripper": s["action"], "duration_s": sol["gripper_s"]})
    pts = [[round(p[0], 4)] + [round(v, 3) for v in p[1:]] for p in resample(times, rows, dt)]
    return {"format": TRAJ_FORMAT, "joint_names": sol["joint_names"], "units": "deg", "dt": dt,
            "duration": pts[-1][0], "points": pts, "actions": actions,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "mission": sol["mission"]["name"]}


def check_arm_config(sol):
    """Warn where ev3/main.py's wiring disagrees with the arm the solution was made for."""
    if not ARM_CONFIG.exists():
        return []
    text = ARM_CONFIG.read_text()
    warn = []
    ports = re.findall(r'"port":\s*Port\.([A-D])', text)
    want = arm_ports(sol)
    if ports[:len(want)] != want or len(ports) < len(want):
        warn.append("ev3/arm_config.py drives joints on ports {}, the learned arm has {} joint(s) on {} (base first)".format(
            ports, len(want), want))
    if "Direction.COUNTERCLOCKWISE" in text:
        warn.append("ev3/arm_config.py flips a motor (Direction.COUNTERCLOCKWISE); the solution is in raw encoder "
                    "degrees with the motor direction already applied, so main.py needs Direction.CLOCKWISE")
    return warn


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")) if path.name == "trajectory.json" else json.dumps(data, indent=1))
    tmp.replace(path)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("solution", nargs="?", help="default: the newest in simulator/solutions/")
    ap.add_argument("--plan-out", help="robot plan file (default simulator/exports/robot_plan_<time>.json)")
    ap.add_argument("--trajectory-out", default=str(TRAJECTORY), help="Pybricks playback file")
    ap.add_argument("--no-trajectory", action="store_true", help="skip the Pybricks file")
    ap.add_argument("--dt", type=float, default=0.05, help="trajectory.json sample step (s)")
    args = ap.parse_args()

    path = Path(args.solution) if args.solution else newest_solution()
    sol = load_solution(path)
    print("solution", path, "--", sol["mission"]["name"], "--", "{:.1f} s".format(sol["duration_s"]))
    collided, detail = collision_verdict(sol)
    print("Collision detected" if collided else "Collision not detected")
    for line in detail:
        print("  " + line)
    if sol["status"] != "ok":
        raise SystemExit("REFUSED ({}): nothing to export".format(sol.get("reason")))

    plan = robot_plan(sol)
    moves = sum(op["op"] == "move_many" for op in plan["ops"])
    grips = sum(op["op"] == "gripper" for op in plan["ops"])
    write(args.plan_out or EXPORTS / "robot_plan_{}.json".format(time.strftime("%Y%m%d_%H%M%S")), plan)
    print("  {} moves, {} gripper actions, start at {} (encoder deg; home = 0, 0)".format(moves, grips, plan["start_deg"]))
    for s in sol["steps"]:
        for w in s.get("warnings", []):
            print("  caution, step {}: {}".format(s["name"], w))
    if plan["gripper_port"] is None and grips:
        print("  warning: config/gripper.json not found: calibrate with lab/gripper_jog.py")

    if not args.no_trajectory:
        traj = trajectory(sol, args.dt)
        write(args.trajectory_out, traj)
        print("  {} points, {:.1f} s{}".format(len(traj["points"]), traj["duration"],
                                               ", {} gripper action(s) main.py will skip".format(len(traj["actions"]))
                                               if traj["actions"] else ""))
        for w in check_arm_config(sol):
            print("  warning:", w)


if __name__ == "__main__":
    main()
