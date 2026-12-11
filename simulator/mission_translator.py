#!/usr/bin/env python3
"""A mission file (+ any obstacle files) -> the checked, normalised problem that
simulate_solve.py works on. Can also write the obstacles for MoveIt's planning scene.

    python simulator/mission_translator.py simulator/missions/example_mission.json
    python simulator/mission_translator.py MISSION --obstacles seen_today.json
    python simulator/mission_translator.py MISSION --moveit-out simulator/generated/obstacles.json

Mission format (JSON; YAML too if PyYAML is installed). Positions in TABLE cm, the camera
frame (from corner marker 0: x towards 1, y towards 2). Joint poses in ENCODER degrees from
home, one per joint, in the order the learned arm lists its motors (URDF_translator.py --list).
A mission does not depend on the arm's layout: use point goals and "home" and it runs on a
2-joint or a 3-joint arm alike.

{
  "format": "ev3-mission/1",
  "name": "cup to the left",
  "start": {"home": true},                                 (optional, default home)
  "steps": [
    {"name": "pick",  "goal": {"point_cm": [40.0, 32.0]}, "then": "close"},
    {"name": "place", "goal": {"point_cm": [30.0, 45.0]}, "then": "open"},
    {"name": "home",  "goal": {"home": true}}
  ],
  "object": {"radius_cm": 3.0},     carried between "close" and "open", collision-checked
  "padding_cm": 3.0,                safety gap kept around every obstacle (default 3: the
                                    Dec 4 runs missed targets by 1-3.6 cm)
  "dps": 30,                        joint speed (deg/s) for the timing and for the robot
  "obstacles": [
    {"name": "post", "type": "box",    "center_cm": [45, 25], "size_cm": [3, 3], "height_cm": 10, "yaw_deg": 0},
    {"name": "can",  "type": "circle", "center_cm": [30, 40], "radius_cm": 3.5,  "height_cm": 12}
  ]
}

A goal is {"point_cm": [x, y]} (where the GRAB POINT must go), {"home": true} (every joint at
0, as homed), or {"joints_deg": [a, b, ...]} (encoder degrees, one per joint of THIS arm).
"then" is "open", "close" or left out. An obstacle file is {"units": "cm" | "m", "obstacles": [...]}
with the same entries; its obstacles are added to the mission's.
"""
import argparse
import json
import math
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parent
FORMAT = "ev3-mission/1"
ACTIONS = (None, "open", "close")
DEFAULTS = {"padding_cm": 3.0, "dps": 30.0, "object_radius_cm": 0.0}


class MissionError(ValueError):
    pass


def load_file(path):
    path = Path(path)
    if not path.exists():
        raise MissionError("{} does not exist".format(path))
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise MissionError("{} is YAML: pip install pyyaml, or write it as JSON".format(path))
        return yaml.safe_load(text) or {}
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise MissionError("{}: not valid JSON ({})".format(path, e))


def _pair(v, where):
    try:
        x, y = (float(a) for a in v)
    except (TypeError, ValueError):
        raise MissionError("{}: expected two numbers, got {!r}".format(where, v))
    if not (math.isfinite(x) and math.isfinite(y)):
        raise MissionError("{}: not a finite number: {!r}".format(where, v))
    return [x, y]


def _joints(v, where):
    try:
        out = [float(a) for a in v]
    except (TypeError, ValueError):
        raise MissionError("{}: expected a list of numbers (encoder deg, one per joint), got {!r}".format(where, v))
    if not out or not all(math.isfinite(a) for a in out):
        raise MissionError("{}: expected finite numbers, got {!r}".format(where, v))
    return out


def _target(spec, where):
    if not isinstance(spec, dict):
        raise MissionError("{}: expected {{\"point_cm\": [x, y]}}, {{\"home\": true}} or "
                           "{{\"joints_deg\": [a, b, ...]}}".format(where))
    keys = [k for k in ("point_cm", "joints_deg", "home") if k in spec]
    if len(keys) != 1:
        raise MissionError("{}: give exactly one of point_cm / joints_deg / home".format(where))
    if keys[0] == "home":
        if spec["home"] is not True:
            raise MissionError("{}: home must be true".format(where))
        return {"home": True}
    if keys[0] == "joints_deg":
        return {"joints_deg": _joints(spec["joints_deg"], "{}.joints_deg".format(where))}
    return {"point_cm": _pair(spec["point_cm"], "{}.point_cm".format(where))}


def _obstacle(spec, scale, where):
    if not isinstance(spec, dict):
        raise MissionError("{}: expected an object".format(where))
    kind = spec.get("type", "box")
    ob = {"name": str(spec.get("name", where)), "type": kind,
          "center_cm": [scale * v for v in _pair(spec.get("center_cm", spec.get("center")), where + ".center_cm")],
          "height_cm": scale * float(spec.get("height_cm", spec.get("height", 10.0 / scale)))}
    if kind == "box":
        size = _pair(spec.get("size_cm", spec.get("size")), where + ".size_cm")
        if min(size) <= 0:
            raise MissionError("{}: size must be positive".format(where))
        ob["size_cm"] = [scale * v for v in size]
        ob["yaw_deg"] = float(spec.get("yaw_deg", 0.0))
    elif kind == "circle":
        r = float(spec.get("radius_cm", spec.get("radius", 0.0)))
        if r <= 0:
            raise MissionError("{}: radius must be positive".format(where))
        ob["radius_cm"] = scale * r
    else:
        raise MissionError("{}: type must be box or circle, not {!r}".format(where, kind))
    return ob


def _obstacles(data, where):
    units = data.get("units", "cm")
    if units not in ("cm", "m"):
        raise MissionError("{}: units must be cm or m".format(where))
    scale = 100.0 if units == "m" else 1.0
    return [_obstacle(o, scale, "{}.obstacles[{}]".format(where, i))
            for i, o in enumerate(data.get("obstacles") or [])]


def load_mission(path, obstacle_files=()):
    """Mission file (+ obstacle files) -> dict:
    {name, source, start, steps: [{name, goal, action, carrying}], obstacles,
     padding_cm, dps, object_radius_cm}. Raises MissionError with what is wrong."""
    data = load_file(path)
    where = Path(path).name
    if data.get("format", FORMAT) != FORMAT:
        raise MissionError("{}: format {!r}, this reads {!r}".format(where, data.get("format"), FORMAT))
    steps_in = data.get("steps")
    if not steps_in:
        raise MissionError("{}: no steps".format(where))
    steps, names, carrying = [], set(), False
    for i, s in enumerate(steps_in):
        name = str(s.get("name", "step{}".format(i + 1)))
        if name in names:
            raise MissionError("{}: two steps are called {!r}".format(where, name))
        names.add(name)
        action = s.get("then")
        if action not in ACTIONS:
            raise MissionError("{}: step {!r}: then must be open, close or left out".format(where, name))
        steps.append({"name": name, "goal": _target(s.get("goal"), "{}: step {!r} goal".format(where, name)),
                      "action": action, "carrying": carrying})
        if action == "close":
            carrying = True
        elif action == "open":
            carrying = False
    obstacles = _obstacles(data, where)
    for f in obstacle_files:
        obstacles += _obstacles(load_file(f), Path(f).name)
    seen = set()
    for ob in obstacles:
        if ob["name"] in seen:
            raise MissionError("two obstacles are called {!r}".format(ob["name"]))
        seen.add(ob["name"])
    mission = {
        "name": str(data.get("name", Path(path).stem)),
        "source": str(path),
        "start": _target(data.get("start", {"home": True}), where + ": start"),
        "steps": steps,
        "obstacles": obstacles,
        "padding_cm": float(data.get("padding_cm", DEFAULTS["padding_cm"])),
        "dps": float(data.get("dps", DEFAULTS["dps"])),
        "object_radius_cm": float((data.get("object") or {}).get("radius_cm", DEFAULTS["object_radius_cm"])),
    }
    if mission["padding_cm"] < 0 or mission["dps"] <= 0 or mission["object_radius_cm"] < 0:
        raise MissionError("{}: padding_cm and object radius must be >= 0, dps > 0".format(where))
    return mission


def describe(mission):
    def tgt(t):
        k, v = next(iter(t.items()))
        if k == "home":
            return "home (every joint at 0)"
        return "grab point at ({:.1f}, {:.1f}) cm".format(*v) if k == "point_cm" else \
            "joints ({}) deg".format(", ".join("{:+.0f}".format(a) for a in v))
    lines = ["mission   {}  ({})".format(mission["name"], mission["source"]),
             "start     " + tgt(mission["start"])]
    for s in mission["steps"]:
        lines.append("step      {:<10} -> {}{}{}".format(s["name"], tgt(s["goal"]),
                                                       ", then " + s["action"] if s["action"] else "",
                                                       "  [carrying]" if s["carrying"] else ""))
    for ob in mission["obstacles"]:
        size = ("{:.1f} x {:.1f} cm, yaw {:.0f}".format(*ob["size_cm"], ob["yaw_deg"]) if ob["type"] == "box"
                else "r {:.1f} cm".format(ob["radius_cm"]))
        lines.append("obstacle  {:<10} {} at ({:.1f}, {:.1f}) cm, {}".format(ob["name"], ob["type"], *ob["center_cm"], size))
    lines.append("settings  padding {:.1f} cm, object radius {:.1f} cm, {:.0f} deg/s".format(
        mission["padding_cm"], mission["object_radius_cm"], mission["dps"]))
    return "\n".join(lines)


def to_moveit_obstacles(mission, table_z="down"):
    """Obstacles in the schema of ros2_ws/.../config/obstacles.yaml (metres, frame "world"
    of the URDF from URDF_translator.py: corner marker 0, z up). JSON is valid YAML, so
    load_obstacles reads the result as it is. Circles become their bounding boxes."""
    flip = -1.0 if table_z == "down" else 1.0
    out = []
    for ob in mission["obstacles"]:
        x, y = ob["center_cm"]
        h = ob["height_cm"]
        if ob["type"] == "box":
            sx, sy = ob["size_cm"]
            yaw = flip * ob["yaw_deg"]
        else:
            sx = sy = 2 * ob["radius_cm"]
            yaw = 0.0
        out.append({"name": ob["name"], "position": [x / 100, flip * y / 100, h / 200],
                    "size": [sx / 100, sy / 100, h / 100], "yaw_deg": yaw})
    return {"frame": "world", "padding": mission["padding_cm"] / 100, "obstacles": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mission")
    ap.add_argument("--obstacles", action="append", default=[], help="extra obstacle file (repeatable)")
    ap.add_argument("--moveit-out", help="also write the obstacles for ros2 run ev3_arm_tools load_obstacles")
    ap.add_argument("--table-z", choices=("down", "up"), default="down", help="as in URDF_translator.py")
    args = ap.parse_args()
    try:
        mission = load_mission(args.mission, args.obstacles)
    except MissionError as e:
        raise SystemExit("error: {}".format(e))
    print(describe(mission))
    if args.moveit_out:
        out = Path(args.moveit_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(to_moveit_obstacles(mission, args.table_z), indent=2))
        print("wrote", out, file=sys.stderr)


if __name__ == "__main__":
    main()
