"""Whole-robot test: both arm joints + the gripper, ending in a taught pick-and-place.

    python lab/robot_test.py <brick-addr>
    python lab/robot_test.py <brick-addr> --dps 30 --skip 3 5

Stages (each waits for Enter, so you can watch; type s to skip a stage):
  1. hardware   two large motors (joints) + the medium motor (gripper), calibration found
  2. home       you put the arm in its home pose; both joint counts := 0
  3. joints     each joint alone: +15, -15, back to 0
  4. gripper    open, close, open (uses config/gripper.json from lab/gripper_jog.py)
  5. together   a few moves with both joints timed to arrive together
  6. pick+place joints go limp, you move the arm BY HAND to the pick spot and the
                place spot (or type the two angles); the robot replays it:
                open -> go to pick -> close -> go to place -> open -> home

Any stall stops all motors and ends the test. Ctrl-C brakes everything.
Results are saved to data/robot_test_<time>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from knowthyself import gripper as gripper_mod  # noqa: E402
from knowthyself.brick_client import Brick  # noqa: E402

LARGE, MEDIUM = "lego-ev3-l-motor", "lego-ev3-m-motor"


class Stop(Exception):
    """A stage failed in a way that makes the rest unsafe."""

    def __init__(self, msg, trace=None):
        super().__init__(msg)
        self.trace = trace or []


STALL_S = 0.5  # set from --stall-s


def print_trace(trace, joints):
    """The last ~2 s before a stop: time, and each joint's position."""
    rows = {}
    for t, p, pos, state in trace:
        rows.setdefault(t, {})[p] = (pos, state)
    print("   motor log before the stop (time s: " + ", ".join(joints) + "):")
    for t in sorted(rows)[-25:]:
        cells = []
        for p in joints:
            pos, state = rows[t].get(p, ("?", []))
            cells.append("{:>5} {}".format(pos, "run" if "running" in state else "   "))
        print("     {:>6.2f}: {}".format(t, "   ".join(cells)))


def ask(prompt):
    """Wait for Enter. Returns False if the user typed s (skip)."""
    return input(prompt + " [Enter = go, s = skip] ").strip().lower() != "s"


def move_joints(brick, joints, targets, dps):
    """Timed move of both joints to absolute targets (degrees from home)."""
    start = brick.positions(joints)
    dist = max(abs(targets[i] - start[p]) for i, p in enumerate(joints))
    moving = brick.move_many(dict(zip(joints, targets)), dps)["speeds"]
    w = brick.wait(joints, timeout=dist / dps + 10, stall_s=STALL_S)
    pos = brick.positions(joints)
    if w["stalled"] or w["timed_out"]:
        brick.stop()
        raise Stop("joint {} {} on the way to {} (stopped at {})".format(
            ",".join(w["stalled"]) or "", "STALLED" if w["stalled"] else "TIMED OUT",
            targets, [pos[p] for p in joints]), w.get("trace"))
    fin = [w["finished_at"][p] for p in moving if p in w["finished_at"]]
    gap = (max(fin) - min(fin)) if len(fin) > 1 else 0.0  # only joints that actually moved
    return [pos[p] for p in joints], gap


def pose_str(joints, values):
    return "  ".join("{}={:+d}".format(p, int(v)) for p, v in zip(joints, values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--joints", nargs=2, help="the two joint ports, shoulder first (default: the large motors)")
    ap.add_argument("--dps", type=float, default=45, help="joint speed, deg/s")
    ap.add_argument("--skip", nargs="*", type=int, default=[], help="stage numbers to skip")
    ap.add_argument("--gripper-config", default=str(gripper_mod.CONFIG))
    ap.add_argument("--stall-s", type=float, default=0.5,
                    help="stall = under a quarter of the expected progress over this many seconds")
    args = ap.parse_args()
    global STALL_S
    STALL_S = args.stall_s
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "dps": args.dps, "stages": {}}

    def run(n):
        return n not in args.skip

    with Brick(args.host, args.port) as brick:
        try:
            # 1. Hardware -------------------------------------------------------
            found = brick.scan()
            print("1) Motors: {}".format(found))
            joints = args.joints or sorted(p for p, d in found.items() if d == LARGE)
            grip_port = next((p for p, d in found.items() if d == MEDIUM), None)
            if len(joints) != 2 or any(p not in found for p in joints):
                raise Stop("need two joint motors, found {}".format(found))
            print("   joints: {} (shoulder) and {} (elbow) -- if that is the wrong way round,"
                  " rerun with --joints <shoulder> <elbow>".format(*joints))
            cfg = gripper_mod.load(args.gripper_config)
            grip = None
            if grip_port is None:
                print("   no gripper motor found: gripper stages will be skipped")
            elif cfg.get("port") != grip_port or "open" not in cfg:
                print("   gripper on {} is not calibrated for this port (config: {}). Run "
                      "lab/gripper_jog.py; gripper stages skipped.".format(grip_port, cfg.get("port")))
            else:
                ok = input("   Has the brick rebooted or the gripper motor been unplugged since "
                           "calibrating ({})? [y/N] ".format(cfg["saved"])).strip().lower()
                if ok == "y":
                    print("   then re-mark closed in lab/gripper_jog.py first; gripper stages skipped.")
                else:
                    grip = gripper_mod.Gripper(brick, path=args.gripper_config)
                    print("   gripper on {}: closed = 0, open = {:+d}, now at {:+d}".format(
                        grip_port, grip.open_pos, grip.position()))
            record.update({"motors": found, "joints": joints, "gripper": grip_port})

            # 2. Home -------------------------------------------------------------
            brick.coast()
            input("\n2) Put the arm in its HOME pose (e.g. both links straight out), "
                  "clear of cables, then press Enter ")
            brick.reset(joints)
            print("   home set: both joints = 0")

            # 3. Each joint alone --------------------------------------------------
            if run(3) and ask("\n3) Each joint alone: +15, -15, back to 0."):
                rows = {}
                for i, p in enumerate(joints):
                    reads = []
                    for target in (15, -15, 0):
                        t = [0, 0]
                        t[i] = target
                        got, _ = move_joints(brick, joints, t, args.dps)
                        reads.append(got[i])
                    rows[p] = reads
                    print("   {}: +15 -> {:+d}, -15 -> {:+d}, 0 -> {:+d}".format(p, *reads))
                record["stages"]["joints"] = rows

            # 4. Gripper -------------------------------------------------------------
            if grip and run(4) and ask("\n4) Gripper: open, close, open."):
                g = [grip.open()["position"]]
                c = grip.close()
                g.append(c["position"])
                g.append(grip.open()["position"])
                print("   open {:+d} -> closed {:+d}{} -> open {:+d}".format(
                    g[0], g[1], "  (stopped short: something in the jaws?)" if c["gripped"] else "", g[2]))
                record["stages"]["gripper"] = g

            # 5. Both joints together ----------------------------------------------------
            if run(5) and ask("\n5) Both joints together (up to 30 deg from home)."):
                seq = [(20, 0), (20, 30), (-20, 30), (-20, -30), (0, 0)]
                out = []
                for target in seq:
                    got, gap = move_joints(brick, joints, list(target), args.dps)
                    err = [g - t for g, t in zip(got, target)]
                    out.append({"target": target, "got": got, "gap_s": round(gap, 3)})
                    print("   -> {}   error {:+d},{:+d} deg   finish gap {:.2f} s".format(
                        pose_str(joints, target), err[0], err[1], gap))
                record["stages"]["together"] = out

            # 6. Taught pick and place ---------------------------------------------------
            if run(6) and ask("\n6) Pick and place, taught by hand."):
                poses = {}
                for name in ("PICK", "PLACE"):
                    brick.coast()
                    raw = input("   Move the arm by hand to the {} spot and press Enter "
                                "(or type the two joint angles, e.g. 40 -60): ".format(name)).strip()
                    if raw:
                        poses[name] = [int(float(v)) for v in raw.split()[:2]]
                    else:
                        pos = brick.positions(joints)
                        poses[name] = [pos[p] for p in joints]
                    print("   {} = {}".format(name, pose_str(joints, poses[name])))
                move_joints(brick, joints, [0, 0], args.dps)
                print("   back home. Replaying...")
                steps = []
                if grip:
                    grip.open()
                    steps.append("gripper open")
                got, _ = move_joints(brick, joints, poses["PICK"], args.dps)
                steps.append("at pick {}".format(pose_str(joints, got)))
                if grip:
                    c = grip.close()
                    steps.append("gripper closed at {:+d}{}".format(
                        c["position"], " (holding something)" if c["gripped"] else " (fully closed: empty?)"))
                got, _ = move_joints(brick, joints, poses["PLACE"], args.dps)
                steps.append("at place {}".format(pose_str(joints, got)))
                if grip:
                    grip.open()
                    steps.append("gripper open")
                move_joints(brick, joints, [0, 0], args.dps)
                steps.append("home")
                for s in steps:
                    print("   - " + s)
                record["stages"]["pick_place"] = {"poses": poses, "steps": steps}

            print("\nAll stages done.")
        except Stop as e:
            print("\nSTOPPED: {}".format(e))
            if e.trace:
                print_trace(e.trace, record.get("joints", []))
            record["stopped"] = str(e)
            record["stop_trace"] = e.trace
        except KeyboardInterrupt:
            brick.stop()
            print("\nStopped (Ctrl-C).")
            record["stopped"] = "ctrl-c"

        out = ROOT / "data" / "robot_test_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(record, indent=2))
        print("Saved {}".format(out.relative_to(ROOT)))


if __name__ == "__main__":
    main()
