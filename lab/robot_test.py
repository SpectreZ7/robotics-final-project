"""Whole-robot test: both arm joints + the gripper, ending in a taught pick-and-place.

    python lab/robot_test.py <brick-addr>
    python lab/robot_test.py <brick-addr> --dps 30 --skip 5 6

Stages (each waits for Enter, so you can watch; type s to skip a stage):
  1. hardware   two large motors (joints) + the medium motor (gripper), calibration found
  2. home       you put the arm in its home pose; both joint counts := 0
  3. range      each joint, slowly, each way until it stops (or 150 deg), then home.
                Everything after this stays MARGIN deg inside the measured limits --
                home can be right at a joint's limit (our elbow is).
  4. joints     each joint alone: up to +-15, back to 0
  5. gripper    open, close, open (uses config/gripper.json from lab/gripper_jog.py)
  6. together   a few moves with both joints timed to arrive together
  7. pick+place you jog the arm with the motors (a/d, j/l) to the pick spot and the
                place spot (or type the two angles; --hand to push it by hand instead);
                the robot replays it: open -> go to pick -> close -> go to place -> open -> home

A stall outside the range stage stops all motors and ends the test, printing the
motor log. Ctrl-C brakes everything. Results are saved to data/robot_test_<time>.json.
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
RANGE_DPS = 30      # slow, so reaching a limit is gentle (slower = worse stick-slip)
RANGE_STALL_S = 1.0  # the arm drags on the table and moves in stops and starts at low
                     # speed (stick-slip); judge progress over a whole second here
RANGE_MAX = 150     # furthest a range sweep goes each way
BACK_OFF = 5        # after touching a limit, back away this far
MARGIN = 10         # test moves stay this far inside the measured limits
STALL_S = 1.0       # set from --stall-s (1 s, like the range sweep: stick-slip)
MIN_JOINT_DPS = 20  # slowest a joint is ever asked to go (slower: the arm sticks)


class Stop(Exception):
    """A stage failed in a way that makes the rest unsafe."""

    def __init__(self, msg, trace=None):
        super().__init__(msg)
        self.trace = trace or []


def ask(prompt):
    """Wait for Enter. Returns False if the user typed s (skip)."""
    return input(prompt + " [Enter = go, s = skip] ").strip().lower() != "s"


def print_trace(trace, joints):
    """The last ~2 s before a stop: time, and each joint's position."""
    rows = {}
    for t, p, pos, state in trace:
        rows.setdefault(t, {})[p] = (pos, state)
    joints = [p for p in joints if any(p in r for r in rows.values())]  # only joints in the log
    print("   motor log before the stop (time s: " + ", ".join(joints) + "):")
    for t in sorted(rows)[-25:]:
        cells = []
        for p in joints:
            pos, state = rows[t].get(p, ("?", []))
            cells.append("{:>5} {}".format(pos, "run" if "running" in state else "   "))
        print("     {:>6.2f}: {}".format(t, "   ".join(cells)))


def move_joints(brick, joints, targets, dps):
    """Timed move of both joints to absolute targets (degrees from home). Raises Stop on a stall."""
    start = brick.positions(joints)
    deltas = {p: abs(targets[i] - start[p]) for i, p in enumerate(joints)}
    dist = max(deltas.values())
    # Scale speeds so the joints arrive together -- but never below MIN_JOINT_DPS: the
    # loaded arm barely moves at a few deg/s (13:36 run: shoulder asked for 6 deg/s, crawled).
    moving = {p: max(dps * d / dist, MIN_JOINT_DPS) for p, d in deltas.items() if d >= 1} if dist else {}
    for i, p in enumerate(joints):
        if p in moving:
            brick.move_to(p, targets[i], moving[p])
    w = brick.wait(joints, timeout=dist / min(dps, MIN_JOINT_DPS) + 10, stall_s=STALL_S)
    pos = brick.positions(joints)
    if w["stalled"] or w["timed_out"]:
        brick.stop()
        culprits = w["stalled"] or [p for p in joints if p not in w["finished_at"]]
        peak = w.get("peak_duty") or {}
        raise Stop("joint {} {} on the way to {} (stopped at {}{})".format(
            ",".join(culprits), "STALLED" if w["stalled"] else "TIMED OUT",
            targets, [pos[p] for p in joints],
            "; most power used: " + ", ".join("{} {}%".format(p, peak[p]) for p in culprits if p in peak)
            if peak else ""), w.get("trace"))
    fin = [w["finished_at"][p] for p in moving if p in w["finished_at"]]
    gap = (max(fin) - min(fin)) if len(fin) > 1 else 0.0  # only joints that actually moved
    return [pos[p] for p in joints], gap


def sweep(brick, port, direction):
    """Move one joint slowly from home towards direction*RANGE_MAX until it stops.
    Returns (where it stopped, hit a limit?). Ends back at home."""
    brick.move(port, direction * RANGE_MAX, RANGE_DPS)
    w = brick.wait([port], timeout=RANGE_MAX / RANGE_DPS + 5, stall_s=RANGE_STALL_S)
    hit = brick.positions([port])[port]
    if w["stalled"]:
        brick.move(port, -direction * BACK_OFF, RANGE_DPS)
        brick.wait([port], timeout=5, stall_s=RANGE_STALL_S)
    brick.move_to(port, 0, RANGE_DPS)
    w2 = brick.wait([port], timeout=RANGE_MAX / RANGE_DPS + 5, stall_s=RANGE_STALL_S)
    if w2["stalled"]:
        raise Stop("joint {} could not get back to home after the range sweep".format(port), w2.get("trace"))
    return hit, bool(w["stalled"])


def pose_str(joints, values):
    return "  ".join("{}={:+d}".format(p, int(v)) for p, v in zip(joints, values))


JOG_DPS = 20
JOG_KEYS = {"a": (0, -1), "d": (0, 1), "j": (1, -1), "l": (1, 1)}


def teach(brick, joints, safe, name, by_hand=False):
    """Bring the arm to a spot and return its joint angles.

    Jogging with the motors (default) records exactly where the motors put the arm.
    Moving it by hand with the motors limp is less reliable: the cables pull the arm
    away as soon as you let go to press Enter, and the gear play is taken up from the
    other side when the motors replay it (13:47 run: PICK replayed well off).
    """
    if by_hand:
        brick.coast()
        input("   Hold the arm at the {} spot and press Enter WITHOUT letting go: ".format(name))
        pos = brick.positions(joints)
        pose = [pos[p] for p in joints]
        print("   {} = {}".format(name, pose_str(joints, pose)))
        return pose
    step = 5
    print("   Jog the arm to the {} spot.  a/d = {} -/+,  j/l = {} -/+  (repeat a letter for "
          "more steps: ddd)\n   a number = step size (now {} deg), two numbers = go to those "
          "angles, Enter alone = record".format(name, joints[0], joints[1], step))
    while True:
        pos = brick.positions(joints)
        here = [pos[p] for p in joints]
        raw = input("   {} at {} > ".format(name, pose_str(joints, here))).strip().lower()
        if not raw:
            print("   {} = {}".format(name, pose_str(joints, here)))
            return here
        nums = raw.replace(",", " ").split()
        target = list(here)
        try:
            if len(nums) == 1 and nums[0].lstrip("+-").isdigit():
                step = max(1, abs(int(nums[0])))
                print("   step = {} deg".format(step))
                continue
            if len(nums) == 2:
                target = [int(float(v)) for v in nums]
            elif all(c in JOG_KEYS for c in raw):
                for c in raw:
                    i, sign = JOG_KEYS[c]
                    target[i] += sign * step
            else:
                print("   unknown command")
                continue
        except ValueError:
            print("   unknown command")
            continue
        clipped = [min(max(v, lo), hi) for v, (lo, hi) in zip(target, safe)]
        if clipped != target:
            print("   kept inside the measured range: {}".format(pose_str(joints, clipped)))
        try:
            move_joints(brick, joints, clipped, JOG_DPS)
        except Stop as e:
            print("   {} -- motors stopped, carry on jogging".format(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--joints", nargs=2, help="the two joint ports, shoulder first (default: the large motors)")
    ap.add_argument("--dps", type=float, default=45, help="joint speed, deg/s")
    ap.add_argument("--skip", nargs="*", type=int, default=[], help="stage numbers to skip")
    ap.add_argument("--gripper-config", default=str(gripper_mod.CONFIG))
    ap.add_argument("--hand", action="store_true",
                    help="stage 7: teach by moving the arm by hand (motors limp) instead of jogging")
    ap.add_argument("--grip-duty", type=int, default=40,
                    help="gripper motor power %% (lower = gentler grip; see README)")
    ap.add_argument("--stall-s", type=float, default=1.0,
                    help="stall = under a quarter of the expected progress over this many seconds")
    args = ap.parse_args()
    global STALL_S
    STALL_S = args.stall_s
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "dps": args.dps, "grip_duty": args.grip_duty, "stages": {}}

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
                    grip = gripper_mod.Gripper(brick, duty=args.grip_duty, path=args.gripper_config)
                    print("   gripper on {}: closed = 0, open = {:+d}, now at {:+d}".format(
                        grip_port, grip.open_pos, grip.position()))
            record.update({"motors": found, "joints": joints, "gripper": grip_port})

            # 2. Home -------------------------------------------------------------
            brick.coast()
            input("\n2) Put the arm in its HOME pose (e.g. both links straight out), "
                  "clear of cables, then press Enter ")
            brick.reset(joints)
            print("   home set: both joints = 0")

            # 3. Range ------------------------------------------------------------
            # safe[i] = (lowest, highest) angle test moves may use for joint i
            safe = [(-RANGE_MAX + MARGIN, RANGE_MAX - MARGIN)] * 2
            if run(3) and ask("\n3) Measure each joint's range ({} deg/s, up to {} deg each way)."
                              " Watch the cables.".format(RANGE_DPS, RANGE_MAX)):
                ranges = {}
                safe = []
                for p in joints:
                    lo, lo_hit = sweep(brick, p, -1)
                    hi, hi_hit = sweep(brick, p, +1)
                    s_lo = lo + MARGIN if lo_hit else lo
                    s_hi = hi - MARGIN if hi_hit else hi
                    safe.append((min(s_lo, 0), max(s_hi, 0)))
                    ranges[p] = {"min": lo, "min_is_limit": lo_hit, "max": hi, "max_is_limit": hi_hit}
                    print("   {}: {:+d}{} to {:+d}{}  -> test moves use {:+d} .. {:+d}".format(
                        p, lo, " (limit)" if lo_hit else "", hi, " (limit)" if hi_hit else "",
                        safe[-1][0], safe[-1][1]))
                record["stages"]["range"] = ranges
            else:
                print("   range not measured: assuming +-{} deg is free on both joints".format(RANGE_MAX - MARGIN))
            record["safe"] = safe

            def clip(i, v):
                return int(max(safe[i][0], min(safe[i][1], v)))

            # 4. Each joint alone --------------------------------------------------
            if run(4) and ask("\n4) Each joint alone: up to +-15 (inside its range), back to 0."):
                rows = {}
                for i, p in enumerate(joints):
                    reads = []
                    for target in (clip(i, 15), clip(i, -15), 0):
                        t = [0, 0]
                        t[i] = target
                        got, _ = move_joints(brick, joints, t, args.dps)
                        reads.append((target, got[i]))
                    rows[p] = reads
                    print("   {}: ".format(p) + ",  ".join("{:+d} -> {:+d}".format(t, g) for t, g in reads))
                record["stages"]["joints"] = rows

            # 5. Gripper -------------------------------------------------------------
            if grip and run(5) and ask("\n5) Gripper: open, close, open."):
                g = [grip.open()["position"]]
                c = grip.close()
                g.append(c["position"])
                g.append(grip.open()["position"])
                print("   open {:+d} -> closed {:+d}{} -> open {:+d}".format(
                    g[0], g[1], "  (DID NOT MOVE: --grip-duty too low)" if c["did_not_move"]
                    else "  (stopped short: something in the jaws?)" if c["gripped"] else "", g[2]))
                record["stages"]["gripper"] = g

            # 6. Both joints together ----------------------------------------------------
            if run(6) and ask("\n6) Both joints together (up to 30 deg, inside the ranges)."):
                a_hi, a_lo, b_hi, b_lo = clip(0, 20), clip(0, -20), clip(1, 30), clip(1, -30)
                seq = [(a_hi, 0), (a_hi, b_hi), (a_lo, b_hi), (a_lo, b_lo), (0, 0)]
                out = []
                for target in seq:
                    got, gap = move_joints(brick, joints, list(target), args.dps)
                    err = [g - t for g, t in zip(got, target)]
                    out.append({"target": target, "got": got, "gap_s": round(gap, 3)})
                    print("   -> {}   error {:+d},{:+d} deg   finish gap {:.2f} s".format(
                        pose_str(joints, target), err[0], err[1], gap))
                record["stages"]["together"] = out

            # 7. Taught pick and place ---------------------------------------------------
            if run(7) and ask("\n7) Pick and place, taught by jogging the motors."):
                poses = {}
                for name in ("PICK", "PLACE"):
                    poses[name] = teach(brick, joints, safe, name, args.hand)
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
                        c["position"], " (DID NOT MOVE: --grip-duty too low)" if c["did_not_move"]
                        else " (holding something)" if c["gripped"] else " (fully closed: empty?)"))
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
