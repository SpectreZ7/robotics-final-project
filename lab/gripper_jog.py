"""Move the gripper by hand from the keyboard, a step at a time.

    python lab/gripper_jog.py <brick-addr>
    python lab/gripper_jog.py <brick-addr> --step 720 --duty 50

Keys (then Enter):
    (just Enter)  close one step
    o             open one step
    q             quit (motor left unpowered; the worm gear holds the jaws in place)

'-' is the closing direction (from the Dec 4 test); use --close + if it is the other way.
Each step pushes at limited power (--duty) and stops early if the jaws hit something.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself.brick_client import Brick, BrickError  # noqa: E402


def step(brick, m, direction, deg, duty):
    try:
        r = brick.seek(m, direction, duty=duty, max_deg=deg, stall_s=0.3, timeout=20)
        return r["position"], r["stalled"]
    except BrickError as e:
        if "unknown op" not in str(e):
            raise
        # Old server on the brick (no limited-power seek): plain move, small steps only.
        print("   (old server on the brick: copy the new brick/server.py over for limited-power moves)")
        brick.move(m, direction * deg, 400)
        w = brick.wait([m], timeout=deg / 400 + 3)
        return brick.positions([m])[m], bool(w["stalled"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--motor", help="gripper port, default: the medium motor")
    ap.add_argument("--step", type=float, default=360, help="motor degrees per step")
    ap.add_argument("--duty", type=int, default=40, help="motor power %%")
    ap.add_argument("--close", choices=["-", "+"], default="-", help="which way closes")
    args = ap.parse_args()
    close = -1 if args.close == "-" else 1

    with Brick(args.host, args.port) as brick:
        found = brick.scan()
        m = args.motor or next((p for p, d in found.items() if d == "lego-ev3-m-motor"), None)
        if m is None or m not in found:
            raise SystemExit("no gripper motor found (motors: {})".format(found))
        brick.reset([m])
        print("Gripper on port {}. Enter = close a step, o = open a step, q = quit.".format(m))
        while True:
            key = input("> ").strip().lower()
            if key == "q":
                break
            direction = -close if key == "o" else close
            pos, stalled = step(brick, m, direction, args.step, args.duty)
            print("   {} -> motor at {:+d}{}".format(
                "opened" if key == "o" else "closed", pos,
                "  (stopped early: the jaws hit something)" if stalled else ""))
        brick.coast()


if __name__ == "__main__":
    main()
