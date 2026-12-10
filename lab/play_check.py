"""Measure the play (slop) in the arm by hand -- no camera needed.

    python lab/play_check.py <brick-addr> --joints D B

The joint motors are locked where they are (powered hold). Then, with a ruler and a
sheet of paper under the gripper:
  1. push the gripper tip gently sideways one way until it stops: mark the tip on the paper
  2. push it the other way: mark again
  3. the distance between the marks is the play at the tip (cm)
While pushing, WATCH where the movement happens: a gear turning while its neighbour
doesn't, an axle twisting, a cross-axle rocking in a round hole, a beam flexing. That is
where to tighten. Dec 4 data: ~17 deg shoulder / ~19 deg elbow, i.e. several cm at the tip.

To split it per joint: lock both, then hold link 1 still with your other hand while
wiggling the tip (= elbow play only); then wiggle link 1 at the elbow (= shoulder play).
Play in degrees ~ 57 * gap_cm / distance from that joint to where you marked (cm).
Enter re-locks (after fiddling with the arm); q releases the motors and quits.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself.brick_client import Brick  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--joints", nargs="+", default=["D", "B"], help="joint motor ports, shoulder first")
    args = ap.parse_args()
    with Brick(args.host, args.port) as brick:
        found = brick.scan()
        missing = [p for p in args.joints if p not in found]
        if missing:
            raise SystemExit("no motor on {} (motors: {})".format(missing, found))
        try:
            while True:
                pos = brick.positions(args.joints)
                for p in args.joints:          # a move to where it already is = powered hold
                    brick.move_to(p, pos[p], 20)
                print("LOCKED at {}. Wiggle the tip and mark both ends. Enter = re-lock, q = release + quit".format(
                    ", ".join("{} {:+d}".format(p, pos[p]) for p in args.joints)))
                if input("> ").strip().lower() == "q":
                    break
                moved = brick.positions(args.joints)
                if any(moved[p] != pos[p] for p in args.joints):
                    print("   (a motor itself turned while you pushed: {} -- push more gently)".format(
                        ", ".join("{} {:+d}".format(p, moved[p] - pos[p]) for p in args.joints)))
        finally:
            brick.coast()
            print("motors released")


if __name__ == "__main__":
    main()
