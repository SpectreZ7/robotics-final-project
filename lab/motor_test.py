"""Day-1 test: list the motors, wiggle each one, and check the encoder follows.

    python lab/motor_test.py <brick-ip>
    python lab/motor_test.py <brick-ip> --deg 20 --dps 60

Each motor moves +deg then back to 0. Keep a hand near the arm; Ctrl-C brakes everything.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself.brick_client import Brick  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host", help="brick IP shown at the top of the EV3 screen")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--deg", type=float, default=30)
    ap.add_argument("--dps", type=float, default=60, help="speed, degrees per second")
    ap.add_argument("--trace", action="store_true", help="always print the motor trace")
    args = ap.parse_args()

    with Brick(args.host, args.port) as brick:
        found = brick.scan()
        print("Motors found:")
        for port, driver in found.items():
            print("  {}: {}".format(port, driver))
        if not found:
            print("No motors. Check cables are in the output ports A-D.")
            return

        try:
            for port in found:
                brick.reset([port])
                brick.move(port, args.deg, args.dps)
                r1 = brick.wait([port])
                p1 = brick.positions([port])[port]
                brick.move_to(port, 0, args.dps)
                r2 = brick.wait([port])
                p2 = brick.positions([port])[port]
                flags = []
                if r1["stalled"] or r2["stalled"]:
                    flags.append("STALLED")
                if r1["timed_out"] or r2["timed_out"]:
                    flags.append("TIMED OUT")
                print("{}: commanded +{:.0f} -> read {:+d}, back to 0 -> read {:+d} {}".format(
                    port, args.deg, p1, p2, " ".join(flags)))
                if flags or args.trace:
                    print("  trace of the first move (t s, port, position, state):")
                    for row in r1.get("trace", [])[:20]:
                        print("   ", row)
        except KeyboardInterrupt:
            brick.stop()
            print("\nStopped.")


if __name__ == "__main__":
    main()
