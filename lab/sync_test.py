"""Test timed two-motor moves: do both joints arrive together, and stop where told?

    python lab/sync_test.py <brick-addr>                 # uses the two large motors
    python lab/sync_test.py <brick-addr> --ports A C --dps 60

Part 1 moves both motors different distances with speeds scaled to finish together,
and reports the gap between their finish times and each motor's final error.
Part 2 sends both motors to the same angles repeatedly, alternately from below and
from above, and reports the spread of where they stopped.

This is encoder-only. Gear backlash (slack between motor and link) needs the camera
on the built arm; this tests the motor control itself. Motors can be loose on the table.
Moves are at most 90 degrees from the start position. Ctrl-C brakes everything.
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself.brick_client import Brick  # noqa: E402

# (first motor, second motor) absolute targets in degrees, from the zeroed start.
SYNC_MOVES = [(60, 20), (20, 60), (-45, 30), (90, -90), (0, 0), (30, 31), (-80, 10), (0, 0)]


def sync_move(brick, ports, targets, dps):
    reply = brick.move_many(dict(zip(ports, targets)), dps)
    w = brick.wait(ports, timeout=15)
    pos = brick.positions(ports)
    return reply["speeds"], w, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--ports", nargs=2, help="two motor ports, default: the large motors")
    ap.add_argument("--dps", type=float, default=90)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    with Brick(args.host, args.port) as brick:
        found = brick.scan()
        ports = args.ports or sorted(p for p, d in found.items() if d == "lego-ev3-l-motor")[:2]
        if len(ports) != 2 or any(p not in found for p in ports):
            raise SystemExit("need two motors, found {}".format(found))
        a, b = ports
        print("Testing {} and {} at up to {:.0f} deg/s\n".format(a, b, args.dps))
        brick.reset(ports)

        try:
            # Part 1: synchronised moves -------------------------------------
            print("Part 1: synchronised moves")
            print("  {:>14}  {:>16}  {:>15}  {:>9}  {}".format(
                "target", "speeds (dps)", "finished (s)", "gap (s)", "final error (deg)"))
            gaps, errs = [], []
            for target in SYNC_MOVES:
                speeds, w, pos = sync_move(brick, ports, target, args.dps)
                fin = w["finished_at"]
                moved = [p for p in ports if p in speeds and p in fin]
                gap = max(fin[p] for p in moved) - min(fin[p] for p in moved) if len(moved) == 2 else 0.0
                err = [pos[p] - t for p, t in zip(ports, target)]
                if not w["stalled"] and not w["timed_out"]:
                    gaps.append(gap)
                errs += [abs(e) for e in err]
                flags = " STALLED {}".format(w["stalled"]) if w["stalled"] else ""
                flags += " TIMED OUT" if w["timed_out"] else ""
                print("  {:>6}, {:>6}  {:>7.0f}, {:>7.0f}  {:>6}, {:>6}  {:>9.3f}  {:+d}, {:+d}{}".format(
                    target[0], target[1],
                    speeds.get(a, 0), speeds.get(b, 0),
                    fin.get(a, "-"), fin.get(b, "-"), gap, err[0], err[1], flags))
            print("  -> worst finish gap {:.3f} s, mean |error| {:.2f} deg, worst {} deg\n".format(
                max(gaps or [0]), statistics.mean(errs), max(errs)))

            # Part 2: repeatability from both sides ---------------------------
            goal = (45, -45)
            approaches = {"from below": (0, -90), "from above": (90, 0)}
            print("Part 2: go to {} {} times from each side".format(goal, args.repeats))
            for name, start in approaches.items():
                finals = {p: [] for p in ports}
                for _ in range(args.repeats):
                    sync_move(brick, ports, start, args.dps)
                    _, _, pos = sync_move(brick, ports, goal, args.dps)
                    for p in ports:
                        finals[p].append(pos[p])
                for p, g in zip(ports, goal):
                    vals = finals[p]
                    print("  {} {}: stopped at {} (target {}, spread {} deg)".format(
                        name, p, vals, g, max(vals) - min(vals)))
            sync_move(brick, ports, (0, 0), args.dps)
        except KeyboardInterrupt:
            brick.stop()
            print("\nStopped.")


if __name__ == "__main__":
    main()
