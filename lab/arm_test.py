"""First tests on the arm prototype: jog each joint, then find each joint's range.

Before running: put the arm in a pose you can find again (e.g. both links straight out
along the table edge). That pose becomes encoder 0 for both joints.

    python lab/arm_test.py <brick-addr> jog              # +-10 deg on each joint, then back
    python lab/arm_test.py <brick-addr> range            # sweep each joint until it stalls
    python lab/arm_test.py <brick-addr> range --max 90 --dps 20
    python lab/arm_test.py <brick-addr> jog --ports A C  # pick the joint motors yourself

range: each joint moves slowly one way until it hits something (stall) or reaches --max,
comes back, then does the other way. The other joint stays at 0. That is the plan's
"sweep slowly until the motor stalls" step, and gives the usable range of each joint
in this pose. Watch the cables: stop with Ctrl-C if one is about to snag.

Results are printed and saved to data/arm_test_<time>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from knowthyself.brick_client import Brick  # noqa: E402

BACK_OFF_DEG = 5  # after a stall, back away from the obstacle this far


def go_to(brick, port, pos, dps):
    brick.move_to(port, pos, dps)
    return brick.wait([port], timeout=abs(pos) / dps + 30)


def jog(brick, ports, dps, deg):
    results = {}
    for p in ports:
        rows = []
        for target in (deg, -deg, 0):
            w = go_to(brick, p, target, dps)
            pos = brick.positions([p])[p]
            rows.append({"target": target, "read": pos, "stalled": bool(w["stalled"]),
                         "time_s": w["finished_at"].get(p)})
            flag = "  STALLED - something is in the way" if w["stalled"] else ""
            print("  {}: target {:+4d} -> read {:+4d}{}".format(p, target, pos, flag))
            if w["stalled"]:
                break
        results[p] = rows
    return results


def sweep(brick, port, direction, dps, max_deg):
    """Move one joint from 0 towards direction*max_deg; report where it stopped."""
    brick.move(port, direction * max_deg, dps)
    w = brick.wait([port], timeout=max_deg / dps + 5)
    hit = brick.positions([port])[port]
    stalled = bool(w["stalled"])
    if stalled:  # back off so the motor is not left pushing
        brick.move(port, -direction * BACK_OFF_DEG, dps)
        brick.wait([port], timeout=5)
    go_to(brick, port, 0, dps)
    return {"limit": hit, "stalled": stalled, "timed_out": bool(w["timed_out"])}


def find_ranges(brick, ports, dps, max_deg):
    results = {}
    for p in ports:
        lo = sweep(brick, p, -1, dps, max_deg)
        hi = sweep(brick, p, +1, dps, max_deg)
        results[p] = {"min": lo, "max": hi}

        def show(r):
            if r["stalled"]:
                return "{:+d} (hit something)".format(r["limit"])
            return "{:+d} (no stop within --max)".format(r["limit"])
        print("  {}: from {}  to {}   -> usable span {} deg".format(
            p, show(lo), show(hi), hi["limit"] - lo["limit"]))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("test", choices=["jog", "range"])
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--ports", nargs="+", help="joint motor ports, default: the large motors")
    ap.add_argument("--dps", type=float, default=None,
                    help="speed in deg/s (default 45 for jog, 20 for range)")
    ap.add_argument("--deg", type=float, default=10, help="jog size")
    ap.add_argument("--max", type=float, default=120, help="furthest a range sweep goes")
    args = ap.parse_args()
    dps = args.dps or (45 if args.test == "jog" else 20)

    with Brick(args.host, args.port) as brick:
        found = brick.scan()
        ports = args.ports or sorted(p for p, d in found.items() if d == "lego-ev3-l-motor")
        missing = [p for p in ports if p not in found]
        if not ports or missing:
            raise SystemExit("joint motors not found (have {})".format(found))
        print("Motors: {}".format(found))
        print("Joints under test: {}  (current pose = 0)".format(", ".join(ports)))
        brick.reset(ports)

        record = {"test": args.test, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "motors": found, "ports": ports, "dps": dps}
        try:
            if args.test == "jog":
                print("\nJog +-{:.0f} deg at {:.0f} deg/s".format(args.deg, dps))
                record["results"] = jog(brick, ports, dps, int(args.deg))
            else:
                print("\nRange sweep at {:.0f} deg/s, up to +-{:.0f} deg".format(dps, args.max))
                record["results"] = find_ranges(brick, ports, dps, args.max)
        except KeyboardInterrupt:
            brick.stop()
            print("\nStopped. The arm is where it stopped; encoders still count from the start pose.")
            return

        out = ROOT / "data" / "arm_test_{}_{}.json".format(args.test, time.strftime("%Y%m%d_%H%M%S"))
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(record, indent=2))
        print("\nSaved {}".format(out.relative_to(ROOT)))


if __name__ == "__main__":
    main()
