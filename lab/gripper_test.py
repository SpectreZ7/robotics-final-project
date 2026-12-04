"""Check the gripper on the medium motor opens and closes properly.

    python lab/gripper_test.py <brick-addr>
    python lab/gripper_test.py <brick-addr> --motor A --dps 900 --search-dps 400 --cycles 5

All angles are MOTOR degrees. Our gripper is worm-driven (one gear tooth per motor
turn), so a full jaw stroke is thousands of motor degrees and it must run fast.

Start with the gripper half open. Three steps:
  1. ends:  turn slowly one way until the jaws stop, then the other way. Reports the
            travel between the two ends. Which end is "closed" depends on the build,
            so watch which way the jaws move first.
  2. cycle: open/close between the ends (stopping --margin degrees short of each, so
            the gears are not forced) --cycles times. Every cycle should reach the same
            positions; a stall here means something binds part-way.
  3. grip:  you put an object between the jaws and press Enter; it closes and should
            stop early on the object. Skip with --no-grip.

It finishes half open with the motor unpowered. Results saved to data/.
Ctrl-C brakes everything.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from knowthyself.brick_client import Brick  # noqa: E402


STALL_S = 0.3  # set from --stall-s


DUTY = 40  # set from --duty


def run_until_stop(brick, m, delta, dps=None):
    """Push at limited power (--duty) until the jaws stop or the motor has turned |delta|.

    Returns (position reached, stopped by something?, seconds). Limited power, so an end
    stop or an object only ever feels a gentle push."""
    start = time.time()
    r = brick.seek(m, 1 if delta > 0 else -1, duty=DUTY, max_deg=abs(delta), stall_s=STALL_S,
                   timeout=60)
    if r["reason"] == "timeout":
        print("      (gave up after 60 s)")
    return r["position"], bool(r["stalled"]), round(time.time() - start, 2)


def go_to(brick, m, pos, dps):
    start = time.time()
    brick.move_to(m, pos, dps)
    w = brick.wait([m], timeout=30, stall_s=STALL_S)
    return brick.positions([m])[m], bool(w["stalled"]), round(time.time() - start, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--motor", help="gripper port, default: the medium motor")
    # Defaults suit a worm-gear gripper: the motor turns many times per jaw stroke,
    # so it runs fast, and searches far. Motor degrees, not jaw degrees.
    ap.add_argument("--dps", type=float, default=900, help="cycling speed in motor deg/s (max ~1400)")
    ap.add_argument("--duty", type=int, default=40,
                    help="motor power %% when looking for the ends and gripping. Limits the force "
                         "on the end stops / object. Raise it if the jaws do not move at all")
    ap.add_argument("--max", type=float, default=6000,
                    help="furthest to search for each end, motor degrees (a worm gear needs many turns)")
    ap.add_argument("--margin", type=float, default=90,
                    help="stop this many motor degrees short of each end when cycling")
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--no-grip", action="store_true")
    ap.add_argument("--stall-s", type=float, default=0.3,
                    help="call it a stall after the motor has not turned for this long. Keep it short: "
                         "a worm gear multiplies the force on the end stops")
    args = ap.parse_args()
    global STALL_S, DUTY
    STALL_S = args.stall_s
    DUTY = args.duty

    with Brick(args.host, args.port) as brick:
        found = brick.scan()
        m = args.motor or next((p for p, d in found.items() if d == "lego-ev3-m-motor"), None)
        if m is None or m not in found:
            raise SystemExit("no gripper motor found (motors: {})".format(found))
        print("Gripper motor on port {}  ({})".format(m, found[m]))
        brick.reset([m])
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "motor": m, "dps": args.dps,
                  "duty": args.duty}

        try:
            # 1. Ends -----------------------------------------------------------
            sdps = args.dps / 2  # for plain moves near the ends
            print("\n1) Finding the ends at {}% power (watch which way the jaws move first)".format(args.duty))
            neg, neg_stall, t1 = run_until_stop(brick, m, -args.max, sdps)
            print("   '-' end: {:+d} deg  {}  ({} s)".format(
                neg, "stopped by the mechanism" if neg_stall else "NO STOP within --max", t1))
            pos, pos_stall, t2 = run_until_stop(brick, m, 2 * args.max, sdps)
            print("   '+' end: {:+d} deg  {}  ({} s)".format(
                pos, "stopped by the mechanism" if pos_stall else "NO STOP within --max", t2))
            travel = pos - neg
            print("   travel between ends: {} motor degrees = {:.1f} motor turns".format(travel, travel / 360))
            record["ends"] = {"neg": neg, "neg_stalled": neg_stall, "pos": pos, "pos_stalled": pos_stall,
                              "travel": travel}
            if travel < 2 * args.margin + 10:
                raise SystemExit("   -> almost no travel: the motor is not moving the jaws (gear slipping?)")
            if not (neg_stall and pos_stall):
                go_to(brick, m, (neg + pos) / 2, sdps)
                raise SystemExit("   -> an end was not found, so the rest of the test would be wrong.\n"
                                 "      If the jaws were still moving when it stopped: raise --max.\n"
                                 "      If the jaws had stopped but the motor kept turning: something slips\n"
                                 "      (worm sliding along its axle, or gears pushed apart).")

            # 2. Cycles ---------------------------------------------------------
            lo, hi = neg + args.margin, pos - args.margin
            print("\n2) Cycling {} times between {:+.0f} and {:+.0f}".format(args.cycles, lo, hi))
            reached_lo, reached_hi, times, stalls = [], [], [], 0
            for i in range(args.cycles):
                a, s1, ta = go_to(brick, m, lo, args.dps)
                b, s2, tb = go_to(brick, m, hi, args.dps)
                reached_lo.append(a)
                reached_hi.append(b)
                times.append(ta + tb)
                stalls += s1 + s2
                print("   cycle {}: '-' side {:+d}{}   '+' side {:+d}{}   ({:.1f} s)".format(
                    i + 1, a, " STALLED" if s1 else "", b, " STALLED" if s2 else "", ta + tb))
            if times:
                spread = max(max(reached_lo) - min(reached_lo), max(reached_hi) - min(reached_hi))
                print("   -> spread {} deg, {} stalls, {:.1f} s per open+close".format(
                    spread, stalls, statistics.mean(times)))
            if stalls:
                print("   -> it stalled part-way: something binds. Run slower (--dps 300) to see where.")
            record["cycles"] = {"lo": reached_lo, "hi": reached_hi, "times": times, "stalls": stalls}

            # 3. Grip -------------------------------------------------------------
            if not args.no_grip:
                mid = (neg + pos) / 2
                go_to(brick, m, mid, args.dps)
                brick.coast()
                close_dir = input("\n3) Which end is CLOSED, '-' or '+'? ").strip()
                if close_dir in ("-", "+"):
                    to_close = -1 if close_dir == "-" else 1
                    open_end, close_end = (pos, neg) if close_dir == "-" else (neg, pos)
                    go_to(brick, m, open_end + to_close * args.margin, args.dps)  # nearly fully open
                    brick.coast()
                    input("   Put an object between the jaws, then press Enter...")
                    # Close towards (and slightly past) the closed end; it should stall on the object.
                    target = close_end + to_close * args.margin
                    got, stalled, t = run_until_stop(
                        brick, m, target - brick.positions([m])[m], sdps)
                    short = abs(close_end - got)
                    stroke = abs(close_end - open_end)
                    if stalled and short > args.margin:
                        print("   gripped: stopped {} motor deg ({:.0f}% of the stroke) before fully closed"
                              " -> holding the object ({} s)".format(short, 100 * short / stroke, t))
                    elif stalled:
                        print("   closed all the way to the closed end: it did NOT stop on the object "
                              "(object too small, or it slid out)")
                    else:
                        print("   ran past the closed end without stopping: the closed end has moved "
                              "or something slips")
                    record["grip"] = {"closed_end": close_dir, "stopped_at": got, "short_of_closed": short,
                                      "stalled": stalled, "seconds": t}
                    input("   Press Enter to open again...")
                else:
                    print("   skipped (answer '-' or '+')")

            go_to(brick, m, (neg + pos) / 2, args.dps)
        except KeyboardInterrupt:
            brick.stop()
            print("\nStopped.")
            return

        out = ROOT / "data" / "gripper_test_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(record, indent=2))
        print("\nSaved {}".format(out.relative_to(ROOT)))


if __name__ == "__main__":
    main()
