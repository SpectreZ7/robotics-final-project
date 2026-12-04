"""Move the gripper from the keyboard, and calibrate its closed/open positions.

    python lab/gripper_jog.py <brick-addr>
    python lab/gripper_jog.py <brick-addr> --step 720 --duty 50

Type a command, then Enter:
    (just Enter)  close one step            o   open one step
    c             MARK CLOSED here (motor count := 0)
    m             MARK OPEN here (the widest opening you will need)
    close  (or gc)  go to the marked closed position
    open   (or go)  go to the marked open position
    q             quit (motor unpowered; the worm gear holds the jaws)

Calibration: jog until the jaws just meet -> c. Jog open to the widest you need
(NOT back against the motor) -> m. Saved to config/gripper.json.
After a brick reboot or unplugging the motor (both reset the motor count): jog to
closed and press c again (the open mark stays valid).

'-' is the closing direction (Dec 4 test); use --close + if it is the other way.
Each step pushes at limited power (--duty) and stops early if the jaws hit something.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself import gripper  # noqa: E402
from knowthyself.brick_client import Brick, BrickError  # noqa: E402


def step(brick, m, direction, deg, duty):
    try:
        r = brick.seek(m, direction, duty=duty, max_deg=deg, stall_s=0.3, timeout=20,
                       start_duty=gripper.kick_duty(duty))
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
        cfg = gripper.load()
        print("Gripper on port {}. Motor at {:+d}.".format(m, brick.positions([m])[m]))
        if cfg:
            print("Saved calibration: closed = 0, open = {:+d} (saved {})".format(cfg["open"], cfg["saved"])
                  if "open" in cfg else "Closed marked, open not marked yet.")
        print("Enter = close step, o = open step, c = mark closed, m = mark open, "
              "close / open = go to the marked position, q = quit")

        while True:
            key = input("> ").strip().lower()
            if key == "q":
                break
            if key == "c":
                brick.reset([m])
                cfg = {"port": m, **{k: v for k, v in cfg.items() if k == "open"}}
                gripper.save(cfg)
                print("   CLOSED marked: motor count is now 0.")
                continue
            if key == "m":
                pos = brick.positions([m])[m]
                if "port" not in cfg:
                    print("   mark closed (c) first")
                    continue
                if pos * close > 0:
                    print("   that is on the CLOSED side of the closed mark -- not saved")
                    continue
                if abs(pos) < 2 * gripper.GRIP_MARGIN_DEG:
                    print("   that is (almost) where closed is -- open the jaws first, then mark")
                    continue
                cfg["open"] = pos
                gripper.save(cfg)
                print("   OPEN marked at {:+d} ({:.1f} motor turns from closed). Saved.".format(pos, abs(pos) / 360))
                continue
            key = {"close": "gc", "open": "go"}.get(key, key)
            if key in ("gc", "go"):
                try:
                    g = gripper.Gripper(brick, duty=args.duty)
                except RuntimeError as e:
                    print("  ", e)
                    continue
                r = g.close() if key == "gc" else g.open()
                if r.get("did_not_move"):
                    print("   did not move: {}% power is too little to turn the worm gear "
                          "(quit and rerun with a higher --duty)".format(args.duty))
                    continue
                print("   at {:+d}{}".format(r["position"], "  (stopped short: something in the jaws)"
                                            if r.get("gripped") else ""))
                continue
            if key not in ("", "o"):
                print("   unknown command")
                continue
            direction = -close if key == "o" else close
            start = brick.positions([m])[m]
            pos, stalled = step(brick, m, direction, args.step, args.duty)
            if abs(pos - start) < 10:
                print("   did not move: {}% power is too little to turn the worm gear "
                      "(quit and rerun with a higher --duty)".format(args.duty))
                continue
            print("   {} -> motor at {:+d}{}".format(
                "opened" if key == "o" else "closed", pos,
                "  (stopped early: the jaws hit something)" if stalled else ""))
        brick.coast()


if __name__ == "__main__":
    main()
