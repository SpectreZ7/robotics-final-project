"""Gripper control by position limits.

Our worm-drive gripper has no end stop the motor can feel (at the ends the gears skip
and the motor keeps turning), so stall detection cannot find "closed". Instead:
calibrate once with lab/gripper_jog.py -- jog to fully closed and mark it (encoder := 0),
jog to the widest opening needed and mark it -- and only ever move between those.

The encoder count survives server restarts but NOT a brick reboot: after a reboot,
jog to closed and mark it again (the 'open' offset stays valid) -- or home().

DRIFT (Dec 10: count at -3329 with closed = 0): whenever the motor turns while the gears
skip at an end, the count runs on but the jaws don't, and every later open/close is off
by that much (it opened ~4800 deg, skipping most of it). So:
  - no move ever asks for more than one full stroke (FULL_STROKE x the open mark);
  - home(): close for three full strokes -- whatever the count said, the jaws end
    up shut (skipping at the end) -- then count := 0. Done by itself before the FIRST
    move of every program run (a count can be wrong yet look fine: Dec 10, jaws left wide
    open past the mark by a Ctrl-C'd run, count in range, "close" only half closed them),
    and again whenever the count is outside closed - SLACK .. open + SLACK.
"""
import json
import time
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config" / "gripper.json"
GRIP_MARGIN_DEG = 90   # stopping more than this short of closed = something is in the jaws
FULL_STROKE = 1.15     # the longest move: this times the closed->open distance
HOME_STROKE = 3.0      # homing closes this far (x the open mark): the jaws open much wider
                       # than the mark (Dec 10: from wide open, a 1480 close barely closed them)
_HOMED = set()         # ports homed (or marked closed) in this program run
SLACK_DEG = 150        # a count further than this outside closed..open = the count has drifted
KICK_EXTRA = 25        # % extra power for the first moment of a move: the worm gear needs
                       # more to start than to keep turning (Dec 4: at a low duty it
                       # sometimes started, sometimes not)


def kick_duty(duty):
    return min(100, duty + KICK_EXTRA)


def load(path=CONFIG):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def save(cfg, path=CONFIG):
    cfg["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(path).write_text(json.dumps(cfg, indent=2))


class Gripper:
    def __init__(self, brick, duty=40, path=CONFIG):
        cfg = load(path)
        if "port" not in cfg or "open" not in cfg:
            raise RuntimeError("gripper not calibrated: run lab/gripper_jog.py and mark closed + open")
        self.brick = brick
        self.port = cfg["port"]
        self.open_pos = cfg["open"]   # closed is 0 by definition
        self.duty = duty

    def position(self):
        return self.brick.positions([self.port])[self.port]

    def stroke(self):
        return abs(self.open_pos) * FULL_STROKE

    def home(self):
        """Close for more than a full stroke (the jaws end up shut, the gears skip for the
        rest), then call that 0. Only with the jaws EMPTY: an object would be taken as shut."""
        close_dir = -1 if self.open_pos > 0 else 1
        r = self.brick.seek(self.port, close_dir, duty=self.duty, max_deg=abs(self.open_pos) * HOME_STROKE, stall_s=0.3,
                            timeout=30, start_duty=kick_duty(self.duty))
        self.brick.reset([self.port])
        _HOMED.add(self.port)
        return r

    def mark_homed(self):
        """The jaws were just marked closed by hand (gripper_jog c): no need to home."""
        _HOMED.add(self.port)

    def count_ok(self, pos=None):
        pos = self.position() if pos is None else pos
        lo, hi = sorted((0, self.open_pos))
        return lo - SLACK_DEG <= pos <= hi + SLACK_DEG

    def _go(self, target):
        pos = self.position()
        if self.port not in _HOMED or not self.count_ok(pos):
            why = ("first use in this run" if self.port not in _HOMED else
                   "count {:+d} is outside closed 0 .. open {:+d}".format(pos, self.open_pos))
            print("   (gripper: homing -- {}. Closing fully, a few seconds of grinding at the end is "
                  "the gears skipping; jaws must be EMPTY)".format(why))
            self.home()
            pos = self.position()
        dist = min(abs(target - pos), self.stroke())
        if dist < 5:
            return {"position": pos, "stalled": False, "did_not_move": False}
        r = self.brick.seek(self.port, 1 if target > pos else -1, duty=self.duty,
                            max_deg=dist, stall_s=0.3, timeout=30, start_duty=kick_duty(self.duty))
        # Too little power to start the worm gear looks like a stall at the start.
        r["did_not_move"] = bool(r["stalled"]) and abs(r["position"] - pos) < 10
        return r

    def open(self):
        r = self._go(self.open_pos)
        return {"position": r["position"], "did_not_move": r["did_not_move"]}

    def close(self):
        """Close towards the calibrated closed position (0), never past it.
        gripped=True if it stopped well short of closed (something in the jaws);
        did_not_move=True if it never got going (duty too low for the worm gear)."""
        r = self._go(0)
        short = abs(r["position"])
        return {"position": r["position"], "short_of_closed": short,
                "did_not_move": r["did_not_move"],
                "gripped": bool(r["stalled"]) and short > GRIP_MARGIN_DEG and not r["did_not_move"]}
