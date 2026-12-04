"""Gripper control by position limits.

Our worm-drive gripper has no end stop the motor can feel (at the ends the gears skip
and the motor keeps turning), so stall detection cannot find "closed". Instead:
calibrate once with lab/gripper_jog.py -- jog to fully closed and mark it (encoder := 0),
jog to the widest opening needed and mark it -- and only ever move between those.

The encoder count survives server restarts but NOT a brick reboot: after a reboot,
jog to closed and mark it again (the 'open' offset stays valid).
"""
import json
import time
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config" / "gripper.json"
GRIP_MARGIN_DEG = 90   # stopping more than this short of closed = something is in the jaws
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

    def _go(self, target):
        pos = self.position()
        dist = abs(target - pos)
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
