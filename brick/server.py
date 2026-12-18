#!/usr/bin/env python3
"""Motor server that runs ON the EV3 brick (ev3dev, Python 3.5 -- no f-strings).

Copy to the brick and run:
    scp brick/server.py robot@<brick-ip>:~
    ssh robot@<brick-ip>          (password: maker)
    python3 server.py             (listens on TCP 5000)

Protocol: one JSON object per line in, one JSON object per line out.
    {"op": "scan"}                                  -> {"A": "lego-ev3-l-motor", ...}
    {"op": "state", "ports": ["A"]}                 -> {"A": {"position": 12, ...}}
    {"op": "reset", "ports": ["A"]}                 -> sets encoder to 0
    {"op": "move", "port": "A", "deg": 30, "dps": 90}       relative, non-blocking
    {"op": "move_to", "port": "A", "pos": 0, "dps": 90}     absolute, non-blocking
    {"op": "move_many", "targets": {"A": 60, "C": 20}, "dps": 90}
                         absolute, non-blocking; speeds scaled so all motors arrive together
    {"op": "wait", "ports": ["A"], "timeout": 10, "stall_s": 0.3}
                         blocks until stopped; stops ALL motors on a stall (far too little progress)
    {"op": "seek", "port": "A", "direction": -1, "duty": 40, "max_deg": 3600}
                         push at a fixed power until it stops moving or turns max_deg; blocks.
                         Limited force: use to find end stops and to grip.
    {"op": "stop"}    brake all motors
    {"op": "coast"}   cut power to all motors
    {"op": "gains", "ports": ["A"], "speed_p": 1500, "speed_i": 180}
                      the speed controller's gains (omit values to just read them); a higher
                      speed_i pushes harder, sooner, when a load slows the motor down
Reply: {"ok": true, "result": ...} or {"ok": false, "error": "..."}

The laptop does all the thinking; this file should stay small.
"""
import json
import socket
import socketserver
import sys
import time

from ev3dev2 import DeviceNotFound
from ev3dev2.motor import Motor, SpeedDPS, OUTPUT_A, OUTPUT_B, OUTPUT_C, OUTPUT_D

PORTS = {"A": OUTPUT_A, "B": OUTPUT_B, "C": OUTPUT_C, "D": OUTPUT_D}
motors = {}


def scan():
    motors.clear()
    for name in sorted(PORTS):
        try:
            motors[name] = Motor(PORTS[name])
        except DeviceNotFound:
            pass
    return {name: m.driver_name for name, m in motors.items()}


def motor(port):
    if port not in motors:
        raise ValueError("no motor on port {} (found: {})".format(port, sorted(motors)))
    return motors[port]


def ports_arg(cmd):
    return cmd.get("ports") or sorted(motors)


def stop_all(action="brake"):
    # each motor on its own: one that has come unplugged must not leave the rest powered
    # (Dec 17: the gripper's cable came loose, the coast failed on A, and B and C stayed
    # holding after the laptop disconnected -- the arm could not be moved by hand)
    for name, m in list(motors.items()):
        try:
            m.stop(stop_action=action)
        except Exception as e:
            print("could not {} motor {}: {}".format(action, name, e))


MIN_DPS = 5  # below this EV3 speed regulation gets jerky

# What each motor was last told to do, so wait() knows how fast it should be moving
# and where it should stop. {port: (dps, absolute target or None)}
commanded = {}


def command_move(port, dps, target):
    commanded[port] = (abs(float(dps)), target)


def move_many(targets, dps):
    """Start several motors towards absolute targets so they all arrive together.

    The motor with the longest way to go runs at dps; the others are slowed in
    proportion. Moves under 1 degree are skipped.
    """
    targets = {p: int(round(v)) for p, v in targets.items()}
    deltas = {p: abs(targets[p] - motor(p).position) for p in targets}
    biggest = max(deltas.values()) if deltas else 0
    speeds = {}
    if biggest < 1:
        return {"speeds": speeds}
    for p, d in deltas.items():
        if d >= 1:
            speeds[p] = max(dps * d / biggest, MIN_DPS)
    for p, s in speeds.items():  # start back-to-back to keep the skew small
        command_move(p, s, targets[p])
        motor(p).on_to_position(SpeedDPS(s), targets[p], brake=True, block=False)
    return {"speeds": speeds}


# Stall detection by PROGRESS, not by ev3dev's "stalled" flag (unreliable: set at every
# start and constantly at low speed) and not by "encoder exactly still" (a motor jammed
# against a stop jitters a degree or two as the parts flex, which hid a stall before).
STALL_GRACE_S = 0.3      # ignore the first moments of a move while it speeds up
STALL_WINDOW_S = 0.3     # look at progress over this window...
STALL_MIN_DEG = 8        # ...but at least long enough to expect this many degrees
STALL_FRACTION = 0.25    # stalled if it moved less than this fraction of the expected
NEAR_TARGET_DEG = 3      # creeping onto the target at the end of a move is not a stall


class StallWatch:
    """Per-motor history of positions; says when progress is far below the speed."""

    def __init__(self, dps, window_s):
        self.dps = dps
        self.window = max(window_s, STALL_MIN_DEG / dps) if dps > 0 else window_s
        self.hist = []

    def update(self, t, pos):
        self.hist.append((t, pos))
        while len(self.hist) > 1 and self.hist[1][0] <= t - self.window:
            self.hist.pop(0)

    def _moved(self, t):
        """Degrees moved over the window, or None if there is not enough history yet."""
        if t < STALL_GRACE_S or self.hist[0][0] > t - self.window + 0.02:
            return None
        positions = [p for _, p in self.hist]
        return max(positions) - min(positions)

    def stalled(self, t):
        moved = self._moved(t)
        return moved is not None and moved < max(2.0, STALL_FRACTION * self.dps * self.window)

    def settled(self, t):
        """Not moving any more (used when already within NEAR_TARGET_DEG of the target)."""
        moved = self._moved(t)
        return moved is not None and moved < 2.0


def wait(ports, timeout, stall_s=STALL_WINDOW_S):
    """Poll until every port has stopped. A stall on any port stops everything.

    Returns a short trace of (t, port, position, state) so failures can be diagnosed.
    """
    t0 = time.time()
    watch = {p: StallWatch(commanded.get(p, (0, None))[0], stall_s) for p in ports}
    finished_at = {}
    settled = {}  # port -> final error (deg) for motors stopped just short of the target
    trace = []
    last_trace = -1.0

    peak = {p: 0 for p in ports}    # most power (duty %) each motor used: 100 = all it has

    def result(done, stalled, timed_out):
        return {"done": done, "stalled": stalled, "timed_out": timed_out,
                "finished_at": finished_at, "settled": settled, "trace": trace, "peak_duty": peak}

    while True:
        t = time.time() - t0
        states = {p: motor(p).state for p in ports}
        for p in ports:
            if t > 0.05 and p not in finished_at and "running" not in states[p]:
                finished_at[p] = round(t, 3)
        if t - last_trace >= 0.05:
            last_trace = t
            for p in ports:
                trace.append([round(t, 3), p, motor(p).position, states[p]])
            while len(trace) > 60:  # keep the first 20 rows and the most recent 40
                del trace[20]

        for p in ports:
            peak[p] = max(peak[p], abs(motor(p).duty_cycle))
        stalled = []
        for p, s in states.items():
            pos = motor(p).position
            watch[p].update(t, pos)
            target = commanded.get(p, (0, None))[1]
            near = target is not None and abs(pos - target) <= NEAR_TARGET_DEG
            if "running" not in s:
                continue
            if near:
                # Stuck a degree or two short of the target (friction, a cable pulling
                # back): call it arrived and hold here, rather than pushing until timeout.
                if watch[p].settled(t):
                    motor(p).stop(stop_action="hold")
                    settled[p] = pos - target
            elif watch[p].stalled(t):
                stalled.append(p)
        if stalled:
            stop_all()
            return result(False, stalled, False)
        if t > 0.05 and not any("running" in s for s in states.values()):
            return result(True, [], False)
        if t > timeout:
            stop_all()
            return result(False, [], True)
        time.sleep(0.01)


KICK_DEG = 20    # start_duty is used until the motor has turned this far...
KICK_S = 0.5     # ...or for this long, whichever comes first


def seek(port, direction, duty, max_deg, stall_s, timeout, start_duty=None):
    """Push one motor at a FIXED POWER (duty %, not a speed) until it stops moving or
    has turned max_deg. Limited power means limited force on whatever stops it --
    use this to find end stops and to grip. Returns where it stopped and why.

    start_duty: a short kick of more power to get going (a worm gear needs more to
    start than to keep turning), then down to duty for the rest."""
    m = motor(port)
    start = m.position
    sign = 1 if direction > 0 else -1
    duty = max(5, min(100, abs(int(duty))))
    kick = max(duty, min(100, abs(int(start_duty or duty))))
    commanded[port] = (0, None)
    m.duty_cycle_sp = sign * kick
    m.run_direct()
    kicking = kick > duty
    t0 = time.time()
    hist = []
    trace = []
    try:
        while True:
            t = time.time() - t0
            pos = m.position
            if kicking and (abs(pos - start) >= KICK_DEG or t >= KICK_S):
                m.duty_cycle_sp = sign * duty   # going now: drop to the gentle power
                kicking = False
            hist.append((t, pos))
            while len(hist) > 1 and hist[1][0] <= t - stall_s:
                hist.pop(0)
            if not trace or t - trace[-1][0] >= 0.05:
                trace.append([round(t, 3), port, pos, ["run-direct"]])
                while len(trace) > 60:
                    del trace[20]
            if abs(pos - start) >= max_deg:
                return {"position": pos, "stalled": False, "reason": "max", "trace": trace}
            window_full = hist[0][0] <= t - stall_s + 0.02
            if t > STALL_GRACE_S and window_full:
                moved = max(p for _, p in hist) - min(p for _, p in hist)
                if moved < 3:
                    return {"position": pos, "stalled": True, "reason": "stopped moving",
                            "trace": trace}
            if t > timeout:
                return {"position": pos, "stalled": False, "reason": "timeout", "trace": trace}
            time.sleep(0.01)
    finally:
        m.stop(stop_action="brake")


def handle(cmd):
    op = cmd["op"]
    if op == "scan":
        return scan()
    if op == "state":
        return {p: {"position": motor(p).position,
                    "speed": motor(p).speed,
                    "duty": motor(p).duty_cycle,
                    "state": motor(p).state} for p in ports_arg(cmd)}
    if op == "reset":
        for p in ports_arg(cmd):
            motor(p).position = 0
        return None
    if op == "move":
        p, dps = cmd["port"], cmd.get("dps", 90)
        command_move(p, dps, motor(p).position + int(round(cmd["deg"])))
        motor(p).on_for_degrees(SpeedDPS(dps), cmd["deg"], brake=True, block=False)
        return None
    if op == "move_to":
        p, dps, pos = cmd["port"], cmd.get("dps", 90), int(round(cmd["pos"]))
        command_move(p, dps, pos)
        motor(p).on_to_position(SpeedDPS(dps), pos, brake=True, block=False)
        return None
    if op == "move_many":
        return move_many(cmd["targets"], float(cmd.get("dps", 90)))
    if op == "wait":
        return wait(ports_arg(cmd), cmd.get("timeout", 10.0), cmd.get("stall_s", STALL_WINDOW_S))
    if op == "seek":
        return seek(cmd["port"], cmd.get("direction", 1), cmd.get("duty", 40),
                    cmd.get("max_deg", 3600), cmd.get("stall_s", 0.3), cmd.get("timeout", 30.0),
                    cmd.get("start_duty"))
    if op == "stop":
        stop_all("brake")
        return None
    if op == "coast":
        stop_all("coast")
        return None
    if op == "gains":
        out = {}
        for p in ports_arg(cmd):
            m = motor(p)
            for k in ("speed_p", "speed_i", "speed_d"):
                if cmd.get(k) is not None:
                    setattr(m, k, int(cmd[k]))
            out[p] = {"speed_p": m.speed_p, "speed_i": m.speed_i, "speed_d": m.speed_d}
        return out
    raise ValueError("unknown op: {}".format(op))


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        print("client connected:", self.client_address)
        try:
            for raw in self.rfile:
                line = raw.decode().strip()
                if not line:
                    continue
                try:
                    reply = {"ok": True, "result": handle(json.loads(line))}
                except Exception as e:  # report to the laptop, keep serving
                    reply = {"ok": False, "error": "{}: {}".format(type(e).__name__, e)}
                self.wfile.write((json.dumps(reply) + "\n").encode())
        finally:
            stop_all("coast")  # never leave motors powered without a client
            print("client disconnected, motors coasted")


class Server(socketserver.TCPServer):
    # IPv6 socket on "::" also accepts IPv4 on Linux, so this serves both the USB
    # link-local IPv6 address (fe80::...) and any IPv4 address the brick has.
    address_family = socket.AF_INET6
    allow_reuse_address = True

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)  # accept IPv4 too
        socketserver.TCPServer.server_bind(self)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    print("motors found:", scan())
    print("listening on port", port)
    Server(("::", port), Handler).serve_forever()
