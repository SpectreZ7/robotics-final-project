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
                         blocks until stopped; stops ALL motors on a stall (no encoder change for stall_s)
    {"op": "stop"}    brake all motors
    {"op": "coast"}   cut power to all motors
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
    for m in motors.values():
        m.stop(stop_action=action)


MIN_DPS = 5  # below this EV3 speed regulation gets jerky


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
        motor(p).on_to_position(SpeedDPS(s), targets[p], brake=True, block=False)
    return {"speeds": speeds}


STALL_GRACE_S = 0.3    # ignore "stalled" right after a start: speed is still ~0 then
STALL_NOMOVE_S = 0.3   # ...and only believe it if the encoder has not changed for this long.
# ev3dev raises "stalled" spuriously at low speeds (~5-10 deg/s) while the motor is
# still turning; a motor pressed against an obstacle stops changing position.


def wait(ports, timeout, stall_s=STALL_NOMOVE_S):
    """Poll until every port has stopped. A sustained stall on any port stops everything.

    Returns a short trace of (t, port, position, state) so failures can be diagnosed.
    """
    t0 = time.time()
    last_pos = {}
    last_move = {}
    finished_at = {}
    trace = []
    last_trace = -1.0

    def result(done, stalled, timed_out):
        return {"done": done, "stalled": stalled, "timed_out": timed_out,
                "finished_at": finished_at, "trace": trace}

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

        stalled = []
        for p, s in states.items():
            pos = motor(p).position
            if pos != last_pos.get(p):
                last_pos[p] = pos
                last_move[p] = t
            if ("stalled" in s and "running" in s and t > STALL_GRACE_S
                    and t - last_move[p] >= stall_s):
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


def handle(cmd):
    op = cmd["op"]
    if op == "scan":
        return scan()
    if op == "state":
        return {p: {"position": motor(p).position,
                    "speed": motor(p).speed,
                    "state": motor(p).state} for p in ports_arg(cmd)}
    if op == "reset":
        for p in ports_arg(cmd):
            motor(p).position = 0
        return None
    if op == "move":
        motor(cmd["port"]).on_for_degrees(SpeedDPS(cmd.get("dps", 90)), cmd["deg"],
                                          brake=True, block=False)
        return None
    if op == "move_to":
        motor(cmd["port"]).on_to_position(SpeedDPS(cmd.get("dps", 90)), int(round(cmd["pos"])),
                                          brake=True, block=False)
        return None
    if op == "move_many":
        return move_many(cmd["targets"], float(cmd.get("dps", 90)))
    if op == "wait":
        return wait(ports_arg(cmd), cmd.get("timeout", 10.0), cmd.get("stall_s", STALL_NOMOVE_S))
    if op == "stop":
        stop_all("brake")
        return None
    if op == "coast":
        stop_all("coast")
        return None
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
