#!/usr/bin/env pybricks-micropython
"""Play a MoveIt-planned trajectory (trajectory.json) on the 2-joint EV3 arm.

Start screen:  CENTER = home + run,  UP = direction test,  DOWN = home only.
Afterwards run_log.csv on the brick holds commanded vs. measured angles.
"""
from pybricks.hubs import EV3Brick
from pybricks.ev3devices import Motor
from pybricks.parameters import Button, Stop
from pybricks.tools import wait, StopWatch

try:
    import ujson as json
except ImportError:
    import json

import arm_config as cfg

ev3 = EV3Brick()


def say(*lines):
    ev3.screen.clear()
    for line in lines:
        ev3.screen.print(line)
    print(" | ".join(str(l) for l in lines))


def wait_button(allowed):
    """Block until one of `allowed` is pressed and released; return it."""
    while True:
        pressed = ev3.buttons.pressed()
        for b in allowed:
            if b in pressed:
                while ev3.buttons.pressed():
                    wait(10)
                return b
        wait(20)


def make_motor(j):
    if j["gears"]:
        return Motor(j["port"], j["direction"], j["gears"])
    return Motor(j["port"], j["direction"])


def clamp(j, q):
    return max(j["min_deg"], min(j["max_deg"], q))


def stalled(m):
    try:
        return m.control.stalled()
    except AttributeError:
        return False


def home(motors):
    if cfg.HOMING == "stall":
        say("Homing (stall)...")
        for j, m in zip(cfg.JOINTS, motors):
            m.run_until_stalled(j["home_speed"], Stop.HOLD, 40)
            m.reset_angle(j["home_angle_deg"])
            m.run_target(abs(j["home_speed"]), 0, Stop.HOLD, True)
    else:
        say("Put arm in ZERO pose", "(links straight, +x)", "then press CENTER")
        for m in motors:
            m.stop()  # let it be moved by hand
        wait_button([Button.CENTER])
        for m in motors:
            m.reset_angle(0)
            m.hold()
    say("Homed")


def move_together(motors, targets, speed):
    """Move all joints to targets so they arrive at the same time (unplanned move!)."""
    deltas = [abs(t - m.angle()) for m, t in zip(motors, targets)]
    longest = max(deltas)
    if longest < 0.5:
        return
    duration = longest / speed
    for m, t, d in zip(motors, targets, deltas):
        m.run_target(max(d / duration, 5), t, Stop.HOLD, False)
    sw = StopWatch()
    while sw.time() < duration * 1000 + 1500:
        if all(abs(m.angle() - t) < 2 for m, t in zip(motors, targets)):
            break
        wait(20)


def load_trajectory():
    with open(cfg.TRAJECTORY_FILE) as f:
        data = json.load(f)
    names = [j["name"] for j in cfg.JOINTS]
    order = [data["joint_names"].index(n) for n in names]  # file order -> config order
    pts = []
    for p in data["points"]:
        q = [clamp(j, p[1 + k]) for j, k in zip(cfg.JOINTS, order)]
        pts.append([p[0]] + q)
    return data, pts


def play(motors, pts):
    log = []
    sw = StopWatch()
    for p in pts:
        t_ms = p[0] * 1000.0 * cfg.TIME_SCALE
        while sw.time() < t_ms:
            wait(2)
        for m, q in zip(motors, p[1:]):
            m.track_target(q)
        log.append([sw.time()] + p[1:] + [m.angle() for m in motors])
        if any(stalled(m) for m in motors):
            for m in motors:
                m.hold()
            return log, "STALL at t=%.2fs" % p[0]
    final = pts[-1][1:]
    for m, q in zip(motors, final):
        m.run_target(30, q, Stop.HOLD, False)
    wait(500)
    log.append([sw.time()] + final + [m.angle() for m in motors])
    return log, "OK"


def write_log(log, status):
    n = len(cfg.JOINTS)
    names = [j["name"] for j in cfg.JOINTS]
    with open(cfg.LOG_FILE, "w") as f:
        f.write("# status: %s\n" % status)
        f.write(",".join(["t_ms"] + [x + "_cmd" for x in names] + [x + "_meas" for x in names]) + "\n")
        for row in log:
            f.write(",".join("%.2f" % v for v in row) + "\n")
    errs = [max(abs(r[1 + i] - r[1 + n + i]) for r in log) for i in range(n)]
    return errs


def direction_test(motors):
    for j, m in zip(cfg.JOINTS, motors):
        say(j["name"] + " -> +20 deg", "must turn COUNTER-", "CLOCKWISE from above")
        start = m.angle()
        m.run_target(30, start + 20, Stop.HOLD, True)
        wait(800)
        m.run_target(30, start, Stop.HOLD, True)
        wait(400)
    say("Wrong way? flip", "'direction' in", "arm_config.py")
    wait(4000)


def main():
    motors = [make_motor(j) for j in cfg.JOINTS]
    tool = Motor(cfg.TOOL["port"]) if cfg.TOOL else None

    say("EV3 arm player", "CENTER: run", "UP: direction test", "DOWN: home only")
    choice = wait_button([Button.CENTER, Button.UP, Button.DOWN])
    if choice == Button.UP:
        direction_test(motors)
        return
    home(motors)
    if choice == Button.DOWN:
        return

    data, pts = load_trajectory()
    say("Loaded %d pts" % len(pts), "%.1f s" % (data["duration"] * cfg.TIME_SCALE))

    start = pts[0][1:]
    gap = max(abs(m.angle() - q) for m, q in zip(motors, start))
    if gap > cfg.START_TOLERANCE_DEG:
        say("Plan starts %.0f deg" % gap, "away from the arm.", "CENTER: move there", "DOWN: abort")
        if wait_button([Button.CENTER, Button.DOWN]) == Button.DOWN:
            return
        move_together(motors, start, cfg.MOVE_TO_START_SPEED)

    say("Running...")
    log, status = play(motors, pts)
    if status == "OK" and tool and (cfg.PRESS_AT_END or data.get("press")):
        tool.run_angle(cfg.TOOL["speed"], cfg.TOOL["press_deg"], Stop.HOLD, True)
        tool.run_angle(cfg.TOOL["speed"], -cfg.TOOL["press_deg"], Stop.HOLD, True)
    errs = write_log(log, status)
    say(status, "max err " + " ".join("%.1f" % e for e in errs), "log: " + cfg.LOG_FILE)
    ev3.speaker.beep(880 if status == "OK" else 220, 300)
    wait(3000)


main()
