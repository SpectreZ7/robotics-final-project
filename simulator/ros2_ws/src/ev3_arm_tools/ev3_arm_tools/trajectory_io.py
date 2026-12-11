"""Pure-Python helpers (no ROS imports) for turning a joint trajectory into the
EV3 playback file. Kept separate so it can be unit-tested anywhere.

File format (trajectory.json), read by ev3/main.py:
{
  "format": "ev3-arm-trajectory/1",
  "joint_names": ["joint1", "joint2"],
  "units": "deg",            # joint angles at the JOINT (not the motor), URDF convention
  "dt": 0.05,                # seconds between points
  "duration": 3.2,
  "points": [[t, q1, q2], ...]
}
"""
import math

FORMAT = "ev3-arm-trajectory/1"


def concat_segments(segments):
    """segments: list of (times, rows) with times starting near 0.
    Returns one (times, rows) with each segment shifted after the previous one."""
    all_t, all_q = [], []
    offset = 0.0
    for times, rows in segments:
        if not times:
            continue
        start = 1 if all_t and abs(times[0]) < 1e-9 else 0  # drop duplicated joint point
        for t, q in zip(times[start:], rows[start:]):
            all_t.append(offset + t)
            all_q.append(list(q))
        offset = all_t[-1]
    return all_t, all_q


def resample(times, rows, dt):
    """Linear interpolation of rows (list of joint vectors) at a fixed step dt.
    Always includes the exact first and last point."""
    if not times:
        return []
    if len(times) == 1 or times[-1] <= 0:
        return [[0.0] + list(rows[-1])]
    T = times[-1]
    out = []
    k = 0
    n_steps = int(math.floor(T / dt + 1e-9))
    for i in range(n_steps + 1):
        t = i * dt
        while k < len(times) - 2 and times[k + 1] < t:
            k += 1
        t0, t1 = times[k], times[k + 1]
        a = 0.0 if t1 <= t0 else min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        q = [q0 + a * (q1 - q0) for q0, q1 in zip(rows[k], rows[k + 1])]
        out.append([t] + q)
    if T - out[-1][0] > 1e-6:
        out.append([T] + list(rows[-1]))
    return out


def build_file(joint_names, times, rows_rad, dt):
    pts = resample(times, rows_rad, dt)
    pts = [[round(p[0], 4)] + [round(math.degrees(q), 3) for q in p[1:]] for p in pts]
    return {
        "format": FORMAT,
        "joint_names": list(joint_names),
        "units": "deg",
        "dt": dt,
        "duration": pts[-1][0] if pts else 0.0,
        "points": pts,
    }
