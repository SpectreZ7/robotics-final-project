"""Where the live view's labels go (rviz_mirror.py): never on the arm, an obstacle, a dot or
another label, and as big on screen as the title on top.

RViz looks straight down with a perspective camera (rviz/live_view.rviz), and zooms by
raising the table towards it (rviz/live_view.py). So something h cm above the table shows
where a table point (dist / (dist - h)) times further from the middle would, dist being how
far the camera is from the table. All of this is worked out in what the viewer SEES, as
table cm ("apparent"): each object where it shows, each label where it should show, then
put back at its height so it shows there.

    markers = layout(markers, view, arm_caps, title)

markers: the scene's marker specs (live_scene.Scene's). Text specs are the labels to place;
cylinders, boxes and dots are objects to keep off; line strips (paths) are kept off if
there is room. arm_caps: [(a, b, radius, height)] the arm as drawn (table cm).
"""
import math
import re
import textwrap

import time

import numpy as np

VIEW_DISTANCE_CM = 111.0       # rviz/live_view.py VIEW_DISTANCE: camera to table without zoom
SCREEN_MIDDLE_CM = (40.0, 28.0)  # the table point in the middle without zoom (live_view HOME_VIEW)
VISIBLE_HALF_CM = (48.0, 40.0)   # what shows either side of the middle without zoom (a typical window)
TITLE = {"at": (40.0, -5.0), "h": 12.0, "size": 2.3, "width": 60}   # live_view.py / live_scene.py
CHAR_W, SPACE_W, LINE_H = 0.42, 0.45, 1.5   # live_view.py's text layout, in text heights


def text_w(word):
    """Width of a word in text heights: as live_view.py: RViz's font is proportional, so capitals and
    digits take more room than lower case, and i l . , ( ) less."""
    w = 0.0
    for c in word:
        if c in "il.,:;!|'`()[]{}":
            w += 0.28
        elif c in "mwMW":
            w += 0.7
        elif c.isupper():
            w += 0.56
        elif c.isdigit():
            w += 0.48
        else:
            w += CHAR_W
    return w
LABEL_H_CM = 13.0              # labels float just above the obstacles (12 cm) so nothing hides them
PAD = 1.0                      # free room between a label and an object, in text heights
LABEL_PAD = 0.8                # ... and between two labels
BACKING = 0.5                  # dark backing under each label: this much (text heights) wider and taller
BACKING_COLOUR = [0.06, 0.06, 0.06, 0.72]
RINGS = (0.0, 0.7, 1.4, 2.3, 3.4, 4.8, 6.5, 8.5)
KEEP = 0.4                     # a label already placed stays while this much of the room (PAD) is free
MAX_JUMPS = 1                  # times a label may move at once when something covers it
LATE_JUMP_S = 1.0              # after that, one more move only if it stays covered this long (s)
DIRECTIONS = 16


def _app_factor(dist, h):
    return dist / max(dist - h, 1e-6)


def _box(centre, text, size):
    lines = text.split("\n")
    w = max(sum(text_w(wd) for wd in ln.split()) + max(0, len(ln.split()) - 1) * SPACE_W for ln in lines) * size
    h = len(lines) * LINE_H * size
    c = np.asarray(centre, float)
    return c - [w / 2, h / 2], c + [w / 2, h / 2]


def _seg_box_dist(A, B, lo, hi):
    """Distance from each segment A[i]-B[i] to the box lo..hi (0 if it crosses it)."""
    d = B - A
    t0, t1 = np.zeros(len(A)), np.ones(len(A))
    ok = np.ones(len(A), bool)
    for ax in (0, 1):
        for p, q in ((-d[:, ax], A[:, ax] - lo[ax]), (d[:, ax], hi[ax] - A[:, ax])):
            zero = np.abs(p) < 1e-12
            ok &= ~(zero & (q < 0))
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(zero, 0.0, q / np.where(zero, 1.0, p))
            t0 = np.where(~zero & (p < 0), np.maximum(t0, r), t0)
            t1 = np.where(~zero & (p > 0), np.minimum(t1, r), t1)
    crosses = ok & (t0 <= t1)

    def pt_box(P):
        dx = np.maximum(np.maximum(lo[0] - P[:, 0], 0), P[:, 0] - hi[0])
        dy = np.maximum(np.maximum(lo[1] - P[:, 1], 0), P[:, 1] - hi[1])
        return np.hypot(dx, dy)
    dd = np.maximum((d ** 2).sum(1), 1e-12)
    best = np.minimum(pt_box(A), pt_box(B))
    for c in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])):
        t = np.clip(((c - A) * d).sum(1) / dd, 0, 1)
        best = np.minimum(best, np.hypot(*(A + t[:, None] * d - c).T))
    return np.where(crosses, 0.0, best)


class _Keepoff:
    """Capsules (apparent table cm) a label box must not touch."""

    def __init__(self):
        self.a, self.b, self.r = [], [], []

    def add(self, a, b, r):
        self.a.append(a), self.b.append(b), self.r.append(r)

    def arrays(self):
        if not self.a:
            return None
        return np.asarray(self.a, float), np.asarray(self.b, float), np.asarray(self.r, float)

    @staticmethod
    def hits(arr, lo, hi, pad):
        if arr is None:
            return 0
        A, B, R = arr
        return int((_seg_box_dist(A, B, lo, hi) < R + pad).sum())


def _key(m, seen):
    """A label's identity from frame to frame: the name it was given ("key"), else its text
    with the numbers left out (a live angle keeps its place as it counts), its colour, and
    which of those it is."""
    if m.get("key"):
        return (m["key"],)
    base = (re.sub(r"[-+]?\d+(\.\d+)?", "#", m.get("text", "")), tuple(round(float(v), 2) for v in m.get("color", [1, 1, 1, 1])))
    seen[base] = seen.get(base, -1) + 1
    return base + (seen[base],)


def layout(markers, view, arm_caps=(), title="", memory=None):
    """-> the markers with every label at a free spot and sized like the title.
    memory (a dict kept between frames): each label stays where it was (beside what it
    names) while that is still free, and moves at most MAX_JUMPS times while it is up, plus
    once more if it then stays covered for LATE_JUMP_S."""
    z = float(view["zoom"])
    c = np.asarray(view["center_cm"], float)
    mid = np.asarray(SCREEN_MIDDLE_CM, float)
    dist = VIEW_DISTANCE_CM / z

    def app(p, h):                 # where a point h cm up shows (table cm)
        return c + (np.asarray(p[:2], float) - c) * _app_factor(dist, h)

    def act(q, h):                 # where to put something h cm up so it shows at q
        return c + (np.asarray(q, float) - c) / _app_factor(dist, h)

    def from_screen(s):            # a spot on the screen (table cm without zoom) -> table cm now
        return c + (np.asarray(s, float) - mid) / z

    # the title's text height as it shows, without zoom: every label is that big on screen
    t_size = TITLE["size"] * _app_factor(VIEW_DISTANCE_CM, TITLE["h"])
    size = t_size / z

    hard, soft = _Keepoff(), _Keepoff()
    labels, out = [], []
    for m in markers:
        kind = m.get("type")
        pts = m.get("points_cm") or []
        if kind == "text":
            labels.append(m)
            continue
        out.append(m)
        if kind == "cylinder" and pts:
            p, sc = pts[0], m.get("scale_cm", [1, 1, 1])
            h = -p[2] + sc[2] / 2 if len(p) > 2 else sc[2]
            q = app(p, h)
            hard.add(q, q, sc[0] / 2 * _app_factor(dist, h))
        elif kind == "cube" and pts:
            p, sc, yaw = pts[0], m.get("scale_cm", [1, 1, 1]), float(m.get("yaw", 0.0))
            h = -p[2] + sc[2] / 2 if len(p) > 2 else sc[2]
            u = np.array([math.cos(yaw), math.sin(yaw)]) * (sc[0] / 2 - sc[1] / 2)
            f = _app_factor(dist, h)
            hard.add(app(np.asarray(p[:2]) - u, h), app(np.asarray(p[:2]) + u, h), sc[1] / 2 * f)
        elif kind == "points":
            r = float(m.get("size_cm", 1.0)) / 2
            for p in pts:
                h = -p[2] if len(p) > 2 else 0.0
                q = app(p, h)
                hard.add(q, q, r * _app_factor(dist, h))
        elif kind == "line_strip" and len(pts) > 1:
            step = max(1, len(pts) // 60)
            P = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
            for p0, p1 in zip(P[:-1], P[1:]):
                h = -p0[2] if len(p0) > 2 else 0.0
                soft.add(app(p0, h), app(p1, h), float(m.get("size_cm", 0.5)) / 2 * _app_factor(dist, h))
    for a, b, r, h in arm_caps:
        f = _app_factor(dist, h)
        hard.add(app(a, h), app(b, h), r * f)
    # the title: a box at the top of the screen
    lines = [ln for part in title.split("\n") for ln in (textwrap.wrap(part, TITLE["width"]) or [""])] if title else []
    if lines:
        ts = mid + (np.asarray(TITLE["at"], float) - mid) * _app_factor(VIEW_DISTANCE_CM, TITLE["h"])
        w = max(sum(text_w(wd) for wd in ln.split()) + max(0, len(ln.split()) - 1) * SPACE_W for ln in lines) * t_size
        hh = len(lines) * LINE_H * t_size
        lo, hi = from_screen(ts - [w / 2, hh / 2]), from_screen(ts + [w / 2, hh / 2])
        hard.add((lo + hi) / 2 - [(hi - lo)[0] / 2, 0], (lo + hi) / 2 + [(hi - lo)[0] / 2, 0], (hi - lo)[1] / 2)
    vis_lo = from_screen(mid - VISIBLE_HALF_CM)
    vis_hi = from_screen(mid + VISIBLE_HALF_CM)
    H, S = hard.arrays(), soft.arrays()

    placed = []                    # label boxes so far (apparent)
    pad, lpad = PAD * size, LABEL_PAD * size
    dirs = [(math.cos(2 * math.pi * i / DIRECTIONS), math.sin(2 * math.pi * i / DIRECTIONS)) for i in range(DIRECTIONS)]
    memory = {} if memory is None else memory
    clock = time.monotonic()
    now, seen = {}, {}

    def free(q, half, k):          # nothing within k x the room, and on screen
        lo, hi = q - half, q + half
        if not ((lo >= vis_lo).all() and (hi <= vis_hi).all()):
            return False
        return not (_Keepoff.hits(H, lo, hi, k * pad) or any(
            (lo < bh + k * lpad).all() and (bl - k * lpad < hi).all() for bl, bh in placed))

    def search(want, half):
        best, best_cost = None, None
        for ring in RINGS:
            cands = [want] if ring == 0 else [want + np.array([dx * (half[0] + ring * size), dy * (half[1] + ring * size)])
                                              for dx, dy in dirs]
            for q in cands:
                lo, hi = q - half, q + half
                inside = (lo >= vis_lo).all() and (hi <= vis_hi).all()
                if _Keepoff.hits(H, lo, hi, pad) or any(
                        (lo < bh + lpad).all() and (bl - lpad < hi).all() for bl, bh in placed):
                    continue
                cost = ring + 3.0 * _Keepoff.hits(S, lo, hi, pad) + (0 if inside else 50.0)
                if best_cost is None or cost < best_cost:
                    best, best_cost = q, cost
            if best_cost is not None and best_cost <= ring:     # nothing better further out
                break
        return best

    # labels that stay where they were go first, so new and moving ones find room round them
    # (a label that has used its moves stays even when covered; the others must not land on it)
    todo, later = [], []
    for m in labels:
        if m.get("ns") == "stage":
            out.append(m)
            continue
        p = m["points_cm"][0]
        h0 = -p[2] if len(p) > 2 else 0.0
        want = app(p, h0)          # where it was meant to show
        lo0, hi0 = _box(want, m.get("text", ""), size)
        half = (hi0 - lo0) / 2
        key = _key(m, seen)
        mem = memory.get(key)
        if mem is None:            # new: the nearest spot with room round it
            later.append((m, key, want, half, 0, None))
            continue
        # where it was, beside what it names, while that is still free
        best = want + np.asarray(mem["off"]) * size
        jumps = mem["jumps"]
        if free(best, half, KEEP):
            todo.append((m, key, want, half, best, jumps, None))
            placed.append((best - half, best + half))
            continue
        covered = mem.get("covered") or clock
        if jumps < MAX_JUMPS or (jumps == MAX_JUMPS and clock - covered >= LATE_JUMP_S):
            later.append((m, key, want, half, jumps, best))
        else:                      # covered, but it has moved enough: it stays (it shows on top)
            todo.append((m, key, want, half, best, jumps, covered))
            placed.append((best - half, best + half))
    for m, key, want, half, jumps, was in later:
        best, covered = search(want, half), None
        if best is not None and was is not None:
            jumps += 1
        elif best is None:         # no room: it stays where it was (or where it was meant to be)
            best = was if was is not None else want
            covered = None if was is None else (memory[key].get("covered") or clock)
        todo.append((m, key, want, half, best, jumps, covered))
        placed.append((best - half, best + half))

    for m, key, want, half, best, jumps, covered in todo:
        now[key] = {"off": ((best - want) / size).tolist(), "jumps": jumps, "covered": covered}
        # a dark backing just under the label (RViz has no text outline, and draws text in no
        # fixed order, so copies as an outline would cover it): readable on any colour
        hb = LABEL_H_CM - 0.5
        fb = _app_factor(dist, hb)
        qb = act(best, hb)
        w, hh = 2 * half + BACKING * size
        out.append({"type": "cube", "points_cm": [[float(qb[0]), float(qb[1]), -hb]], "yaw": 0.0,
                    "scale_cm": [float(w / fb), float(hh / fb), 0.1], "color": BACKING_COLOUR, "ns": "backing"})
        q = act(best, LABEL_H_CM)
        mm = dict(m)
        mm["points_cm"] = [[float(q[0]), float(q[1]), -LABEL_H_CM]]
        mm["size_cm"] = size / _app_factor(dist, LABEL_H_CM)
        out.append(mm)
    memory.clear()                 # a label gone is forgotten: when it comes back it is placed afresh
    memory.update(now)
    return out
