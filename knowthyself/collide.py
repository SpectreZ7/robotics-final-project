"""Getting round obstacles without ANY part of the arm touching them.

The body comes from the learned chain (knowthyself/chain.py): each link is a capsule (a
fat line) from its joint to the next joint, the last one out past the grab point to the
jaw tips; when carrying, the object is a disc at the grab point. Obstacles are boxes on
the table, found by their ArUco markers (obstacles_from_markers) and kept as capsules too.
Everything is in the table plane: the obstacle is taller than the arm, so the arm can only
go round it.

Planning is in joint space: a grid over the joint ranges, each cell free or not (does the
body clear every obstacle by `margin` there?), then A* from the arm's pose to the nearest
free way of putting the grab point on the target, then the path shortened wherever a
straight joint move stays clear. With 2 joints that grid is also the picture to show:
the arm's whole world, the obstacle drawn as the poses it forbids.
"""
import heapq
import itertools
import math

import numpy as np

DEG = math.pi / 180


# ----------------------------------------------------------------------------
# Geometry (2-D: segment distances, exact)
# ----------------------------------------------------------------------------
def _point_seg(p, a, b):
    """Distance from points p to segments a-b; all (..., 2), broadcast."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def seg_seg(a, b, c, d):
    """Distance between segments a-b and c-d (broadcast). In the plane it is 0 if they
    cross, else the least of the 4 endpoint-to-segment distances."""
    d1, d2 = _cross(c, d, a), _cross(c, d, b)
    d3, d4 = _cross(a, b, c), _cross(a, b, d)
    cross = (d1 * d2 < 0) & (d3 * d4 < 0)
    m = np.minimum(np.minimum(_point_seg(a, c, d), _point_seg(b, c, d)),
                   np.minimum(_point_seg(c, a, b), _point_seg(d, a, b)))
    return np.where(cross, 0.0, m)


# ----------------------------------------------------------------------------
# Obstacles
# ----------------------------------------------------------------------------
class Obstacle:
    """A box on the table as a capsule: axis a-b (cm), radius r (half its depth)."""

    def __init__(self, a, b, r, ids=()):
        self.a, self.b, self.r = np.asarray(a, float), np.asarray(b, float), float(r)
        self.ids = list(ids)

    def outline(self, n=24):
        """Points round the capsule, for drawing."""
        d = self.b - self.a
        ang = math.atan2(d[1], d[0])
        pts = []
        for centre, start in ((self.b, ang - math.pi / 2), (self.a, ang + math.pi / 2)):
            for t in np.linspace(start, start + math.pi, n // 2):
                pts.append(centre + self.r * np.array([math.cos(t), math.sin(t)]))
        return np.array(pts)

    def __repr__(self):
        return "Obstacle(markers {}, from ({:.1f}, {:.1f}) to ({:.1f}, {:.1f}), {:.1f} cm deep)".format(
            self.ids, *self.a, *self.b, 2 * self.r)


def obstacles_from_markers(poses, ids, length_cm=16.5, depth_cm=6.0, across=False):
    """Obstacles from the markers on top of them: markers within one obstacle length of
    each other belong to one obstacle. With 2+ markers it lies along the line through
    them; with one, along that marker's x axis (its y axis if across). length: its long
    side; depth: its short side (at least the marker on top)."""
    ids = [i for i in ids if i in poses]
    groups = []
    for i in ids:
        for g in groups:
            if any(np.hypot(*(poses[i][:2] - poses[j][:2])) < length_cm for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    out = []
    for g in groups:
        pts = np.array([poses[i][:2] for i in g], float)
        c = pts.mean(0)
        if len(g) >= 2:
            _, _, vt = np.linalg.svd(pts - c)
            u = vt[0]
            span = np.ptp((pts - c) @ u)
            half = max(length_cm, span + depth_cm) / 2
        else:
            h = poses[g[0]][2] + (math.pi / 2 if across else 0.0)
            u = np.array([math.cos(h), math.sin(h)])
            half = length_cm / 2
        # the capsule's rounded ends reach depth/2 past its axis: keep the box's length
        half_axis = max(half - depth_cm / 2, 0.0)
        out.append(Obstacle(c - half_axis * u, c + half_axis * u, depth_cm / 2, g))
    return out


# ----------------------------------------------------------------------------
# The arm's body
# ----------------------------------------------------------------------------
class Body:
    """The arm as capsules round its learned skeleton.
    link_r: half the width of a link (with its motor) in cm. jaw_cm: how far the jaw tips
    reach past the grab point. object_r: the carried object's radius."""

    def __init__(self, chain, link_r=3.5, jaw_cm=3.0, object_r=3.5):
        self.chain = chain
        self.link_r, self.jaw_cm, self.object_r = float(link_r), float(jaw_cm), float(object_r)

    def points(self, Q):
        """Q (N, n) joint angles -> (N, n + 2, 2): each joint's pivot, the grab point, the
        jaw tips. The chain's forward kinematics, for many poses at once."""
        ch = self.chain
        Q = np.atleast_2d(np.asarray(Q, float))
        N, n = Q.shape
        th = np.cumsum(Q, axis=1)
        c, s = np.cos(th), np.sin(th)

        def R(k, v):         # rotate the fixed vector v by link k's heading, for every pose
            v = np.asarray(v, float)
            return np.stack([c[:, k] * v[0] - s[:, k] * v[1], s[:, k] * v[0] + c[:, k] * v[1]], -1)

        out = np.zeros((N, n + 2, 2))
        origin = None
        for k in range(n):
            pivot = np.broadcast_to(ch.base, (N, 2)) if k == 0 else origin + R(k - 1, ch.pivots[k])
            out[:, k] = pivot
            origin = pivot - R(k, ch.centres[k])
        tool = ch.tool if ch.tool is not None else np.zeros(2)
        grab = origin + R(n - 1, tool)
        out[:, n] = grab
        d = grab - out[:, n - 1]
        out[:, n + 1] = grab + self.jaw_cm * d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        return out

    def clearance(self, Q, obstacles, carrying=False):
        """(N,) cm between the body and the nearest obstacle (negative = overlapping)."""
        P = self.points(Q)
        n = self.chain.n
        best = np.full(P.shape[0], np.inf)
        for ob in obstacles:
            for k in range(n):          # links: joint k -> joint k+1 (the last: -> jaw tips)
                a = P[:, k]
                b = P[:, k + 1] if k + 1 < n else P[:, n + 1]
                best = np.minimum(best, seg_seg(a, b, ob.a, ob.b) - self.link_r - ob.r)
            if carrying:
                g = P[:, n]
                best = np.minimum(best, _point_seg(g, ob.a, ob.b) - self.object_r - ob.r)
        return best

    def segment_clear(self, q0, q1, obstacles, margin, carrying=False, step_deg=1.0):
        """Does the straight joint move q0 -> q1 keep `margin` from every obstacle?"""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(2, int(np.ceil(np.abs(q1 - q0).max() / (step_deg * DEG))) + 1)
        Q = q0 + np.linspace(0, 1, n)[:, None] * (q1 - q0)
        return bool((self.clearance(Q, obstacles, carrying) >= margin).all())


# ----------------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------------
class Grid:
    """The joint ranges cut into cells, and which are free."""

    def __init__(self, body, obstacles, lo, hi, margin, carrying=False, res_deg=4.0, max_cells=150000):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        n = len(self.lo)
        res = res_deg * DEG
        while True:
            self.shape = tuple(max(2, int(np.ceil((h - l) / res)) + 1) for l, h in zip(self.lo, self.hi))
            if np.prod(self.shape) <= max_cells:
                break
            res *= 1.25
        self.axes = [np.linspace(l, h, m) for l, h, m in zip(self.lo, self.hi, self.shape)]
        Q = np.stack(np.meshgrid(*self.axes, indexing="ij"), -1).reshape(-1, n)
        self.Q = Q
        self.clear = body.clearance(Q, obstacles, carrying).reshape(self.shape)
        self.free = self.clear >= margin
        self.step = np.array([(h - l) / max(m - 1, 1) for l, h, m in zip(self.lo, self.hi, self.shape)])

    def cell(self, q):
        i = np.round((np.asarray(q, float) - self.lo) / self.step).astype(int)
        return tuple(np.clip(i, 0, np.array(self.shape) - 1))

    def q(self, cell):
        return np.array([ax[i] for ax, i in zip(self.axes, cell)])

    def reachable_from(self, start_cell):
        """Every free cell the arm can get to from start_cell without leaving free cells."""
        seen = np.zeros(self.shape, bool)
        if not self.free[start_cell]:
            return seen
        seen[start_cell] = True
        stack = [start_cell]
        nb = [d for d in itertools.product((-1, 0, 1), repeat=len(self.shape)) if any(d)]
        while stack:
            c = stack.pop()
            for d in nb:
                m = tuple(a + b for a, b in zip(c, d))
                if all(0 <= v < s for v, s in zip(m, self.shape)) and self.free[m] and not seen[m]:
                    seen[m] = True
                    stack.append(m)
        return seen

    def astar(self, start, goals, blocked=()):
        """Shortest free cell path (joint-space length) from start to any goal cell, not
        using the cell-to-cell steps in blocked."""
        goals = [g for g in goals if self.free[g]]
        if not goals or not self.free[start]:
            return None
        G = np.array([self.q(g) for g in goals])
        h = lambda c: float(np.min(np.linalg.norm(G - self.q(c), axis=1)))  # noqa: E731
        goal_set = set(goals)
        nb = [d for d in itertools.product((-1, 0, 1), repeat=len(self.shape)) if any(d)]
        step = [float(np.linalg.norm(np.array(d) * self.step)) for d in nb]
        best = {start: 0.0}
        came = {}
        todo = [(h(start), 0.0, start)]
        while todo:
            _, g, c = heapq.heappop(todo)
            if c in goal_set:
                path = [c]
                while c in came:
                    c = came[c]
                    path.append(c)
                return path[::-1]
            if g > best.get(c, np.inf):
                continue
            for d, w in zip(nb, step):
                m = tuple(a + b for a, b in zip(c, d))
                if not all(0 <= v < s for v, s in zip(m, self.shape)) or not self.free[m]:
                    continue
                if (c, m) in blocked:
                    continue
                g2 = g + w
                if g2 < best.get(m, np.inf):
                    best[m] = g2
                    came[m] = c
                    heapq.heappush(todo, (g2 + h(m), g2, m))
        return None


def bounds(chain):
    """The angles (rad) each link can really be put at: the encoder range less the slop at
    each end. Driven down to the bottom of its range, a link sits |h| above the motor's
    angle there (pushed down, it trails); only coming up does it get below that, and it
    cannot come up from below the bottom. Where it sits in its slop just now does not
    matter: the plan may turn it either way. (Shifting the range by where it sat let plans
    go past the end on a turn-round -- sim: "a joint would run out of range", 4 times over.)"""
    lo, hi = chain.q_bounds()
    h = np.abs(np.asarray(chain.info.get("half_slop_rad") or [0.0] * chain.n, float))
    lo2, hi2 = lo + h, hi - h
    mid = (lo + hi) / 2
    return np.where(lo2 < hi2, lo2, mid), np.where(lo2 < hi2, hi2, mid)


def goal_poses(chain, target, q_near, n_seeds=40, rng=0):
    """Distinct joint poses that put the grab point on target (a 2-joint arm has up to two,
    elbow left and right; more joints, a whole family: a spread of them)."""
    lo, hi = bounds(chain)
    g = np.random.default_rng(rng)
    seeds = [q_near] + [g.uniform(lo, hi) for _ in range(n_seeds)]
    out = []
    for s in seeds:
        q, why = chain.solve(target, s, n_starts=0)
        if q is None:
            continue
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            continue
        if all(np.abs(q - o).max() > 5 * DEG for o in out):
            out.append(q)
    return out


def plan(body, obstacles, q_start, target, margin=1.5, carrying=False, res_deg=2.0):
    """Joint-space waypoints from q_start to a pose with the grab point on target, the body
    `margin` cm clear of every obstacle all the way, inside the joint ranges. Returns
    (waypoints, "") or (None, why). q_start: where the camera sees the links. res_deg: the finest grid tried;
    Grid makes it coarser to keep the cell count down (2 joints stay at 2 deg -- at 4 the
    sim's 2-joint arm missed 2 of 3 ways round; 3 joints end up near 4)."""
    lo, hi = bounds(body.chain)
    q_start = np.clip(np.asarray(q_start, float), lo, hi)
    goals = goal_poses(body.chain, target, q_start)
    if not goals:
        return None, "out of reach inside the joint ranges"
    clear = body.clearance(np.array(goals), obstacles, carrying)
    goals = [q for q, c in zip(goals, clear) if c >= margin]
    if not goals:
        return None, "every way of reaching it hits the obstacle (closest {:.1f} cm clear, want {:.1f})".format(
            float(clear.max()), margin)
    # the easy case: a straight joint move
    goals.sort(key=lambda q: np.abs(q - q_start).sum())
    for q in goals:
        if body.segment_clear(q_start, q, obstacles, margin, carrying):
            return [q_start, q], ""
    grid = Grid(body, obstacles, lo, hi, margin, carrying, res_deg)
    start = grid.cell(q_start)
    if not grid.free[start]:
        # starting too close (the camera's view of where it is, or a nudge): let it leave
        grid.free[start] = True
    goal_cells = {}
    for q in goals:
        c = grid.cell(q)
        if grid.free[c] and body.segment_clear(grid.q(c), q, obstacles, margin, carrying):
            goal_cells.setdefault(c, q)
    if not goal_cells:
        return None, "the clear ways of reaching it are too tight for the planning grid"
    # Two neighbouring free cells can still clip the obstacle in between: check every step
    # of the path found, forbid the ones that fail, search again (lazy checking).
    start_clear = float(body.clearance(q_start[None], obstacles, carrying)[0])
    blocked = set()
    for _ in range(60):
        cells = grid.astar(start, list(goal_cells), blocked)
        if cells is None:
            return None, "no way round the obstacle inside the joint ranges"
        # leaving the start may not get closer than the start already is: go from the
        # start pose to its own cell's centre, or straight on to the next cell
        first = min(margin, start_clear) - 1e-6
        mids = [grid.q(c) for c in cells]
        if not body.segment_clear(q_start, mids[0], obstacles, first, carrying):
            if len(cells) < 2 or not body.segment_clear(q_start, mids[1], obstacles, first, carrying):
                if len(cells) < 2:
                    return None, "cannot leave the start pose without getting closer to the obstacle"
                blocked.add((cells[0], cells[1]))
                continue
            mids = mids[1:]
        path = [q_start] + mids + [goal_cells[cells[-1]]]
        bad = [(a, b) for a, b in zip(cells[:-1], cells[1:])
               if not body.segment_clear(grid.q(a), grid.q(b), obstacles, margin, carrying)]
        if not bad:
            return shortcut(body, obstacles, path, margin, carrying, first_margin=first), ""
        for a, b in bad:
            blocked.add((a, b))
            blocked.add((b, a))
    return None, "no clear way round the obstacle found"


def reach_per_joint(body, q):
    """For each joint: how far (cm) the body reaches beyond it at pose q, i.e. how many cm
    a point of the arm can move per radian that joint turns."""
    P = body.points(q)[0]
    n = body.chain.n
    out = []
    for k in range(n):
        beyond = np.r_[P[k + 1:n], P[n + 1:n + 2]] if k + 1 < n else P[n + 1:n + 2]
        out.append(float(np.linalg.norm(beyond - P[k], axis=1).max()) + body.link_r)
    return np.array(out)


def steps(body, obstacles, q0, q1, carrying=False, keep_cm=0.5):
    """The straight joint move q0 -> q1 cut into steps small enough that the arm cannot
    touch an obstacle even if its joints do NOT move together (one finishing early, a stall
    and a retry: then the arm cuts the corner of the box between two steps). Far from the
    obstacle, few big steps; close to it, many small ones."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(2, int(np.ceil(np.abs(q1 - q0).max() / DEG)) + 1)
    Q = q0 + np.linspace(0, 1, n)[:, None] * (q1 - q0)
    room = float(body.clearance(Q, obstacles, carrying).min()) - keep_cm
    worst = float((np.abs(q1 - q0) * np.maximum(reach_per_joint(body, q0), reach_per_joint(body, q1))).sum())
    m = max(1, int(np.ceil(worst / max(room, 0.25))))
    return [q0 + (j / m) * (q1 - q0) for j in range(1, m + 1)]


def shortcut(body, obstacles, path, margin, carrying=False, first_margin=None):
    """Fewer waypoints: from each one, jump to the furthest later one a straight move reaches."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        m = margin if i or first_margin is None else first_margin
        while j > i + 1 and not body.segment_clear(path[i], path[j], obstacles, m, carrying):
            j -= 1
        out.append(path[j])
        i = j
    return out
