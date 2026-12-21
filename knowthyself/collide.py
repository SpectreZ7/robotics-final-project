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
JAW_R = 0.75   # cm, half a jaw's thickness
# cm, half a link's width. Dec 18 touch check: with 2.0, the gripper housing behind the grab
# point read +2.3 cm while touching the box (it is about as wide as the gripper, 8.3 cm);
# with 4.3 it read +0.8 and the jaws -2.5..-3.8 (safe). Until the housing is its own part.
LINK_R = 4.3


class Body:
    """The arm as capsules round its learned skeleton.
    link_r: half the width of a link (with its motor) in cm; the last link ends at the grab
    point. jaw_cm: how far the jaw tips reach past the grab point, all of it (they are thin:
    a capsule JAW_R thick, not link_r -- Dec 17: the last link drawn link_r thick out to the
    jaw tips reached 5 cm past the bottle's middle, and its round end read -0.1..-3.1 cm
    "into" the box with the bottle 2 cm clear of it). object_r: the carried object's radius, a circle at the grab
    point while carrying. grip_r: half the gripper's width across its jaws: a bar through
    the grab point, across the last link, as thick as a link (link_r either side).
    Defaults: the Dec 17 arm (widest part of a link 4 cm, bottle 5.5 cm across, gripper
    8.3 cm across holding it)."""

    def __init__(self, chain, link_r=LINK_R, jaw_cm=3.0, object_r=2.75, grip_r=4.15):
        self.chain = chain
        self.link_r, self.jaw_cm, self.object_r = float(link_r), float(jaw_cm), float(object_r)
        self.grip_r = float(grip_r)

    def hand_r(self, carrying=False):
        """How far the hand reaches from the grab point, at most (the jaws' ends, or the
        held object if it reaches further: held off-centre)."""
        return max(self.grip_r, self.object_r) if carrying else self.grip_r

    def jaw_bar(self, P):
        """The gripper's bar across the jaws, as segment ends (N, 2) each, for the poses P."""
        n = self.chain.n
        g = P[:, n]
        d = g - P[:, n - 1]
        d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        half = max(self.grip_r - self.link_r, 0.0) * np.stack([-d[:, 1], d[:, 0]], -1)
        return g - half, g + half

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

    def part_clearance(self, Q, obstacles, carrying=False):
        """{part name: (N,) cm between that part and the nearest obstacle}."""
        P = self.points(Q)
        n = self.chain.n
        out = {}
        for k in range(n):              # links: joint k -> joint k+1 (the last: -> the grab point)
            a, b = P[:, k], P[:, k + 1]
            out["link {}".format(k + 1)] = [seg_seg(a, b, ob.a, ob.b) - self.link_r - ob.r for ob in obstacles]
        if self.jaw_cm > JAW_R:         # the jaws: grab point -> just short of the tips, thin
            a, t = P[:, n], P[:, n + 1]
            d = t - a
            d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
            b = a + (self.jaw_cm - JAW_R) * d
            out["jaws"] = [seg_seg(a, b, ob.a, ob.b) - JAW_R - ob.r for ob in obstacles]
        if self.grip_r > self.link_r:
            a, b = self.jaw_bar(P)
            out["gripper"] = [seg_seg(a, b, ob.a, ob.b) - self.link_r - ob.r for ob in obstacles]
        if carrying:
            out["object"] = [_point_seg(P[:, n], ob.a, ob.b) - self.object_r - ob.r for ob in obstacles]
        return {k: (np.min(v, axis=0) if v else np.full(P.shape[0], np.inf)) for k, v in out.items()}

    def clearance(self, Q, obstacles, carrying=False):
        """(N,) cm between the body and the nearest obstacle (negative = overlapping)."""
        return np.min(list(self.part_clearance(Q, obstacles, carrying).values()), axis=0)

    def nearest(self, q, obstacles, carrying=False):
        """The part of the arm nearest an obstacle in pose q, and its clearance."""
        parts = {k: float(v[0]) for k, v in self.part_clearance(np.asarray(q, float)[None], obstacles, carrying).items()}
        k = min(parts, key=parts.get)
        return k, parts[k]

    def segment_clear(self, q0, q1, obstacles, margin, carrying=False, step_deg=1.0):
        """Does the straight joint move q0 -> q1 keep `margin` from every obstacle? (margin
        may be a function of the poses: plan()'s funnel.)"""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(2, int(np.ceil(np.abs(q1 - q0).max() / (step_deg * DEG))) + 1)
        Q = q0 + np.linspace(0, 1, n)[:, None] * (q1 - q0)
        m = margin(Q) if callable(margin) else margin
        return bool((self.clearance(Q, obstacles, carrying) >= m).all())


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
        """Every free cell the arm can get to from start_cell without leaving free cells
        (neighbours: diagonals too, as astar)."""
        return self.reachable_from_any([start_cell])

    def reachable_from_any(self, cells, within=0):
        """Every free cell connected to a free cell within `within` cells (each axis) of any
        of cells (scipy's labelling: a pure-Python flood over a 3-joint grid took seconds).
        within > 0: from a pose closer to the obstacle than the margin, the free part its
        funnel leads into."""
        from scipy import ndimage
        lab, _ = ndimage.label(self.free, structure=np.ones((3,) * len(self.shape), bool))
        ids = set()
        for c in cells:
            box = tuple(slice(max(0, i - within), i + within + 1) for i in c)
            ids |= set(np.unique(lab[box]).tolist())
        ids.discard(0)
        if not ids:
            return np.zeros(self.shape, bool)
        return np.isin(lab, list(ids))

    def funnel_layers(self):
        """Grid steps the planner's funnel spans (ESCAPE_DEG along the finest axis)."""
        return max(1, int(np.ceil(ESCAPE_DEG * DEG / float(np.min(self.step)))))

    def into(self, part, tol=0.3):
        """part (cells) and the poses closer to the obstacle than the margin that a plan
        can still get to from it, as plan()'s funnel lets it: within ESCAPE_DEG, at least
        GOAL_MIN_CM clear, by a way that only gets closer to the obstacle (to within tol cm)
        -- not over a pinch and down again."""
        from scipy import ndimage
        acc = part.copy()
        for _ in range(self.funnel_layers()):
            m = ndimage.maximum_filter(np.where(acc, self.clear, -np.inf), size=3)
            new = ~acc & (self.clear >= GOAL_MIN_CM) & (self.clear <= m + tol)
            if not new.any():
                break
            acc |= new
        return acc

    def out_of(self, cells, tol=0.3):
        """The free part a plan can get to from cells (poses maybe closer to the obstacle
        than the margin: a start or goal by the box), climbing away through its funnel."""
        from scipy import ndimage
        acc = np.zeros(self.shape, bool)
        for c in cells:
            if self.clear[c] >= GOAL_MIN_CM:
                acc[c] = True
        for _ in range(self.funnel_layers()):
            m = ndimage.minimum_filter(np.where(acc, self.clear, np.inf), size=3)
            new = ~acc & np.isfinite(m) & (self.clear >= GOAL_MIN_CM) & (self.clear >= m - tol)
            if not new.any():
                break
            acc |= new
        lab, _ = ndimage.label(self.free, structure=np.ones((3,) * len(self.shape), bool))
        ids = set(np.unique(lab[acc & self.free]).tolist()) - {0}
        return np.isin(lab, list(ids)) if ids else np.zeros(self.shape, bool)

    def astar(self, start, goals, blocked=()):
        """Shortest free cell path (joint-space length) from start to any goal cell, not
        using the cell-to-cell steps in blocked."""
        goals = [g for g in goals if self.free[g]]
        if not goals or not self.free[start]:
            return None
        G = np.array([self.q(g) for g in goals])
        # joint distance to the nearest goal, every cell at once (cell by cell: 0.9 s a plan)
        H = np.min(np.linalg.norm(self.Q[:, None, :] - G[None, :, :], axis=2), axis=1).reshape(self.shape)
        h = lambda c: float(H[c])  # noqa: E731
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
    """The angles (rad) each link can really be put at: chain.q_bounds(), the encoder range
    less the slop at each end. Driven down to the bottom of its range, a link sits |h| above
    the motor's angle there (pushed down, it trails); only coming up does it get below that,
    and it cannot come up from below the bottom. Where it sits in its slop just now does not
    matter: the plan may turn it either way. (Shifting the range by where it sat let plans
    go past the end on a turn-round -- sim: "a joint would run out of range", 4 times over.)"""
    return chain.q_bounds()


def goal_poses(chain, target, q_near, n_seeds=40, rng=0):
    """Distinct joint poses that put the grab point on target (a 2-joint arm has up to two,
    elbow left and right; more joints, a whole family: a spread of them)."""
    lo, hi = bounds(chain)
    g = np.random.default_rng(rng)
    if chain.n == 2:        # two solutions at most: 16 starts find both (40 took 1.4 s a plan)
        n_seeds = min(n_seeds, 16)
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
            if chain.n == 2 and len(out) == 2:      # elbow one side and the other: there are no more
                break
    return out


ESCAPE_DEG = 25.0   # a start or goal closer to the obstacle than the margin: within this much joint
                    # motion of it the clearance asked for ramps from its own up to the margin
GOAL_MIN_CM = 0.5   # a goal may be this close to the obstacle (in the model: its links are drawn fat)
SLACK_CM = 0.1
FLAT = 0.3          # the funnel's level part, of ESCAPE_DEG
POCKET_CM = 0.3     # a start over half the margin: this much closer is allowed round it


def funnel(margin, start, goals):
    """The clearance (cm) asked of each pose Q: the margin -- except round a start or goals
    [(q, its clearance)] nearer the obstacle than that (an object right by the box; the arm
    stopped near it).
    Round the start: still over half the margin, anywhere no closer than it is now (less
    0.3 cm), but never under half the margin; closer than that, a funnel: level for the first
    bit, then the arm has to CLIMB away -- it may not slide along the obstacle. Round a goal:
    the same funnel, coming down to it at the end.
    (Asking the whole margin, the arm by the box could not take one step -- Dec 11 16:20
    "pull: no way round" with the jaws by the box. Allowing "no closer than now" everywhere,
    each replan could start a little closer than the last -- sim: into the wall.)"""
    half = margin / 2

    def cone(Q, q, c):
        d = np.clip((np.abs(Q - q).max(axis=1) / (ESCAPE_DEG * DEG) - FLAT) / (1 - FLAT), 0, None)
        return c - SLACK_CM + (margin - c + SLACK_CM) * d

    def need(Q):
        Q = np.atleast_2d(Q)
        t = np.full(len(Q), float(margin))
        q, c = np.asarray(start[0], float), float(start[1])
        if c < margin:
            if c >= half:
                near = np.abs(Q - q).max(axis=1) <= ESCAPE_DEG * DEG
                t = np.where(near, np.minimum(t, max(c - POCKET_CM, half)), t)
            else:
                t = np.minimum(t, cone(Q, q, c))
        for q, c in goals:
            if c < margin:
                t = np.minimum(t, cone(Q, np.asarray(q, float), c))
        return t
    return need


ROOMY_CM = (4.0, 2.0)   # plan() tries the margin plus these first: the roomiest way that is not much longer
ROOMY_LONGER = 1.6      # ... no more than this many times the joint travel of the margin's own way
ROOMY_EXTRA_DEG = 40.0  # ... plus this


def path_travel(path):
    return float(np.abs(np.diff(np.asarray(path, float), axis=0)).sum()) if len(path) > 1 else 0.0


def plan(body, obstacles, q_start, target, margin=1.5, carrying=False, res_deg=2.0, goal_q=None,
         roomy=None):
    """Joint-space waypoints from q_start to a pose with the grab point on target, the body
    `margin` cm clear of every obstacle all the way, inside the joint ranges -- except
    leaving a start, or reaching a goal, that is itself closer (funnel(); a goal at least
    GOAL_MIN_CM). Returns (waypoints, "") or (None, why). q_start: where the camera sees
    the links. res_deg: the finest grid tried; Grid makes it coarser to keep the cell count
    down (2 joints stay at 2 deg -- at 4 the sim's 2-joint arm missed 2 of 3 ways round;
    3 joints end up near 4). goal_q: go to that pose, not just any with the grab point on
    target (home).
    roomy: the way that keeps margin + roomy[0] cm, else margin + roomy[1], ... is taken
    over the margin's own if it is not much longer (ROOMY_LONGER). The shortest way runs
    right along the margin, and a real arm is never exactly on its plan (Dec 17: the
    shoulder 8-14 deg off its motor, 2-4 cm at the gripper; every fetch round the box
    stopped 0-1 cm from it, backed off, planned the same tight way again and gave up --
    with a way 6 cm clear of it, 20% longer, there all along)."""
    roomy = ROOMY_CM if roomy is None else roomy
    lo, hi = bounds(body.chain)
    q_start = np.clip(np.asarray(q_start, float), lo, hi)
    start_clear = float(body.clearance(q_start[None], obstacles, carrying)[0])
    goals = (goal_poses(body.chain, target, q_start) if goal_q is None
             else [np.clip(np.asarray(goal_q, float), lo, hi)])
    if not goals:
        return None, "out of reach inside the joint ranges"
    clear = body.clearance(np.array(goals), obstacles, carrying)
    want = min(margin, GOAL_MIN_CM)
    goals = [(q, float(c)) for q, c in zip(goals, clear) if c >= want]
    if not goals:
        return None, "every way of reaching it hits the obstacle (closest {:.1f} cm clear, want {:.1f})".format(
            float(clear.max()), want)
    cache = {}
    base, why = _plan_at(body, obstacles, q_start, start_clear, goals, margin, carrying, res_deg, lo, hi, cache)
    if base is None:
        return None, why
    limit = ROOMY_LONGER * path_travel(base) + ROOMY_EXTRA_DEG * DEG
    for extra in sorted(roomy, reverse=True):
        path, _ = _plan_at(body, obstacles, q_start, start_clear, goals, margin + extra, carrying, res_deg,
                           lo, hi, cache)
        if path is not None and path_travel(path) <= limit:
            return path, ""
    return base, ""


def _plan_at(body, obstacles, q_start, start_clear, goals, margin, carrying, res_deg, lo, hi, cache):
    """plan() at one margin. cache: the planning grid, made once and kept for the next."""
    need = funnel(margin, (q_start, start_clear), goals)
    ok = lambda a, b: body.segment_clear(a, b, obstacles, need, carrying)  # noqa: E731
    # the easy case: a straight joint move (the roomiest goals first, then the nearest)
    goals = sorted(goals, key=lambda g: (g[1] < margin, np.abs(g[0] - q_start).sum()))
    for q, c in goals:
        if ok(q_start, q):
            return [q_start, q], ""
    if "grid" not in cache:
        cache["grid"] = Grid(body, obstacles, lo, hi, margin, carrying, res_deg)
    grid = cache["grid"]
    grid.free = grid.clear >= need(grid.Q).reshape(grid.shape)
    start = grid.cell(q_start)
    grid.free[start] = True
    goal_cells = {}
    for q, c in goals:
        g = grid.cell(q)
        if grid.free[g] and ok(grid.q(g), q):
            goal_cells.setdefault(g, q)
    if not goal_cells:
        return None, "the clear ways of reaching it are too tight for the planning grid"
    # Two neighbouring free cells can still clip the obstacle in between: check every step
    # of the path found, forbid the ones that fail, search again (lazy checking).
    blocked = set()
    for _ in range(60):
        cells = grid.astar(start, list(goal_cells), blocked)
        if cells is None:
            return None, "no way round the obstacle inside the joint ranges"
        # from the start pose to its own cell's centre, or straight on to the next cell
        mids = [grid.q(c) for c in cells]
        if not ok(q_start, mids[0]):
            if len(cells) < 2 or not ok(q_start, mids[1]):
                if len(cells) < 2:
                    return None, "cannot leave the start pose without getting closer to the obstacle"
                blocked.add((cells[0], cells[1]))
                continue
            mids = mids[1:]
        path = [q_start] + mids + [goal_cells[cells[-1]]]
        bad = [(a, b) for a, b in zip(cells[:-1], cells[1:]) if not ok(grid.q(a), grid.q(b))]
        if not bad:
            return shortcut(body, obstacles, path, need, carrying), ""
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
        out.append(float(np.linalg.norm(beyond - P[k], axis=1).max()) + max(body.link_r, body.grip_r))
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


def shortcut(body, obstacles, path, margin, carrying=False):
    """Fewer waypoints: from each one, jump to the furthest later one a straight move reaches
    (margin: cm, or plan()'s funnel)."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not body.segment_clear(path[i], path[j], obstacles, margin, carrying):
            j -= 1
        out.append(path[j])
        i = j
    return out
