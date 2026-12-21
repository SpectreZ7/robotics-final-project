"""Where can the object go? From the arm's own learned body: every pose inside its joint
ranges, where its grab point lands on the table. Drawn once as an image (an overlay for
the live camera window, a top view for slides), not worked out again every frame.

With obstacles: the part the arm can also get to from where it is now, all the way clear
of them (green), and the part it could reach but not get to (amber: behind the obstacle,
or reaching it would put the arm into it).
"""
import time

import cv2
import numpy as np

from knowthyself import collide

DEG = np.pi / 180
GREEN = (60, 200, 60)        # BGR
AMBER = (0, 170, 255)
RED = (40, 40, 230)
# one colour per arm in the comparison view (BGR)
ARM_COLOURS = [(60, 200, 60), (230, 140, 30), (200, 60, 200), (30, 200, 230), (90, 90, 230)]


def tool_of(chain):
    """The grab point: the gripper's own (config/grab_point.json) when there is one -- an
    arm's saved model may hold an older copy."""
    from knowthyself import chain as ch
    t = ch.saved_tool(chain.markers)
    if t is not None:
        chain.tool = t
    return chain.tool


def link_lengths(chain):
    """cm from each joint to the next, the last to the grab point."""
    tool_of(chain)
    P = collide.Body(chain).points(np.zeros((1, chain.n)))[0]
    return [float(np.hypot(*(P[k + 1] - P[k]))) for k in range(chain.n)]


def describe(chain):
    return "{} joints, links {} cm".format(chain.n, " + ".join("{:.1f}".format(v) for v in link_lengths(chain)))


def _joint_grid(lo, hi, max_pts=250000):
    n = len(lo)
    span = np.maximum(np.asarray(hi) - np.asarray(lo), 1e-6)
    res = max(0.5 * DEG, (np.prod(span) / max_pts) ** (1.0 / n))
    axes = [np.linspace(l, h, max(2, int(np.ceil((h - l) / res)) + 1)) for l, h in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, n)


class Region:
    """Grab-point region in table cm, rasterised on a grid of cell_cm cells.
    masks: {"reach": every grab point inside the ranges, "clear": the part reachable,
    clear of the obstacles, from q_now (only with obstacles)}."""

    def __init__(self, chain, obstacles=(), q_now=None, body=None, margin=1.5, cell_cm=0.5, pad_cm=5.0, dest=None):
        t0 = time.time()
        self.chain = chain
        tool_of(chain)
        body = body or collide.Body(chain)
        self.body, self.cell = body, float(cell_cm)
        lo, hi = chain.q_bounds()
        Q = _joint_grid(lo, hi)
        G = body.points(Q)[:, chain.n]
        self.lo_cm = G.min(0) - pad_cm
        self.hi_cm = G.max(0) + pad_cm
        self.shape = tuple(int(np.ceil(v)) + 1 for v in ((self.hi_cm - self.lo_cm) / self.cell)[::-1])  # rows, cols
        self.masks = {"reach": self._raster(G, len(lo))}
        self.obstacles = list(obstacles)
        self.dest = None if dest is None else np.asarray(dest, float)
        self.dest_reachable = None
        if self.obstacles:
            free = self._clear_points(chain, body, q_now, margin, self.dest)
            clear = self._raster(free, len(lo)) & self.masks["reach"]
            # within half a cm of the clear part is the same part (the two are sampled
            # differently; else a thin "blocked" fringe runs round all of it -- a whole cm
            # promised spots by the box the planner then refused)
            k = int(round(1.0 / self.cell)) | 1
            near = cv2.dilate(clear.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            self.masks["clear"] = clear | (near & self.masks["reach"])
        self.area = {k: float(m.sum()) * self.cell ** 2 for k, m in self.masks.items()}
        self.seconds = time.time() - t0

    def _clear_points(self, chain, body, q_now, margin, dest=None):
        """Grab points of the poses clear of the obstacles that the arm can get to from
        q_now without leaving clear poses (the same grid the planner searches). With dest:
        only those from which it can also carry the object on to dest, clear all the way
        (Dec 11: the object put in the green area, and the fetch refused -- no way round
        to the destination carrying it)."""
        lo, hi = collide.bounds(chain)
        grid = collide.Grid(body, self.obstacles, lo, hi, margin, False, res_deg=2.0)
        if q_now is None:
            ok = grid.free
        else:
            # the free part it can get into from where it is (through its funnel, if it is
            # right by the box now), and the poses by the box a plan can get to from there.
            # (Dec 11: anything within 25 deg of the free part counted, over the box or not:
            # green places the planner then had "no way round" to.)
            ok = grid.into(grid.out_of([grid.cell(q_now)]))
        carry_ok = None
        if dest is not None:
            # carrying it: the same grid's poses, the object in the jaws. From the object the
            # arm must get into the same free part as some way of putting it on dest can
            cg = collide.Grid(body, self.obstacles, lo, hi, margin, True, res_deg=2.0)
            goals = collide.goal_poses(chain, dest, (lo + hi) / 2 if q_now is None else q_now)
            part = cg.out_of([cg.cell(q) for q in goals])
            self.dest_reachable = bool(part.any())
            carry_ok = cg.into(part)
            ok = ok & carry_ok
        Q = grid.Q[ok.reshape(-1)]
        # fill in between the grid's poses (it is coarse for 3 joints): a few nudged copies
        # of each, kept only if they are clear too
        g = np.random.default_rng(0)
        extra = [Q + g.uniform(-0.5, 0.5, Q.shape) * grid.step for _ in range(3)]
        Qx = np.clip(np.concatenate([Q] + extra), lo, hi)
        keep = body.clearance(Qx, self.obstacles) >= (margin if q_now is None else collide.GOAL_MIN_CM)
        if carry_ok is not None:
            keep &= body.clearance(Qx, self.obstacles, True) >= collide.GOAL_MIN_CM
        return body.points(Qx[keep])[:, chain.n]

    def _raster(self, G, n):
        m = np.zeros(self.shape, np.uint8)
        ij = np.round((np.asarray(G) - self.lo_cm) / self.cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.shape[1]) & (ij[:, 1] < self.shape[0])
        m[ij[ok, 1], ij[ok, 0]] = 255
        # the grab points are samples: close the gaps between them (wider for 2 joints,
        # whose samples are a thin web; 3 joints cover the area many times over)
        k = int(round((2.5 if n <= 2 else 1.5) / self.cell)) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return m > 0

    def cm_to_grid(self):
        """3x3 matrix: grid pixel (col, row) -> table cm."""
        return np.array([[self.cell, 0, self.lo_cm[0]], [0, self.cell, self.lo_cm[1]], [0, 0, 1]], float)


def overlay(region, planes, size=(1280, 720), height_cm=0.0):
    """The region drawn into camera pixels (on the table, height 0: where the object
    stands). Returns (overlay BGR image, mask, outlines [(contour, colour)])."""
    H = np.linalg.inv(planes.H0) if height_cm == 0 else None
    if H is None:     # another height: through 4 corners of the grid
        c = np.array([[0, 0], [region.shape[1], 0], [region.shape[1], region.shape[0]], [0, region.shape[0]]], float)
        cm = (region.cm_to_grid() @ np.c_[c, np.ones(4)].T).T[:, :2]
        px = np.array([planes.to_px(v, height_cm) for v in cm], np.float32)
        M = cv2.getPerspectiveTransform(c.astype(np.float32), px)
    else:
        M = H @ region.cm_to_grid()
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), bool)
    outlines = []
    layers = [("reach", AMBER if "clear" in region.masks else GREEN)]
    if "clear" in region.masks:
        layers.append(("clear", GREEN))
    for name, colour in layers:
        warped = cv2.warpPerspective(region.masks[name].astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_LINEAR) > 127
        img[warped] = colour
        mask |= warped
        cs, _ = cv2.findContours(warped.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outlines += [(c, colour) for c in cs if cv2.contourArea(c) > 30]
    return img, mask, outlines


def legend(region):
    to_dest = region.dest is not None and "clear" in region.masks
    lines = ["{}: the object can go anywhere green{} ({:.0f} cm2)".format(
        describe(region.chain), " (and I can carry it on to the destination from there)" if to_dest else "",
        region.area.get("clear", region.area["reach"]))]
    if to_dest and region.dest_reachable is False:
        lines.append("the DESTINATION is not clear of the obstacle (carrying the object): move one of them")
    if "clear" in region.masks:
        lines.append("amber: in reach, but not clear of the obstacle from here{} ({:.0f} cm2)".format(
            " or on to the destination" if to_dest else "", region.area["reach"] - region.area["clear"]))
    return lines


def top_view(regions, names=None, table=None, obstacles=(), px_per_cm=10, title=None):
    """Slides: the regions of several arms from above, one colour each, on the table.
    regions: [Region]; table: ((x0, y0), (x1, y1)) cm. Returns a BGR image."""
    lo = np.min([r.lo_cm for r in regions] + ([np.asarray(table[0], float)] if table else []), axis=0) - 3
    hi = np.max([r.hi_cm for r in regions] + ([np.asarray(table[1], float)] if table else []), axis=0) + 3
    W, H = (np.ceil((hi - lo) * px_per_cm)).astype(int)
    top, side = 60, 0
    rows = len(regions) + (1 if len(regions) == 1 and "clear" in regions[0].masks else 0)
    img = np.full((H + top + 30 * rows + 20, W, 3), 255, np.uint8)

    def P(cm):          # table cm -> image px (y down the page = table y up? keep camera-like: y down)
        v = (np.asarray(cm, float) - lo) * px_per_cm
        return int(round(v[0])) + side, int(round(v[1])) + top

    if table:
        cv2.rectangle(img, P(table[0]), P(table[1]), (120, 120, 120), 2)
    # 5 cm grid
    for x in np.arange(np.ceil(lo[0] / 5) * 5, hi[0], 5):
        cv2.line(img, P((x, lo[1])), P((x, hi[1])), (235, 235, 235), 1)
    for y in np.arange(np.ceil(lo[1] / 5) * 5, hi[1], 5):
        cv2.line(img, P((lo[0], y)), P((hi[0], y)), (235, 235, 235), 1)
    for k, r in enumerate(regions):
        colour = ARM_COLOURS[k % len(ARM_COLOURS)]
        if len(regions) == 1 and "clear" in r.masks:     # one arm: show what the obstacle costs
            M = np.array([[r.cell * px_per_cm, 0, (r.lo_cm[0] - lo[0]) * px_per_cm + side],
                          [0, r.cell * px_per_cm, (r.lo_cm[1] - lo[1]) * px_per_cm + top]], float)
            lost = cv2.warpAffine((r.masks["reach"] & ~r.masks["clear"]).astype(np.uint8) * 255, M,
                                  (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR) > 127
            tint = img.copy()
            tint[lost] = AMBER
            img = cv2.addWeighted(img, 0.7, tint, 0.3, 0)
            y = H + top + 22 + 30
            cv2.rectangle(img, (12, y - 14), (32, y + 4), AMBER, -1)
            cv2.putText(img, "in reach, but not clear of the obstacle from where the arm is ({:.0f} cm2)".format(
                r.area["reach"] - r.area["clear"]), (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        m = r.masks.get("clear", r.masks["reach"]).astype(np.uint8) * 255
        M = np.array([[r.cell * px_per_cm, 0, (r.lo_cm[0] - lo[0]) * px_per_cm + side],
                      [0, r.cell * px_per_cm, (r.lo_cm[1] - lo[1]) * px_per_cm + top]], float)
        warped = cv2.warpAffine(m, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR) > 127
        tint = img.copy()
        tint[warped] = colour
        img = cv2.addWeighted(img, 0.65, tint, 0.35, 0)
        cs, _ = cv2.findContours(warped.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, colour, 2)
        base = P(r.chain.base)
        cv2.circle(img, base, 6, colour, -1)
        cv2.circle(img, base, 6, (0, 0, 0), 1)
        y = H + top + 22 + 30 * k
        cv2.rectangle(img, (12, y - 14), (32, y + 4), colour, -1)
        label = (names[k] + ": " if names else "") + describe(r.chain) + ", {:.0f} cm2".format(
            r.area.get("clear", r.area["reach"]))
        cv2.putText(img, label, (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for ob in obstacles:
        poly = np.array([P(c) for c in ob.outline()], np.int32)
        cv2.fillPoly(img, [poly], (200, 200, 250))
        cv2.polylines(img, [poly], True, RED, 2)
    cv2.putText(img, title or "Where the object can go (seen from above, table cm)", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def overlay_many(regions, planes, size=(1280, 720)):
    """Several arms' regions in camera pixels, one colour each (ARM_COLOURS), outlined.
    Returns (overlay BGR image, mask, outlines [(contour, colour)]), as overlay()."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), bool)
    outlines = []
    H = np.linalg.inv(planes.H0)
    for k, r in enumerate(regions):
        colour = ARM_COLOURS[k % len(ARM_COLOURS)]
        m = r.masks.get("clear", r.masks["reach"]).astype(np.uint8) * 255
        warped = cv2.warpPerspective(m, H @ r.cm_to_grid(), (w, h), flags=cv2.INTER_LINEAR) > 127
        img[warped & ~mask] = colour          # where two overlap: the first one's colour
        mask |= warped
        cs, _ = cv2.findContours(warped.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outlines += [(c, colour) for c in cs if cv2.contourArea(c) > 30]
    return img, mask, outlines
