"""Find an arm marker that the ArUco detector misses because something covers part of it.

Dec 11: in some poses the motor cables lie over a link's marker. ArUco then finds nothing:
it needs the marker's whole black outline before it reads a single bit, and a dark cable
touching that outline (even just running along the white margin next to it) breaks it.
Tuning the detector does not help (tests/sim_covered.py: 0 of 15 either way).

But the arm knows its own markers: the 4x4 pattern of each id, its size, its height. So
this looks for the pose (x, y, heading on the table) at which that pattern matches the
image, scoring the uncovered part and ignoring the rest:
  1. candidates: the pattern at 36 turns, matched over the whole (half-size) image
  2. each one: the best of 36 headings, then refined (x, y, heading) on the full image,
     with a cost that stops counting a pixel once it is clearly wrong (the cable)
  3. accepted only if the bits it can read say THIS id, at THIS turn, and no other
     marker on the table nearly as well. A dark cable can make white cells look black but
     never black ones white, so a cell seen white must be white in the code, while a
     white one seen black counts as covered, if the cable shows crossing the margin.
"""
import math

import cv2
import numpy as np

CELLS = 6            # a 4x4 marker is 6 x 6 cells: the bits and a black border
MARGIN = 0.5         # white margin around the printed marker, in cells, used for matching
PX_PER_CELL = 12     # template resolution
TRUNC = 0.4          # a pixel off by more than this (0 = black, 1 = white) counts as covered
MIN_INLIERS = 0.70   # share of the template that must match
MIN_CONTRAST = 25    # grey levels between the marker's black and white
MAX_HARD_BITS = 1    # cells seen white where the id is black (a cable cannot do that)
MAX_COVERED_BITS = 5 # white cells of the id seen black (under a cable)
HARD_WEIGHT = 3      # a hard miss counts as this many covered cells
MIN_READ_BITS = 8    # of 16
MIN_MARGIN_BITS = 2  # the next best id / turn must explain the picture this much worse


class CoveredFinder:
    def __init__(self, dictionary, planes, size_cm=6.0, table_cm=((0, 0), (75, 58.5))):
        self.D = dictionary
        self.planes = planes
        self.size = float(size_cm)
        self.table = np.asarray(table_cm, float)
        self._H = {}
        self._tpl = {}
        # every id's 4x4 bits at the 4 turns, to check a match is this id and no other
        n = len(dictionary.bytesList)
        self.codes = {}
        for i in range(n):
            b = cv2.aruco.generateImageMarker(dictionary, i, CELLS)[1:-1, 1:-1] > 127
            self.codes[i] = [np.rot90(b, -r) for r in range(4)]

    # geometry ---------------------------------------------------------------------
    def H(self, h):
        """Table cm -> image px for points at height h (a homography fitted over the table)."""
        key = round(float(h), 2)
        if key not in self._H:
            (x0, y0), (x1, y1) = self.table
            cm = np.array([(x, y) for x in np.linspace(x0 - 15, x1 + 15, 7)
                           for y in np.linspace(y0 - 15, y1 + 15, 6)], float)
            px = np.array([self.planes.to_px(c, h) for c in cm], float)
            self._H[key], _ = cv2.findHomography(cm, px)
        return self._H[key]

    def template(self, mid):
        """0/1 image of the marker with its white margin, and its size in px."""
        if mid not in self._tpl:
            m = cv2.aruco.generateImageMarker(self.D, mid, CELLS * PX_PER_CELL)
            pad = int(round(MARGIN * PX_PER_CELL))
            t = np.full((m.shape[0] + 2 * pad,) * 2, 255, np.uint8)
            t[pad:pad + m.shape[0], pad:pad + m.shape[1]] = m
            self._tpl[mid] = (t.astype(np.float32) / 255.0, pad)
        return self._tpl[mid]

    def warp(self, mid, pose, h):
        """Matrix: template px -> image px for the marker lying at pose (x, y, heading)."""
        t, pad = self.template(mid)
        W = t.shape[0]
        k = self.size / (CELLS * PX_PER_CELL)                       # cm per template px
        Hc = self.H(h)
        J = Hc[:2, :2] - np.outer(Hc[:2, 2], Hc[2, :2])            # orientation of cm -> px
        flip = 1.0 if np.linalg.det(J) > 0 else -1.0                 # image v runs down
        B = np.array([[k, 0, -k * W / 2], [0, flip * k, -flip * k * W / 2], [0, 0, 1]])
        c, s = math.cos(pose[2]), math.sin(pose[2])
        A = np.array([[c, -s, pose[0]], [s, c, pose[1]], [0, 0, 1]])
        return Hc @ A @ B

    def patch(self, gray, mid, pose, h):
        t, _ = self.template(mid)
        M = self.warp(mid, pose, h)
        return cv2.warpPerspective(gray, M, t.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    # scoring -----------------------------------------------------------------------
    def residual(self, gray, mid, pose, h):
        t, _ = self.template(mid)
        p = self.patch(gray, mid, pose, h)
        black = float(np.median(p[t < 0.5]))
        white = float(np.percentile(p[t > 0.5], 75))
        if white - black < MIN_CONTRAST:
            return None
        return (p - black) / (white - black) - t

    def cost(self, gray, mid, pose, h):
        r = self.residual(gray, mid, pose, h)
        return 1.0 if r is None else float(np.minimum(r ** 2, TRUNC ** 2).mean() / TRUNC ** 2)

    def read_bits(self, gray, mid, pose, h):
        """The 16 bits as seen: True / False, or None where covered (a cell not clearly
        one or the other, or not even)."""
        t, pad = self.template(mid)
        r = self.residual(gray, mid, pose, h)
        if r is None:
            return None
        n = r + t                                       # normalised: 0 black, 1 white
        bits = np.full((4, 4), None, object)
        q = PX_PER_CELL // 4
        for i in range(4):
            for j in range(4):
                y0, x0 = pad + (i + 1) * PX_PER_CELL + q, pad + (j + 1) * PX_PER_CELL + q
                cell = n[y0:y0 + 2 * q, x0:x0 + 2 * q]
                v, sd = float(cell.mean()), float(cell.std())
                if sd < 0.25 and (v < 0.3 or v > 0.7):
                    bits[i, j] = v > 0.5
        return bits

    def verdict(self, gray, mid, pose, h, rivals=None):
        """(accepted, why) for a candidate pose. rivals: the ids it could be confused with
        (the markers on this table); default every id of the dictionary."""
        r = self.residual(gray, mid, pose, h)
        if r is None:
            return False, "no contrast"
        inl = float((np.abs(r) < TRUNC).mean())
        if inl < MIN_INLIERS:
            return False, "only {:.0%} of the pattern matches".format(inl)
        bits = self.read_bits(gray, mid, pose, h)
        known = bits != None  # noqa: E711  (object array)
        if known.sum() < MIN_READ_BITS:
            return False, "only {} of 16 bits readable".format(int(known.sum()))
        seen = bits[known].astype(bool)
        # A dark cable can make a white cell look black, never a black one look white. So a
        # cell seen WHITE must be white in the code (a "hard" miss otherwise), while one seen
        # black where the code says white may be under the cable (a "soft" miss) -- if the
        # cable shows: dark across the white margin round the marker, where it comes in.
        cost = {}
        for i, code in self.codes.items():
            if rivals is not None and i != mid and i not in rivals:
                continue
            for rr in range(4):
                c = code[rr][known]
                cost[i, rr] = (int((seen & ~c).sum()), int((~seen & c).sum()))
        hard, soft = cost[mid, 0]
        if hard > MAX_HARD_BITS:
            return False, "{} cells seen white where id {} is black".format(hard, mid)
        if soft > MAX_COVERED_BITS:
            return False, "{} white cells of id {} look black: too much covered".format(soft, mid)
        if soft and not self.cable_in_margin(r):
            return False, "{} white cells look black but nothing crosses the margin".format(soft)
        score = lambda hs: HARD_WEIGHT * hs[0] + hs[1]  # noqa: E731
        rival = min(score(v) for k, v in cost.items() if k != (mid, 0))
        if rival < score((hard, soft)) + MIN_MARGIN_BITS:
            return False, "could be another marker"
        return True, "{:.0%} of the pattern matches, {} of 16 bits read, {} covered".format(
            inl, int(known.sum()), soft)

    def cable_in_margin(self, r):
        """Something dark lies across the white margin round the marker (a cable coming in)."""
        pad = int(round(MARGIN * PX_PER_CELL))
        ring = np.zeros(r.shape, bool)
        ring[:pad, :] = ring[-pad:, :] = ring[:, :pad] = ring[:, -pad:] = True
        return float((r[ring] < -0.5).mean()) > 0.03

    # searching ---------------------------------------------------------------------
    def candidates(self, gray, mid, h, avoid_px=(), k=8):
        """(x, y) cm where the pattern, at any of 36 turns, best matches the half-size image."""
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        Hc = self.H(h)
        mid_cm = self.table.mean(0)
        a = cv2.perspectiveTransform(np.array([[mid_cm, mid_cm + (self.size, 0)]], np.float32), Hc)[0]
        side = float(np.hypot(*(a[1] - a[0]))) * 0.5            # marker side, half-size px
        t, pad = self.template(mid)
        S = int(round(side * t.shape[0] / (CELLS * PX_PER_CELL)))
        if S < 12:
            return []
        base = cv2.resize((t * 255).astype(np.uint8), (S, S), interpolation=cv2.INTER_AREA)
        D = int(math.ceil(S * 1.42)) | 1
        big = np.full((D, D), 255, np.uint8)
        o = (D - S) // 2
        big[o:o + S, o:o + S] = base
        mask_big = np.zeros((D, D), np.uint8)
        mask_big[o:o + S, o:o + S] = 255
        found = []
        for ang in range(0, 360, 10):
            R = cv2.getRotationMatrix2D((D / 2, D / 2), ang, 1.0)
            tr = cv2.warpAffine(big, R, (D, D), borderValue=255)
            mk = cv2.warpAffine(mask_big, R, (D, D))
            if small.shape[0] <= D or small.shape[1] <= D:
                return []
            res = cv2.matchTemplate(small, tr, cv2.TM_CCORR_NORMED, mask=mk)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            for _ in range(3):
                _, v, _, loc = cv2.minMaxLoc(res)
                found.append((v, (loc[0] + D / 2) * 2, (loc[1] + D / 2) * 2))
                x0, y0 = max(0, loc[0] - S), max(0, loc[1] - S)
                res[y0:loc[1] + S, x0:loc[0] + S] = 0
        found.sort(key=lambda f: -f[0])
        out = []
        for v, u, w in found:
            if any(np.hypot(u - a_[0], w - a_[1]) < side * 2 for a_ in avoid_px):
                continue                     # a marker ArUco already found: not this one
            if any(np.hypot(u - o_[0], w - o_[1]) < side for o_ in out):
                continue
            out.append((u, w))
            if len(out) == k:
                break
        Hi = np.linalg.inv(Hc)
        return [cv2.perspectiveTransform(np.array([[p]], np.float32), Hi)[0, 0].astype(float) for p in out]

    def refine(self, gray, mid, h, xy, heading=None):
        """Best pose near xy: every heading (or near one given), then Nelder-Mead."""
        from scipy.optimize import minimize
        heads = (np.radians(np.arange(0, 360, 10)) if heading is None
                 else heading + np.radians(np.arange(-20, 21, 5)))
        best = min(((self.cost(gray, mid, (xy[0], xy[1], a), h), a) for a in heads), key=lambda c: c[0])
        x0 = np.array([xy[0], xy[1], best[1]])
        f = lambda p: self.cost(gray, mid, p, h)  # noqa: E731
        simplex = np.array([x0, x0 + [0.5, 0, 0], x0 + [0, 0.5, 0], x0 + [0, 0, 0.08]])
        r = minimize(f, x0, method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, xatol=0.01, fatol=1e-4, maxiter=300))
        p = r.x
        p[2] = (p[2] + math.pi) % (2 * math.pi) - math.pi
        return p, float(r.fun)

    def find(self, gray, mid, h, avoid_px=(), guess=None, rivals=None):
        """Pose (x, y, heading) of marker mid at height h, or None; and a note why.
        guess: a pose (or just x, y) to start from, else the whole image is searched.
        avoid_px: image centres of markers ArUco found (not this one). rivals: ids it could
        be mistaken for (the markers seen on this table; default all of the dictionary)."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        starts = []
        if guess is not None:
            starts.append((np.asarray(guess[:2], float), None if len(guess) < 3 else float(guess[2])))
        starts += [(c, None) for c in self.candidates(gray, mid, h, avoid_px)]
        tried = []
        for xy, heading in starts:
            p, c = self.refine(gray, mid, h, xy, heading)
            tried.append((c, p))
            ok, why = self.verdict(gray, mid, p, h, rivals)
            if ok:
                return p, why
        return None, ("not found" if not tried else
                      "best match rejected: " + self.verdict(gray, mid, min(tried, key=lambda t: t[0])[1], h, rivals)[1])
