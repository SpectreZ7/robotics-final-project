"""
Self-model for the 2-joint planar (SCARA-like) LEGO arm.

Covers the "Self-model and damage finding" role:
  - forward model of the whole body (elbow, mid-link-2, tip markers + capsules)
  - structure discovery (which port is tool / shoulder / elbow, motor directions)
  - least-squares body fit, including a bend beta in the middle of link 2
  - bootstrap -> cloud of plausible bodies (uncertainty)
  - change detection (when to trigger a refit)
  - probe selection (estimation-exploration: probe where bodies disagree)

Units: cm and radians. Encoder readings are in radians of motor rotation.
Everything here runs on fake data (see tests/sim_selfmodel.py) and switches to real data by
feeding real encoder angles + marker positions in table cm.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares


# ----------------------------------------------------------------------------
# Body description
# ----------------------------------------------------------------------------
@dataclass
class Body:
    x0: float = 0.0      # base position on the table (cm)
    y0: float = 0.0
    L1: float = 12.0     # link lengths (cm)
    L2: float = 12.0
    phi1: float = 0.0    # joint offsets (rad); phi1 also absorbs base orientation
    phi2: float = 0.0
    beta: float = 0.0    # bend in the middle of link 2 (rad), 0 = straight
    g1: float = 1.0      # gear ratio joint/motor (1 = direct drive)
    g2: float = 1.0

    PARAMS = ("x0", "y0", "L1", "L2", "phi1", "phi2", "beta", "g1", "g2")

    def vec(self, names):
        return np.array([getattr(self, n) for n in names], float)

    def with_vec(self, names, v):
        return replace(self, **{n: float(x) for n, x in zip(names, v)})


@dataclass(frozen=True)
class Layout:
    """Which motor port is which joint, and each motor's direction."""
    tool: int           # port of the press motor
    shoulder: int       # port driving joint 1
    elbow: int          # port driving joint 2
    s1: int = 1         # +1 / -1 motor direction
    s2: int = 1

    def __str__(self):
        n = "ABC"
        return (f"tool={n[self.tool]} shoulder={n[self.shoulder]}({'+' if self.s1 > 0 else '-'}) "
                f"elbow={n[self.elbow]}({'+' if self.s2 > 0 else '-'})")


def joint_angles(enc, layout: Layout, body: Body):
    """Encoder readings (N,3) -> joint angles q1, q2 (N,)."""
    enc = np.atleast_2d(enc)
    q1 = layout.s1 * body.g1 * enc[:, layout.shoulder]
    q2 = layout.s2 * body.g2 * enc[:, layout.elbow]
    return q1, q2


def forward_q(q1, q2, b: Body):
    """Joint angles -> marker positions. Returns dict of (N,2) arrays:
    base, elbow, mid (bend point, middle of link 2), tip."""
    q1 = np.asarray(q1, float)
    q2 = np.asarray(q2, float)
    a1 = q1 + b.phi1
    a2 = a1 + q2 + b.phi2
    base = np.stack([np.full_like(a1, b.x0), np.full_like(a1, b.y0)], -1)
    elbow = base + b.L1 * np.stack([np.cos(a1), np.sin(a1)], -1)
    mid = elbow + 0.5 * b.L2 * np.stack([np.cos(a2), np.sin(a2)], -1)
    tip = mid + 0.5 * b.L2 * np.stack([np.cos(a2 + b.beta), np.sin(a2 + b.beta)], -1)
    return {"base": base, "elbow": elbow, "mid": mid, "tip": tip}


def forward(enc, layout: Layout, b: Body):
    q1, q2 = joint_angles(enc, layout, b)
    return forward_q(q1, q2, b)


MARKERS = ("elbow", "mid", "tip")
# NOTE (Dec 4, real robot -- see config/workspace.json):
#  - Marker 12 is on LINK 1, not mid-link-2 (link 2 is too short for it). Until the model
#    has a link-1 marker, pass the "mid" column as NaN (not seen) and fit with
#    fit_bend=False: with no mid-link-2 marker the bend beta cannot be observed.
#    Markers: 11 = elbow, 10 = tip, 12 = link 1. Heights 4.8 / 5.0 / 5.5 cm above the table.
#  - Real ports: shoulder = D, elbow = C, gripper (tool) = B. Layout indexes 0..2 as "ABC",
#    so map the real ports onto those columns when feeding real encoder data.


def capsules(q1, q2, b: Body):
    """Body as line segments (for the planning person's collision checker).
    Returns list of (p, q) segment endpoints, each (N,2). Radius is measured
    once from the beam/motor housing and lives in the planner."""
    m = forward_q(q1, q2, b)
    return [(m["base"], m["elbow"]), (m["elbow"], m["mid"]), (m["mid"], m["tip"])]


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------
@dataclass
class FitResult:
    body: Body
    layout: Layout
    rms: float                 # RMS marker error (cm)
    cost: float
    free: tuple = field(default=())


def _residuals(v, names, base_body, layout, enc, obs, mask):
    b = base_body.with_vec(names, v)
    pred = forward(enc, layout, b)
    r = []
    for k, m in enumerate(MARKERS):
        d = (pred[m] - obs[:, k, :])
        d[~mask[:, k]] = 0.0          # missing marker (ArUco dropout) -> no residual
        r.append(d.ravel())
    return np.concatenate(r)


def fit_body(enc, obs, layout: Layout, init: Body | None = None, fit_gear=False,
             fit_bend=True, n_starts=8, rng=None, loss="soft_l1", f_scale=0.5):
    """
    enc : (N,3) encoder readings (rad of motor rotation)
    obs : (N,3,2) observed positions of elbow, mid, tip markers (cm); NaN = not seen
    Returns the best FitResult over n_starts random initialisations.
    """
    rng = np.random.default_rng(rng)
    obs = np.asarray(obs, float)
    mask = ~np.isnan(obs).any(-1)
    obs_f = np.nan_to_num(obs)

    names = ["x0", "y0", "L1", "L2", "phi1", "phi2"]
    if fit_bend:
        names.append("beta")
    if fit_gear:
        names += ["g1", "g2"]
    base_body = init or Body()

    lo = {"x0": -200, "y0": -200, "L1": 2, "L2": 2, "phi1": -np.inf, "phi2": -np.inf,
          "beta": -np.pi / 2, "g1": 0.05, "g2": 0.05}
    hi = {"x0": 200, "y0": 200, "L1": 60, "L2": 60, "phi1": np.inf, "phi2": np.inf,
          "beta": np.pi / 2, "g1": 20, "g2": 20}
    bounds = (np.array([lo[n] for n in names]), np.array([hi[n] for n in names]))

    # Data-driven initial guess for base: centroid of elbow observations
    el = obs[:, 0][mask[:, 0]]
    base_guess = el.mean(0) if len(el) else np.zeros(2)

    best = None
    for s in range(n_starts):
        if s == 0 and init is not None:
            v0 = init.vec(names)
        else:
            g = {"x0": base_guess[0] + rng.normal(0, 3), "y0": base_guess[1] + rng.normal(0, 3),
                 "L1": rng.uniform(6, 20), "L2": rng.uniform(6, 20),
                 "phi1": rng.uniform(-np.pi, np.pi), "phi2": rng.uniform(-np.pi, np.pi),
                 "beta": 0.0, "g1": base_body.g1, "g2": base_body.g2}
            v0 = np.array([g[n] for n in names])
        v0 = np.clip(v0, bounds[0] + 1e-6, bounds[1] - 1e-6)
        res = least_squares(_residuals, v0, bounds=bounds, loss=loss, f_scale=f_scale,
                            args=(names, base_body, layout, enc, obs_f, mask))
        if best is None or res.cost < best.cost:
            best = res
    body = base_body.with_vec(names, best.x)
    # wrap angles for readability
    body = replace(body, phi1=_wrap(body.phi1), phi2=_wrap(body.phi2))
    r = _residuals(best.x, names, base_body, layout, enc, obs_f, mask).reshape(-1, 2)
    rms = float(np.sqrt((r ** 2).sum(1).sum() / max(mask.sum(), 1)))
    return FitResult(body, layout, rms, float(best.cost), tuple(names))


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


# ----------------------------------------------------------------------------
# Structure discovery
# ----------------------------------------------------------------------------
def find_tool_port(wiggle_tip_motion):
    """wiggle_tip_motion: length-3 array, tip displacement (cm) when each port
    alone is wiggled by the same small angle. The press motor barely moves
    the tip across the table."""
    return int(np.argmin(wiggle_tip_motion))


def candidate_layouts(tool: int | None = None):
    """All planar layouts. With the tool unknown: 3 x 2 x 4 = 24.
    (The plan's 48 also counts the tool motor's direction, which does not
    change the planar kinematics; it is found by pressing the touch sensor.)"""
    tools = [tool] if tool is not None else [0, 1, 2]
    out = []
    for t in tools:
        others = [p for p in range(3) if p != t]
        for sh, el in (others, others[::-1]):
            for s1, s2 in itertools.product((1, -1), repeat=2):
                out.append(Layout(t, sh, el, s1, s2))
    return out


def discover_structure(enc, obs, tool=None, fit_gear=False, n_starts=6, rng=0):
    """Fit every candidate layout; return results sorted by RMS error and the
    margin (2nd best / best). A small margin (< ~1.5) means: probe more."""
    results = [fit_body(enc, obs, L, fit_gear=fit_gear, n_starts=n_starts, rng=rng)
               for L in candidate_layouts(tool)]
    results.sort(key=lambda r: r.rms)
    margin = results[1].rms / max(results[0].rms, 1e-9)
    return results, margin


# ----------------------------------------------------------------------------
# Uncertainty: bootstrap
# ----------------------------------------------------------------------------
def bootstrap_bodies(enc, obs, layout: Layout, best: Body, n_boot=30, fit_gear=False,
                     fit_bend=True, rng=0):
    """Refit on resampled probes, starting from the best fit. Returns list of
    Body: the 'cloud of plausible bodies' the planner builds maps from."""
    rng = np.random.default_rng(rng)
    N = len(enc)
    bodies = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        r = fit_body(enc[idx], obs[idx], layout, init=best, fit_gear=fit_gear,
                     fit_bend=fit_bend, n_starts=1, rng=rng)
        bodies.append(r.body)
    return bodies


def summarize(bodies, names=("L1", "L2", "phi1", "phi2", "beta")):
    M = np.array([[getattr(b, n) for n in names] for b in bodies])
    return {n: (M[:, i].mean(), M[:, i].std()) for i, n in enumerate(names)}


# ----------------------------------------------------------------------------
# Change detection
# ----------------------------------------------------------------------------
class ChangeDetector:
    """Triggers a refit when prediction error stays above the intact arm's
    normal error. Calibrate on moves of the intact (well-modelled) arm."""

    def __init__(self, k_sigma=4.0, persist=3):
        self.k = k_sigma
        self.persist = persist
        self.count = 0
        self.thr = None

    @staticmethod
    def move_error(pred, obs_row):
        """pred: dict marker->(2,), obs_row: (3,2). Mean marker error, cm."""
        e = [np.linalg.norm(pred[m] - obs_row[k]) for k, m in enumerate(MARKERS)
             if not np.isnan(obs_row[k]).any()]
        return float(np.mean(e)) if e else np.nan

    def calibrate(self, errors):
        errors = np.asarray(errors)
        errors = errors[~np.isnan(errors)]
        self.thr = float(np.median(errors) + self.k * 1.4826 * np.median(
            np.abs(errors - np.median(errors))))   # robust mean + k*sigma
        return self.thr

    def update(self, err, stalled=False):
        """Returns True when a refit should be triggered."""
        if stalled:
            self.count = 0
            return True
        if np.isnan(err):
            return False
        self.count = self.count + 1 if err > self.thr else 0
        if self.count >= self.persist:
            self.count = 0
            return True
        return False


# ----------------------------------------------------------------------------
# Probe selection (Bongard's estimation-exploration)
# ----------------------------------------------------------------------------
def choose_probe(bodies, layout: Layout, candidates_enc, allowed=None):
    """Pick the candidate pose where plausible bodies disagree most.
    candidates_enc: (M,3) encoder poses reachable safely (free area of table).
    allowed: optional boolean mask (M,) from the planner (pose is collision-free
    for ALL bodies). Returns index of the best candidate and the scores."""
    preds = np.stack([np.concatenate([forward(candidates_enc, layout, b)[m]
                                      for m in MARKERS], -1) for b in bodies])  # (B,M,6)
    score = preds.var(0).sum(-1)   # total predicted-position variance per candidate
    if allowed is not None:
        score = np.where(allowed, score, -np.inf)
    return int(np.argmax(score)), score
