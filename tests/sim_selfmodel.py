"""
Fake-data tests for selfmodel.py: does the fit recover known bodies,
layouts and damages? Run:  python tests/sim_selfmodel.py
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself.selfmodel import (  # noqa: E402
    Body, Layout, forward, discover_structure, find_tool_port,
    fit_body, bootstrap_bodies, summarize, ChangeDetector, choose_probe, MARKERS)

rng = np.random.default_rng(42)
DEG = np.pi / 180

CAM_NOISE = 0.2      # cm (2 mm) per marker, per axis
BACKLASH = 1.0 * DEG  # joint slack, random sign


def make_probes(n, true_layout, true_body, span=(60, 90), rng=rng, missing=0.03):
    """Random probe poses; returns encoder readings and noisy marker positions."""
    q1 = rng.uniform(-span[0], span[0], n) * DEG
    q2 = rng.uniform(-span[1], span[1], n) * DEG
    enc = np.zeros((n, 3))
    enc[:, true_layout.shoulder] = q1 / (true_layout.s1 * true_body.g1)
    enc[:, true_layout.elbow] = q2 / (true_layout.s2 * true_body.g2)
    enc[:, true_layout.tool] = rng.uniform(-0.3, 0.3, n)        # tool motor jiggles, irrelevant
    # real joint = commanded + backlash; encoder reads the motor, not the slack
    b_enc = enc.copy()
    b_enc[:, true_layout.shoulder] += rng.choice([-1, 1], n) * BACKLASH / true_body.g1 * true_layout.s1
    b_enc[:, true_layout.elbow] += rng.choice([-1, 1], n) * BACKLASH / true_body.g2 * true_layout.s2
    pos = forward(b_enc, true_layout, true_body)
    obs = np.stack([pos[m] for m in MARKERS], 1) + rng.normal(0, CAM_NOISE, (n, 3, 2))
    obs[rng.random((n, 3)) < missing] = np.nan   # ArUco dropouts
    return enc, obs


def wiggle_tip_motion(true_layout, true_body, amp=8 * DEG):
    out = []
    home = np.zeros((1, 3))
    for p in range(3):
        e = home.copy(); e[0, p] = amp
        if p == true_layout.tool:
            d = 0.05  # press motor: tip only drops vertically, ~no planar motion
        else:
            d = np.linalg.norm(forward(e, true_layout, true_body)["tip"]
                               - forward(home, true_layout, true_body)["tip"])
        out.append(d + abs(rng.normal(0, CAM_NOISE)))
    return np.array(out)


def show(name, true, fit, layout_ok=None):
    f = fit.body
    line = (f"{name:<28} L1 {f.L1:5.2f}/{true.L1:5.2f}  L2 {f.L2:5.2f}/{true.L2:5.2f}  "
            f"phi1 {f.phi1/DEG:6.1f}/{np.rad2deg((true.phi1+np.pi)%(2*np.pi)-np.pi):6.1f}  "
            f"beta {f.beta/DEG:5.1f}/{true.beta/DEG:5.1f}  rms {fit.rms*10:4.1f} mm")
    if layout_ok is not None:
        line += "  layout " + ("OK" if layout_ok else "WRONG")
    print(line)


TRUE_LAYOUT = Layout(tool=2, shoulder=0, elbow=1, s1=1, s2=-1)
INTACT = Body(x0=30, y0=5, L1=12.0, L2=12.0, phi1=20 * DEG, phi2=0.0)
N_PROBES = 20

print("=" * 100)
print("1) Cold start: structure discovery, nothing known about the wiring")
print("=" * 100)
tool = find_tool_port(wiggle_tip_motion(TRUE_LAYOUT, INTACT))
print(f"wiggle -> tool port = {'ABC'[tool]} (true {'ABC'[TRUE_LAYOUT.tool]})")
enc, obs = make_probes(N_PROBES, TRUE_LAYOUT, INTACT)
res, margin = discover_structure(enc, obs, tool=tool)
print(f"best layout: {res[0].layout}   (true: {TRUE_LAYOUT})")
print(f"top-3 rms (mm): {[round(r.rms*10, 1) for r in res[:3]]}  margin = {margin:.1f}x")
show("intact", INTACT, res[0], res[0].layout == TRUE_LAYOUT)
intact_fit = res[0]

print()
print("=" * 100)
print("2) Damages: refit with the known layout, recover the body numbers")
print("=" * 100)
damages = {
    "longer link 2 (12->15)": replace(INTACT, L2=15.0),
    "shorter link 1 (12->9)": replace(INTACT, L1=9.0),
    "bent link 2 (25 deg)": replace(INTACT, beta=25 * DEG),
    "encoder offset +15 deg": replace(INTACT, phi1=INTACT.phi1 + 15 * DEG),
    "longer + bent": replace(INTACT, L2=15.0, beta=-20 * DEG),
}
for name, body in damages.items():
    e, o = make_probes(N_PROBES, TRUE_LAYOUT, body)
    fit = fit_body(e, o, intact_fit.layout, init=intact_fit.body, n_starts=6, rng=1)
    show(name, body, fit)

print()
print("=" * 100)
print("3) Rebuild: ports swapped and a motor flipped -> rediscovered from scratch")
print("=" * 100)
REBUILT = Layout(tool=0, shoulder=2, elbow=1, s1=-1, s2=1)
tool = find_tool_port(wiggle_tip_motion(REBUILT, INTACT))
e, o = make_probes(N_PROBES, REBUILT, INTACT)
res, margin = discover_structure(e, o, tool=tool)
print(f"best layout: {res[0].layout}   (true: {REBUILT})   margin = {margin:.1f}x")
show("rebuilt", INTACT, res[0], res[0].layout == REBUILT)

print()
print("=" * 100)
print("4) Change detection: intact model, arm silently gets a longer link 2")
print("=" * 100)
det = ChangeDetector(k_sigma=4, persist=3)
e_cal, o_cal = make_probes(40, TRUE_LAYOUT, INTACT)
errs = [det.move_error({m: forward(e_cal[i:i+1], TRUE_LAYOUT, intact_fit.body)[m][0]
                        for m in MARKERS}, o_cal[i]) for i in range(40)]
print(f"intact error: median {np.median(errs)*10:.1f} mm -> threshold {det.calibrate(errs)*10:.1f} mm")
false_alarms = 0
for i in range(40):
    false_alarms += det.update(errs[i])
for name, body in [("longer link 2", damages["longer link 2 (12->15)"]),
                   ("encoder offset", damages["encoder offset +15 deg"]),
                   ("small bend 8 deg", replace(INTACT, beta=8 * DEG))]:
    det.count = 0
    e_d, o_d = make_probes(20, TRUE_LAYOUT, body)
    for i in range(20):
        p = {m: forward(e_d[i:i+1], TRUE_LAYOUT, intact_fit.body)[m][0] for m in MARKERS}
        if det.update(det.move_error(p, o_d[i])):
            print(f"  {name:<18} detected after {i+1} moves")
            break
    else:
        print(f"  {name:<18} NOT detected in 20 moves")
print(f"  false alarms on 40 intact moves: {false_alarms}")

print()
print("=" * 100)
print("5) Bootstrap uncertainty + probe selection (bent + longer link 2)")
print("=" * 100)
body = damages["longer + bent"]
for n in (8, 20):
    e, o = make_probes(n, TRUE_LAYOUT, body)
    fit = fit_body(e, o, TRUE_LAYOUT, init=intact_fit.body, n_starts=4, rng=2)
    bodies = bootstrap_bodies(e, o, TRUE_LAYOUT, fit.body, n_boot=30)
    s = summarize(bodies)
    print(f"  {n:>2} probes: L2 = {s['L2'][0]:.2f} +- {s['L2'][1]:.2f} cm (true 15.00), "
          f"beta = {s['beta'][0]/DEG:.1f} +- {s['beta'][1]/DEG:.1f} deg (true -20.0)")
cand = np.zeros((200, 3))
cand[:, 0] = rng.uniform(-60, 60, 200) * DEG
cand[:, 1] = -rng.uniform(-90, 90, 200) * DEG
k, score = choose_probe(bodies, TRUE_LAYOUT, cand)
print(f"  next probe: q1={cand[k,0]/DEG:.0f} deg, q2={-cand[k,1]/DEG:.0f} deg "
      f"(disagreement {np.sqrt(score[k])*10:.1f} mm vs median {np.sqrt(np.median(score))*10:.1f} mm)")

print()
print("=" * 100)
print("6) Bootstrap calibration: does truth fall inside mean +- 2 sigma? (40 random damages)")
print("=" * 100)
hits = {"L1": 0, "L2": 0, "beta": 0}
T = 40
r2 = np.random.default_rng(7)
for t in range(T):
    body = replace(INTACT, L1=r2.uniform(9, 15), L2=r2.uniform(9, 15), beta=r2.uniform(-25, 25) * DEG)
    e, o = make_probes(20, TRUE_LAYOUT, body, rng=r2)
    fit = fit_body(e, o, TRUE_LAYOUT, init=INTACT, n_starts=3, rng=t)
    s = summarize(bootstrap_bodies(e, o, TRUE_LAYOUT, fit.body, n_boot=20, rng=t))
    for n in hits:
        hits[n] += abs(s[n][0] - getattr(body, n)) <= 2 * s[n][1]
print("  coverage of +-2 sigma (ideal ~95%): " +
      ", ".join(f"{n} {100*h/T:.0f}%" for n, h in hits.items()))
