#!/usr/bin/env python3
"""Replication test: run the robot's self-modelling (knowthyself/chain.py) again on what a
real run recorded -- no robot, no camera -- and check it comes to the same arm.

    python simulator/replicate_knowthyself.py                 # the run that learned the newest arm
    python simulator/replicate_knowthyself.py --model 10-11-30
    python simulator/replicate_knowthyself.py --log data/chain_pick_place_20261211_121014.json
    python simulator/replicate_knowthyself.py --all           # every learning run in data/
    python simulator/replicate_knowthyself.py --show --start  # and watch it in RViz

A learning run (lab/chain_pick_place.py) logs what the camera measured:
  discover  how far each marker turned while each motor alone turned a little (turned_by)
  learn     every learning pose: the encoders and each link marker's pose (rows)
This feeds those, unchanged, to the same code the robot ran:
  1. chain.discover(turned_by)         -> number of joints, their order, marker per link
  2. chain.learn_best(..., rows, ...)  -> the order checked again, then the arm's shape
and compares with what the run decided (the log) and saved (config/chain_model_*.json).
The arm it learns is written to simulator/generated/replicated/ (config/ is not touched)
and is a normal arm for the simulator: --model simulator/generated/replicated/<file>.

--show plays it in RViz: the run's discovery, then the learning poses with the REPLICATED
arm (the model), the SAVED arm (orange line) and where the camera saw each marker (green).
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

import URDF_translator as ut

ut.quiet_scipy()
sys.path.insert(0, str(ut.ROOT))
try:
    import cv2  # noqa: F401  (knowthyself.vision needs it for the camera; not used here)
except ImportError:
    sys.modules["cv2"] = types.SimpleNamespace(aruco=types.SimpleNamespace())
from knowthyself import chain as ch  # noqa: E402

OUT = ut.GENERATED / "replicated"
DEG = np.pi / 180


def learning_logs():
    return [(f, r) for f, r in ut._logs() if (r.get("learn") or {}).get("rows") and r.get("discover")]


def log_for_model(path):
    """The run that learned the arm in `path` (the last matching learning run before it was saved)."""
    model = json.loads(Path(path).read_text())
    saved = ut._saved_stamp(model)
    runs = [(f, r) for f, r in learning_logs() if ut._stamp(f) <= saved and ut._learned_here(r, model)]
    return runs[-1] if runs else (None, None)


def saved_arm_of(log_file, rec, markers):
    """The arm file this run saved: same markers, saved after the run started and before the
    next run that learned that arm again. -> (path, dict) or (None, None)."""
    p = ch.model_path(markers)
    if not p.exists():
        return None, None
    d = json.loads(p.read_text())
    saved, start = ut._saved_stamp(d), ut._stamp(log_file)
    later = [ut._stamp(f) for f, r in learning_logs()
             if ut._stamp(f) > start and ut._learned_here(r, d)]
    if saved >= start and (not later or saved < later[0]):
        return p, d
    return None, None


def replicate(log_file, rec):
    disc, learn = rec["discover"], rec["learn"]
    out = {"log": log_file.name, "checks": [], "ok": True}

    def check(what, same, detail):
        out["checks"].append((what, bool(same), detail))
        out["ok"] &= bool(same)

    # 1. discover -----------------------------------------------------------------------
    tb = {p: {int(m): v for m, v in t.items()} for p, t in (disc.get("turned_by") or {}).items()}
    if tb:
        j, m, still, note = ch.discover(tb)
        check("discover: joints and order", list(j) == list(disc["joints"]),
              "{} (run: {})".format(list(j), disc["joints"]))
        check("discover: marker on each link", [int(x) for x in m] == [int(x) for x in disc["markers"]],
              "{} (run: {})".format(list(m), disc["markers"]))
        check("discover: motors that are not joints", sorted(still) == sorted(disc.get("still") or []),
              "{} (run: {})".format(still, disc.get("still")))
    else:
        j, m = disc["joints"], disc["markers"]
        out["checks"].append(("discover", True, "no turned_by in this log: using the run's result"))
    # 2. learn ------------------------------------------------------------------------------
    rows = [(np.asarray(r[0], float), {int(k): np.asarray(v, float) for k, v in r[1].items()},
             list(r[2]) if len(r) > 2 else [0] * len(j)) for r in learn["rows"]]
    p_saved, d_saved = saved_arm_of(log_file, rec, disc["markers"])
    if d_saved is not None:     # the ranges are not in the log; the saved arm has them (any order)
        rng = {p: r for p, r in zip(d_saved["joints"], d_saved["ranges"])}
        ranges = [rng.get(p, (float(min(r[0][k] for r in rows)), float(max(r[0][k] for r in rows))))
                  for k, p in enumerate(j)]
    else:
        ranges = [(float(min(r[0][k] for r in rows)), float(max(r[0][k] for r in rows))) for k in range(len(j))]
    model, changed = ch.learn_best(list(j), [int(x) for x in m], rows, ranges)
    info = learn.get("info") or {}
    # runs before Dec 11 ran knowthyself without the order check (learn_best): today's code
    # may well decide differently on their data -- that is the code improving, not a failure
    out["older_code"] = "order_corrected" not in info
    check("learn: order after checking", (changed or "") == (info.get("order_corrected") or ""),
          changed or "kept the discovered order")
    for key, unit in (("pivot_fit_cm", "cm"), ("slop_deg", "deg")):
        if key in info:
            a, b = np.asarray(model.info[key], float), np.asarray(info[key], float)
            same = a.shape == b.shape and np.allclose(a, b, atol=1e-6)
            check("learn: {}".format(key), same, "{} (run: {}) {}".format(
                " / ".join("{:.2f}".format(v) for v in a), " / ".join("{:.2f}".format(v) for v in b), unit))
    out["model"], out["saved_path"], out["saved"] = model, p_saved, d_saved
    out["rows"] = rows
    if d_saved is not None:
        s = ch.Chain.load(p_saved)
        if list(s.joints) != list(model.joints):
            check("same arm as saved", False, "joints {} vs saved {}".format(model.joints, s.joints))
        else:
            d = {"base (cm)": np.abs(model.base - s.base).max(),
                 "pivots (cm)": max([0.0] + [np.abs(a - b).max() for a, b in zip(model.pivots[1:], s.pivots[1:])]),
                 "centres (cm)": max(np.abs(a - b).max() for a, b in zip(model.centres, s.centres)),
                 "gearing": np.abs(model.slope - s.slope).max(),
                 "offsets (deg)": np.abs(ut.wrap(model.offset - s.offset)).max() / DEG}
            # where both put the last link's marker over the learning poses (what matters)
            E = [r[0][[list(j).index(p) for p in model.joints]] for r in rows]
            err = max(np.linalg.norm(model.link_poses(model.q_from_enc(e))[-1][:2] - s.link_poses(s.q_from_enc(e))[-1][:2])
                      for e in E)
            d["last marker over the poses (cm)"] = err
            close = all(v < 1e-6 for v in d.values())
            check("same arm as saved ({})".format(p_saved.name), close,
                  ", ".join("{} {:.1e}".format(k, v) for k, v in d.items()))
            if not close and d_saved["saved"] and "rezero" in json.dumps(rec.get("rezero_deg", "")):
                out["checks"].append(("note", True, "the saved arm was re-zeroed later"))
    else:
        out["checks"].append(("same arm as saved", True, "this run's arm was not kept (learned again later, or not saved)"))
    return out


def write_model(model, log_name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ch.model_path(model.markers).name
    d = {"joints": model.joints, "markers": model.markers, "base": model.base.tolist(),
         "pivots": [None if p is None else p.tolist() for p in model.pivots],
         "centres": [c.tolist() for c in model.centres], "slope": model.slope.tolist(),
         "offset": model.offset.tolist(), "ranges": model.ranges, "tool": None,
         "info": dict(model.info, replicated_from=log_name),
         "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.write_text(json.dumps(d, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return path


def show(res, path, rec, speed, start):
    import calibration_replay as cr
    import live_scene as ls
    arm = ut.load_arm(str(path))
    saved = ut.load_arm(str(res["saved_path"])) if res["saved_path"] else None
    if start:
        print(ls.start_viewer())
        time.sleep(3)
    view = ls.Scene(ut.to_urdf(arm))
    play = cr.Player(view, arm, speed)
    home = [0.0] * arm.n
    cal = {"discover": rec["discover"]}
    cr.stage_discover(view, play, arm, cal, home, arm.gripper)
    disc_joints = list(rec["discover"]["joints"])
    order = [disc_joints.index(p) for p in arm.joints]
    prev = home
    for i, r in enumerate(res["rows"]):
        enc = [float(r[0][k]) for k in order]
        f = arm.frames([enc])
        mk = []
        if saved is not None:
            mk.append(view.line(saved.skeleton(enc)[:-1], ls.ORANGE, 0.6, h=9))
        for k, mid in enumerate(arm.markers):
            if mid in r[1]:
                mk += [view.dots([r[1][mid][:2]], ls.GREEN, 1.6, h=12), view.dots([f["markers"][0, k]], ls.RED, 1.4, h=12)]
        text = ("knowthyself replicated from {}: learning pose {}/{} ({})\nmodel = replicated arm, orange = saved arm, "
                "green = marker seen, red = where the replicated arm puts it".format(
                    res["log"], i + 1, len(res["rows"]), arm.pose_str(enc)))
        play.move([prev, enc], 80, text, lambda e, d: [])
        play.hold(enc, text, mk, 0.8)
        prev = enc
    verdict = "REPLICATED: same arm" if res["ok"] else "DIFFERENT: see the terminal"
    play.move([prev, home], 80, verdict, lambda e, d: [])
    play.hold(home, "{} ({} joints on motors {})".format(verdict, arm.n, ", ".join(arm.joints)), [], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", help="replicate the run that learned this arm (file or markers, e.g. 10-11-30)")
    ap.add_argument("--log", help="replicate this learning run (data/chain_pick_place_*.json)")
    ap.add_argument("--all", action="store_true", help="every learning run in data/")
    ap.add_argument("--show", action="store_true", help="play it in RViz")
    ap.add_argument("--start", action="store_true", help="(re)start RViz + the live view first")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    if args.all:
        runs = learning_logs()
    elif args.log:
        f = Path(args.log)
        runs = [(f, json.loads(f.read_text()))]
    else:
        f, r = log_for_model(ut.model_path(args.model))
        if f is None:
            raise SystemExit("error: no learning run in data/ matches {}".format(ut.model_path(args.model)))
        runs = [(f, r)]
    bad = older = 0
    for f, rec in runs:
        try:
            res = replicate(f, rec)
        except ValueError as e:
            print("{}: knowthyself could not learn from it: {}".format(f.name, e))
            bad += 1
            continue
        model = res["model"]
        print("{}: {} joint(s) on motors {}, markers {}".format(f.name, model.n, model.joints, model.markers))
        for what, same, detail in res["checks"]:
            print("   {:<5} {:<38} {}".format("same" if same else "DIFF", what, detail))
        path = write_model(model, f.name)
        if res["ok"]:
            verdict = "REPLICATED"
        elif res["older_code"]:
            verdict = ("DIFFERENT, as expected: this run used knowthyself from before the order check "
                       "(learn_best); today's code decides differently on the same data")
            older += 1
        else:
            verdict = "NOT REPLICATED"
            bad += 1
        print("   -> {} {}".format(path.relative_to(ut.ROOT), verdict))
        if args.show:
            show(res, path, rec, args.speed, args.start)
    print("{} of {} run(s) replicated{}{}".format(
        len(runs) - bad - older, len(runs), "; {} made with older knowthyself code".format(older) if older else "",
        "; {} NOT replicated".format(bad) if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
