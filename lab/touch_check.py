"""Is the box where the arm thinks it is? A two-minute check before fetching.

Nothing moves: with no program connected, the brick leaves the motors limp. You hold the
arm's gripper against the box's side, press t in the camera window, and it says how far
its self-model thinks the gripper is from the box. Touching, that should read about 0.
Do it at the box's end and along its side, with the bottle in the jaws (press b) if you
fetch with it. q when done: it tells you whether the model can be trusted near the box.

    python lab/touch_check.py --camera 0

It uses the arm learned last (config/chain_model_*.json, the one whose markers are all in
view) and the same body and box sizes as lab/chain_pick_place.py (give the same options
if you changed them there).
Keys in the camera window: t = touching now (remember this reading), b = bottle in the
jaws or not, q = done.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))
import chain_pick_place as cp  # noqa: E402

ch, collide, vision, am = cp.ch, cp.collide, cp.vision, cp.am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--object", type=int, default=31)
    ap.add_argument("--dest", type=int, default=12)
    ap.add_argument("--object-height", type=float, default=11.0)
    # the same sizes and defaults as lab/chain_pick_place.py
    ap.add_argument("--obstacle-height", type=float, default=12.0)
    ap.add_argument("--obstacle-length", type=float, default=16.5)
    ap.add_argument("--obstacle-depth", type=float, default=3.0)
    ap.add_argument("--obstacle-across", action="store_true")
    ap.add_argument("--link-radius", type=float, default=collide.LINK_R)
    ap.add_argument("--jaw-cm", type=float, default=3.0)
    ap.add_argument("--object-radius", type=float, default=2.75)
    ap.add_argument("--gripper-width", type=float, default=8.3)
    args = ap.parse_args()

    heights = {args.object: args.object_height, args.dest: 0.0}
    ws = vision.load_workspace()
    corner_ids = [int(k) for k in ws["corners_cm"]]
    table = np.array([ws["corners_cm"][k] for k in ws["corners_cm"]], float)
    cam = cp.PoseCamera(args.camera, am.Planes(ws), corner_ids, table_cm=(table.min(0), table.max(0)))
    skip = set(corner_ids) | {args.object, args.dest}
    cam.ignore |= skip
    try:
        here = set(cam.look_poses()) - skip
        fits = [m for m in ch.saved_arms() if set(m.markers) <= here]
        model = max(fits, key=lambda m: len(m.markers), default=None)
        if model is None:
            raise SystemExit("no learned arm whose markers are all in view (in view: {}): run "
                             "lab/chain_pick_place.py once first".format(sorted(here)))
        model.tool = model.tool if model.tool is not None else ch.saved_tool(model.markers)
        if model.tool is None:
            raise SystemExit("that arm has no grab point taught yet")
        print("Arm: markers {} (learned {}).".format(model.markers, model.info.get("saved")))
        body = collide.Body(model, args.link_radius, args.jaw_cm, args.object_radius, args.gripper_width / 2)
        not_obstacles = skip | set(model.markers)
        known = {}
        holding, touches = False, []
        print("Hold the gripper against the box and press t in the camera window; b = bottle in "
              "the jaws or not; q = done.")
        near = model.q_from_enc(np.zeros(model.n))
        while True:
            obs = cp.update_obstacles(cam, heights, not_obstacles, known, args)
            poses = cam.look_poses(n=3, heights=heights)
            q = model.q_seen(poses, near=near)
            if not obs:
                cam.show(text="no box seen (markers 20-29 on top of it)")
                line = None
            elif q is None:
                cam.show(text="an arm marker is hidden: {}".format(
                    [m for m in model.markers if m not in poses]))
                line = None
            else:
                near = q
                parts = {k: float(v[0]) for k, v in body.part_clearance(q[None], obs, holding).items()}
                part = min(parts, key=parts.get)
                P = body.points(q[None])[0]
                bar = body.jaw_bar(P[None])
                line = "{} {:+.1f} cm from the box".format(part, parts[part])
                cam.show(text="model: " + line + ("  (holding the bottle)" if holding else "") +
                         "   t = touching now, b = bottle, q = done",
                         extra=[("grab", P[model.n], cam.planes.h1, (255, 0, 255)),
                                ("", bar[0][0], cam.planes.h1, (255, 0, 255)),
                                ("", bar[1][0], cam.planes.h1, (255, 0, 255))],
                         path=[p for p in P])
            while cam.keys:
                k = cam.keys.pop(0).lower()
                if k == "q":
                    return summary(touches)
                if k == "b":
                    holding = not holding
                    print("   {} the bottle".format("holding" if holding else "not holding"))
                if k == "t":
                    if line is None:
                        print("   (cannot read it now: box or an arm marker not seen)")
                    else:
                        touches.append((part, parts[part]))
                        print("   touching: the model says {}".format(line))
            time.sleep(0.1)
    finally:
        cam.close()


def summary(touches):
    if not touches:
        print("No touches recorded.")
        return
    v = np.array([c for _, c in touches])
    print("\n{} touch(es): the model said {} cm (touching is 0).".format(
        len(v), ", ".join("{:+.1f}".format(c) for c in v)))
    worst = float(v.max())
    if worst > 1.5:
        print("It thinks there is up to {:.1f} cm left when the gripper TOUCHES the box: it could hit it.\n"
              "Run the fetch with --margin {:.0f} (2 + that), and tell Claude: the box or the arm is off "
              "in the camera's height correction.".format(worst, np.ceil(2 + worst)))
    elif v.min() < -1.5:
        print("It thinks the box is up to {:.1f} cm nearer than it is: safe (it keeps further away than it "
              "needs to), but tight ways past the box may show amber that are fine.".format(-float(v.min())))
    else:
        print("Within 1.5 cm either way: the model's box and arm match the real ones. Go ahead.")


if __name__ == "__main__":
    main()
