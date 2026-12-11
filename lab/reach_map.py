"""Where can the object go? For the presentation: the live camera with, on the table,
where each learned version of the arm can put the object.

    python lab/reach_map.py --camera 0       live window; keys IN THE WINDOW:
                                               1, 2, 3 ...  one arm (its number below)
                                               a            all of them, one colour each
                                               o            obstacles on / off (any marker that is not
                                                            a corner, an arm's, the object's or the
                                                            destination's: the part behind it goes amber)
                                               s            save the window as a picture (data/snap_*.png)
                                               q            quit
    python lab/reach_map.py --no-camera      pictures only, from above: data/reach_compare_<time>.png
                                             and one per arm

The arms are the ones lab/chain_pick_place.py learned (config/chain_model_*.json), each
where it stood on the table when it learned: run that first with each version of the arm,
and do not move the arm's base in between.

Only one program can use a camera at a time (Windows): close this one before running
chain_pick_place.py. That one shows the same map, for the arm it has just learned, in its
own window while it runs (with the obstacles it sees), and saves it in data/.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))
from knowthyself import vision  # noqa: E402  (before cv2: sets a camera option)
from knowthyself import arm_model as am  # noqa: E402
from knowthyself import chain as ch  # noqa: E402
from knowthyself import collide  # noqa: E402
from knowthyself import reachmap  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def arm_name(k, arm):
    return "{}: {} (motors {})".format(k + 1, reachmap.describe(arm), ", ".join(arm.joints))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-camera", action="store_true", help="only save pictures from above")
    ap.add_argument("--object", type=int, default=31)
    ap.add_argument("--dest", type=int, default=12)
    ap.add_argument("--obstacle-height", type=float, default=12.0)
    ap.add_argument("--obstacle-length", type=float, default=16.5)
    ap.add_argument("--obstacle-depth", type=float, default=3.0)
    ap.add_argument("--link-radius", type=float, default=3.5)
    ap.add_argument("--jaw-cm", type=float, default=3.0)
    ap.add_argument("--margin", type=float, default=1.5)
    args = ap.parse_args()

    ws = vision.load_workspace()
    corner_ids = [int(k) for k in ws["corners_cm"]]
    table = np.array([ws["corners_cm"][k] for k in ws["corners_cm"]], float)
    table_cm = (table.min(0), table.max(0))
    arms = [a for a in ch.saved_arms() if a.n >= 1]
    for a in arms:
        reachmap.tool_of(a)
    arms = [a for a in arms if a.tool is not None]
    if not arms:
        raise SystemExit("No learned arm with a taught grab point in config/: run lab/chain_pick_place.py first.")
    print("Learned arms:")
    for k, a in enumerate(arms):
        print("   " + arm_name(k, a) + ", learned " + str(a.info.get("saved", "?")))
    regions = [reachmap.Region(a) for a in arms]
    for k, r in enumerate(regions):
        print("   {}: the object can go in {:.0f} cm2".format(k + 1, r.area["reach"]))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = ROOT / "data" / "reach_compare_{}.png".format(stamp)
    cv2.imwrite(str(out), reachmap.top_view(regions, table=table_cm))
    for k, (a, r) in enumerate(zip(arms, regions)):
        cv2.imwrite(str(ROOT / "data" / "reach_{}_{}_top.png".format("-".join(map(str, a.markers)), stamp)),
                    reachmap.top_view([r], table=table_cm))
    print("Saved {} (all arms) and one per arm, from above".format(out.relative_to(ROOT)))
    if args.no_camera:
        return

    from chain_pick_place import PoseCamera   # (its window is live: a thread draws every frame)
    cam = PoseCamera(args.camera, am.Planes(ws), corner_ids, table_cm=table_cm)
    not_obstacles = set(corner_ids) | {args.object, args.dest} | {m for a in arms for m in a.markers}
    heights = {}
    state = {"show": "a", "obstacles": False, "known": {}, "key": None, "busy": False}

    def put(region_list, names, extra_legend=()):
        shape = cam._latest.shape if cam._latest is not None else (720, 1280, 3)
        if len(region_list) == 1:
            img, mask, lines = reachmap.overlay(region_list[0], cam.planes, size=(shape[1], shape[0]))
            legend = reachmap.legend(region_list[0])
        else:
            img, mask, lines = reachmap.overlay_many(region_list, cam.planes, size=(shape[1], shape[0]))
            legend = ["{} ({}): {:.0f} cm2".format(n, ["green", "blue", "purple", "yellow", "red"][k % 5],
                                                    r.area.get("clear", r.area["reach"]))
                      for k, (n, r) in enumerate(zip(names, region_list))]
        cam.overlay_mask, cam.overlay_lines = mask, lines
        cam.overlay = img
        cam.legend = legend + list(extra_legend)

    def refresh(obstacles):
        key = (state["show"], tuple((o.ids, tuple(np.round(o.a)), tuple(np.round(o.b))) for o in obstacles))
        if key == state["key"] or state["busy"]:
            return
        state["key"] = key
        if state["show"] == "a":
            put(regions, [arm_name(k, a) for k, a in enumerate(arms)],
                ["keys: 1-{} one arm, a all, o obstacles {}, s save, q quit".format(
                    len(arms), "on" if state["obstacles"] else "off")])
            cam.obstacles = obstacles
            return
        k = int(state["show"]) - 1
        if not obstacles:
            put([regions[k]], None, ["keys: 1-{} one arm, a all, o obstacles off, s save, q quit".format(len(arms))])
            cam.obstacles = []
            return

        def work():          # several seconds for 3 joints: off the window's thread
            state["busy"] = True
            try:
                a = arms[k]
                poses = cam.look_poses(n=3)
                q_now = a.q_seen(poses, near=a.offset, fill=a.offset)
                r = reachmap.Region(a, obstacles, q_now=q_now if q_now is not None else a.offset,
                                    body=collide.Body(a, args.link_radius, args.jaw_cm), margin=args.margin)
                put([r], None, ["keys: 1-{} one arm, a all, o obstacles on, s save, q quit".format(len(arms))])
                cam.obstacles = obstacles
            finally:
                state["busy"] = False
        cam.show(text="working out where the object can go round the obstacle...")
        threading.Thread(target=work, daemon=True).start()

    print("\nKeys in the camera window: 1-{} one arm, a all of them, o obstacles, s save picture, q quit".format(len(arms)))
    try:
        refresh([])
        while True:
            obstacles = []
            if state["obstacles"]:
                poses = cam.look_poses(n=3, heights=heights)
                new = sorted(set(poses) - not_obstacles)
                for i in new:
                    heights[i] = args.obstacle_height
                state["known"].update({i: poses[i] for i in new if i in poses})
                obstacles = collide.obstacles_from_markers(state["known"], sorted(state["known"]),
                                                           args.obstacle_length, args.obstacle_depth)
            else:
                cam.look_poses(n=2)          # keeps the markers drawn
            if not state["busy"] and cam._annot["text"].startswith("working"):
                cam.show(text="")
            refresh(obstacles)
            while cam.keys:
                k = cam.keys.pop(0)
                if k == "q":
                    return
                if k == "a" or (k.isdigit() and 1 <= int(k) <= len(arms)):
                    state["show"] = k
                elif k == "o":
                    state["obstacles"] = not state["obstacles"]
                    state["known"] = {}
                state["key"] = None
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


if __name__ == "__main__":
    main()
