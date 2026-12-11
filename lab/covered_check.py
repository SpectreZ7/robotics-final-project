"""Live check: does the camera still find the arm's markers with a cable across them?

Green outline = ArUco found it as usual. ORANGE = ArUco missed it and it was found as a
partly covered marker (knowthyself/covered.py). Each second it prints every arm marker's
pose and how it was found. Move the arm (by hand, motors off) into the poses where the
cables lie over the markers and watch. Ctrl-C to stop.

    python lab/covered_check.py --camera 0                 (looks for markers 10 11 30)
    python lab/covered_check.py --camera 0 --ids 10 11 30
"""
import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))
from knowthyself import vision  # noqa: E402  (before cv2: sets a camera option)
from knowthyself import arm_model as am  # noqa: E402
import numpy as np  # noqa: E402
from chain_pick_place import PoseCamera  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--ids", type=int, nargs="+", default=[10, 11, 30], help="the arm's markers")
    args = ap.parse_args()
    ws = vision.load_workspace()
    corner_ids = [int(k) for k in ws["corners_cm"]]
    table = np.array([ws["corners_cm"][k] for k in ws["corners_cm"]], float)
    cam = PoseCamera(args.camera, am.Planes(ws), corner_ids, table_cm=(table.min(0), table.max(0)))
    cam.expect = set(args.ids)
    cam.find_covered = True
    cam.ignore |= {31, 12}
    counts = {i: [0, 0, 0] for i in args.ids}       # ArUco, under a cable, not found
    try:
        while True:
            t0 = time.time()
            poses = cam.look_poses(n=3)
            line = []
            for i in args.ids:
                if i not in poses:
                    counts[i][2] += 1
                    line.append("{}: NOT FOUND".format(i))
                    continue
                how = "under a cable" if i in cam.covered else "ArUco"
                counts[i][1 if i in cam.covered else 0] += 1
                line.append("{}: ({:5.1f}, {:5.1f}) {:+6.1f} deg [{}]".format(i, poses[i][0], poses[i][1],
                                                                          math.degrees(poses[i][2]), how))
            print("   ".join(line) + "   ({:.1f} s)".format(time.time() - t0))
            cam.show(text="green: ArUco   orange: found under a cable")
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        for i, (a, c, nf) in counts.items():
            print("marker {}: ArUco {}, under a cable {}, not found {}".format(i, a, c, nf))


if __name__ == "__main__":
    main()
