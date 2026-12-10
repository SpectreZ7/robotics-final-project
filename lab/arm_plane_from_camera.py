"""Make the arm-plane calibration (homography_arm.json) from the table calibration alone,
instead of raising the four corner markers onto blocks.

    python lab/arm_plane_from_camera.py                       # camera position estimated
    python lab/arm_plane_from_camera.py --camera-cm 29 86 78  # or measured: x y height

Run lab/calibrate_table.py first. Markers on the arm sit ~5 cm up; seen from the camera
they appear pushed away from the point under the lens (up to ~7 cm at the far corner on
Dec 10). That shift follows from where the camera is, and the table calibration says where
the camera is (pinhole camera, focal length from the table's square corners).

CHECK the printed camera position with a tape measure: height of the lens above the table,
and the point on the floor/table plane under the lens, in the table's cm (x from marker 0
towards 1, y from 0 towards 2). 10% off in height costs ~0.7 cm; 10 cm off in x, y ~0.7 cm.
If it is far off, pass your measurement with --camera-cm.
(Dec 4's block-raised calibration was shifted ~2.3 cm sideways, so this is likely better.)

Dec 10: the estimate said 78 cm up over (29, 86); the tape said 71 cm over (?, 68.5). The
focal length is weakly pinned by the table alone (1080 px found; the C920 is ~900 px, and at
900 the estimate gives 70 cm over (31, 71)). So PREFER the measured position:
    python lab/arm_plane_from_camera.py --camera-cm 31 68.5 71
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself import vision  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-cm", nargs=3, type=float, metavar=("X", "Y", "HEIGHT"),
                    help="measured lens position instead of the estimate")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    ws = vision.load_workspace()
    H, _ = vision.load_homography("table")
    if H is None:
        raise SystemExit("no table calibration: run lab/calibrate_table.py first")
    f, cam = vision.camera_from_homography(H, args.width, args.height)
    print("From the table calibration: focal length {:.0f} px; camera lens {:.1f} cm above the table,\n"
          "  over the point ({:.1f}, {:.1f}) cm (x from marker 0 towards 1, y from 0 towards 2).".format(f, cam[2], *cam[:2]))
    if args.camera_cm:
        cam = np.array(args.camera_cm)
        print("Using your measurement instead: ({:.1f}, {:.1f}) cm, {:.1f} cm up.".format(*cam))
    h = float(ws.get("arm_plane_cm", 5.1))
    corners = vision.corners_cm(ws)
    Ha, px = vision.raised_homography(H, cam, h, corners)
    path = vision.save_homography("arm", Ha, px, {"from": "camera position (lab/arm_plane_from_camera.py)",
                                                 "camera_cm": cam.tolist(), "focal_px": f, "plane_cm": h})
    shift = [float(np.hypot(*(vision.to_cm(H, [px[k]])[0] - corners[k]))) for k in sorted(corners)]
    print("Arm plane ({} cm up) saved to {}. Parallax it corrects at the corners: {} cm.".format(
        h, path.name, ", ".join("{:.1f}".format(s) for s in shift)))


if __name__ == "__main__":
    main()
