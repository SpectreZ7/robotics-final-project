"""Calibrate pixel -> cm on the table and show live marker positions in cm.

Before running:
  1. Camera fixed overhead, looking straight down.
  2. Corner markers 0-3 taped flat; their centres measured in cm and typed into
     config/workspace.json ("corners_cm").

    python lab/calibrate_table.py --camera 1              # calibrates the table plane
    python lab/calibrate_table.py --camera 1 --name arm   # corners raised to arm-marker height

Keys:
  c  capture: averages the corner markers over --frames frames, fits and saves
  q  quit

After calibrating, every other marker in view is labelled with its (x, y) in cm.
Check it: put a marker at a spot you measured with a ruler and compare.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself import vision  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--name", default="table", help="which plane: table, arm, ...")
    ap.add_argument("--frames", type=int, default=30, help="frames to average per capture")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    ws = vision.load_workspace()
    ref_cm = vision.corners_cm(ws)
    det = vision.make_detector(ws["aruco_dict"])

    H, saved_px = vision.load_homography(args.name)
    if H is not None:
        print("Loaded existing '{}' calibration. Press c to redo it.".format(args.name))

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit("Could not open camera {}".format(args.camera))

    samples = None  # list of {id: px} while capturing
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break
        centres, corners, ids = vision.detect(det, frame)
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # Capture: collect corner positions over several frames, then fit.
        if samples is not None:
            samples.append({i: centres[i] for i in ref_cm if i in centres})
            if len(samples) >= args.frames:
                avg = {}
                for i in ref_cm:
                    pts = [s[i] for s in samples if i in s]
                    if len(pts) >= args.frames // 2:
                        avg[i] = np.median(pts, axis=0)
                    else:
                        print("corner {} seen in only {}/{} frames".format(i, len(pts), args.frames))
                samples = None
                try:
                    H, resid = vision.fit_homography(avg, ref_cm)
                    saved_px = avg
                    path = vision.save_homography(args.name, H, avg)
                    print("Saved {}".format(path))
                    if len(resid) > 4:
                        print("residuals (cm):", {k: round(v, 2) for k, v in resid.items()})
                except ValueError as e:
                    print("Calibration failed:", e)

        # Status line: which corner markers are visible.
        status = " ".join("{}:{}".format(i, "ok" if i in centres else "--") for i in sorted(ref_cm))
        mode = "CAPTURING" if samples is not None else ("calibrated" if H is not None else "not calibrated")
        cv2.putText(frame, "[{}] {}  corners {}".format(args.name, mode, status), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Live cm positions of everything that is not a corner.
        if H is not None:
            others = [i for i in centres if i not in ref_cm]
            if others:
                cm = vision.to_cm(H, [centres[i] for i in others])
                for i, (x, y) in zip(others, cm):
                    u, v = centres[i].astype(int)
                    cv2.putText(frame, "{}: ({:.1f}, {:.1f}) cm".format(i, x, y), (u + 12, v - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            # Warn if the camera moved since calibration.
            moved = [np.linalg.norm(centres[i] - saved_px[i]) for i in saved_px if i in centres]
            if moved and max(moved) > 3:
                cv2.putText(frame, "CAMERA MOVED {:.0f}px - recalibrate (c)".format(max(moved)),
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("calibrate (c capture, q quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c") and samples is None:
            print("Capturing {} frames - keep everything still".format(args.frames))
            samples = []

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
