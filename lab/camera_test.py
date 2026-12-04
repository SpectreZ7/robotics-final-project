"""Day-1 test: open the webcam, detect ArUco markers, show their IDs.

    python lab/camera_test.py                 # camera 0, dictionary from config/workspace.json
    python lab/camera_test.py --dict auto     # guess the dictionary (can see fake ids, e.g. 998)
    python lab/camera_test.py --camera 1      # try another camera
    python lab/camera_test.py --dict 4X4_50   # skip auto-detect

Keys: q quit, s save a snapshot to captures/.
Auto mode tries common dictionaries until one finds markers, then prints which one
you printed -- write that down, the rest of the code will need it.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself import vision  # noqa: E402  (before cv2: sets a camera option)

import cv2  # noqa: E402


# Smaller dictionaries (e.g. 4X4_50) are prefixes of the _1000 ones, so these cover them.
CANDIDATES = ["4X4_1000", "5X5_1000", "6X6_1000", "7X7_1000",
              "ARUCO_ORIGINAL", "APRILTAG_36h11"]


def make_detector(name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + name))
    return cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--dict", default=vision.load_workspace()["aruco_dict"],
                    help="marker dictionary (default: config/workspace.json); auto = guess")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    cap = vision.open_camera(args.camera, args.width, args.height)

    names = CANDIDATES if args.dict == "auto" else [args.dict]
    detectors = {n: make_detector(n) for n in names}
    chosen = None if args.dict == "auto" else args.dict

    Path("captures").mkdir(exist_ok=True)
    t_prev, fps = time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if chosen is None:
            for n, det in detectors.items():
                corners, ids, _ = det.detectMarkers(gray)
                if ids is not None and len(ids) > 0:  # OpenCV 5 returns [] instead of None
                    chosen = n
                    print("Markers are DICT_{} (found ids {})".format(n, sorted(ids.flatten().tolist())))
                    break
            else:
                corners, ids = [], None
        else:
            corners, ids, _ = detectors[chosen].detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        n = 0 if ids is None else len(ids)
        if n and chosen is not None:
            seen = sorted(ids.flatten().tolist())
            if seen != getattr(main, "_last_seen", None):
                print("ids in view:", seen)
                main._last_seen = seen
        label = "dict: {}  markers: {}  fps: {:.0f}".format(chosen or "searching...", n, fps)
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("ArUco test (q quit, s snapshot)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            path = "captures/snap_{}.png".format(time.strftime("%H%M%S"))
            cv2.imwrite(path, frame)
            print("saved", path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
