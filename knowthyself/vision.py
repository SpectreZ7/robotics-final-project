"""ArUco detection and pixel -> table-cm homographies.

A homography only maps one plane correctly. Markers at a different height (the arm
markers sit ~10 cm above the table) need their own homography, calibrated by raising
the corner markers to that height. Each one is saved under a name, e.g. "table", "arm".
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


def load_workspace(path=None):
    return json.loads(Path(path or CONFIG_DIR / "workspace.json").read_text())


def corners_cm(ws):
    return {int(k): np.asarray(v, float) for k, v in ws["corners_cm"].items()}


def open_camera(index, width=1280, height=720):
    """Open a webcam with the fastest backend for this OS (DirectShow on Windows,
    AVFoundation on macOS). Raises SystemExit if it cannot be opened."""
    import sys
    backend = {"win32": cv2.CAP_DSHOW, "darwin": cv2.CAP_AVFOUNDATION}.get(sys.platform, cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit("Could not open camera {}. Try --camera 1 (on macOS, also allow "
                         "camera access for your terminal in System Settings > Privacy).".format(index))
    # Some cameras (macOS especially) return empty frames for a moment after opening.
    t_end = time.time() + 3.0
    while time.time() < t_end:
        if cap.read()[0]:
            break
        time.sleep(0.05)
    return cap


def make_detector(dict_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + dict_name))
    return cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())


def marker_center(c):
    """Centre of a marker from its 4 image corners: where the diagonals cross.

    Under perspective this is the true projected centre; the mean of the corners is not.
    """
    p0, p1, p2, p3 = np.asarray(c, float)
    d1, d2 = p2 - p0, p3 - p1
    t = np.linalg.solve(np.column_stack([d1, -d2]), p1 - p0)[0]
    return p0 + t * d1


def detect(detector, frame):
    """Return ({id: centre_px}, raw_corners, raw_ids) for every marker in the frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners, ids, _ = detector.detectMarkers(gray)
    centres = {}
    if ids is not None and len(ids) > 0:
        for c, i in zip(corners, ids.flatten()):
            centres[int(i)] = marker_center(c.reshape(4, 2))
    return centres, corners, ids


def fit_homography(px, cm):
    """Homography from image px to table cm, using every id present in both dicts."""
    ids = sorted(set(px) & set(cm))
    if len(ids) < 4:
        raise ValueError("need 4 reference markers, have {}".format(ids))
    src = np.array([px[i] for i in ids], np.float64)
    dst = np.array([cm[i] for i in ids], np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("homography fit failed (are the markers collinear?)")
    residual = np.linalg.norm(to_cm(H, src) - dst, axis=1)  # 0 with exactly 4 points
    return H, dict(zip(ids, residual.tolist()))


def to_cm(H, pts_px):
    pts = np.asarray(pts_px, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def homography_path(name):
    return CONFIG_DIR / "homography_{}.json".format(name)


def save_homography(name, H, corners_px, extra=None):
    data = {"H": np.asarray(H).tolist(),
            "corners_px": {str(k): np.asarray(v).tolist() for k, v in corners_px.items()},
            "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    data.update(extra or {})
    homography_path(name).write_text(json.dumps(data, indent=2))
    return homography_path(name)


def load_homography(name):
    """Return (H, corners_px) or (None, None) if not calibrated yet."""
    p = homography_path(name)
    if not p.exists():
        return None, None
    d = json.loads(p.read_text())
    return np.array(d["H"]), {int(k): np.array(v) for k, v in d["corners_px"].items()}
