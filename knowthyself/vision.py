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
    """Open a webcam, trying this OS's backends in turn until one delivers frames.
    Raises SystemExit if none does.

    Windows: Media Foundation first. With OpenCV 5.1, DirectShow opened camera 1 (a
    Logitech C920) only every other try ("can't be used to capture by index"), and
    the laptop's own camera opened under MSMF but gave no frames -- so a camera only
    counts once a frame actually arrives."""
    import sys
    # (MSMF hardware transforms are switched off in knowthyself/__init__.py: slow opens)
    backends = {"win32": [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY],
                "darwin": [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]}.get(sys.platform, [cv2.CAP_ANY])
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Some cameras (macOS especially) return empty frames for a moment after opening.
        t_end = time.time() + 3.0
        while time.time() < t_end:
            if cap.read()[0]:
                return cap
            time.sleep(0.05)
        cap.release()
    raise SystemExit("Could not get pictures from camera {}. Try --camera 0, 1, 2; close other apps "
                     "using the camera (Teams, Zoom, Camera app); on macOS allow camera access for "
                     "your terminal in System Settings > Privacy.".format(index))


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


# ----------------------------------------------------------------------------
# The arm-plane calibration from the table one, without raising the corners
# ----------------------------------------------------------------------------
def camera_from_homography(H, width=1280, height=720):
    """Where the camera is, from the table homography (px -> cm) alone: pinhole camera,
    square pixels, principal point at the image centre; the focal length is the one that
    makes the table's x and y axes perpendicular and equally scaled.
    Returns (focal px, camera position (x, y, height) in table cm)."""
    G = np.linalg.inv(np.asarray(H, float))          # table cm -> px
    cx, cy = width / 2, height / 2

    def pose(f):
        M = np.linalg.inv(np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])) @ G
        lam = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
        return (-r1, -r2, -t) if t[2] < 0 else (r1, r2, t)

    def cost(f):
        r1, r2, _ = pose(f)
        return (r1 @ r2) ** 2 + (r1 @ r1 - r2 @ r2) ** 2
    fs = np.linspace(300, 4000, 3701)
    f = float(fs[np.argmin([cost(x) for x in fs])])
    r1, r2, t = pose(f)
    R = np.c_[r1, r2, np.cross(r1, r2)]
    C = -R.T @ t
    return f, np.array([C[0], C[1], abs(C[2])])


def raised_homography(H_table, camera_cm, height_cm, ref_cm):
    """Homography (px -> cm) for points height_cm above the table, given the camera's
    position (x, y, height above the table): a point P at that height is seen where the
    ray from the camera through it meets the table, g + (P - g) * Hc / (Hc - h)."""
    g, Hc = np.asarray(camera_cm[:2], float), float(camera_cm[2])
    Ginv = np.linalg.inv(np.asarray(H_table, float))
    px = {k: to_cm(Ginv, g + (np.asarray(P, float) - g) * Hc / (Hc - height_cm))[0] for k, P in ref_cm.items()}
    return fit_homography(px, ref_cm)[0], px
