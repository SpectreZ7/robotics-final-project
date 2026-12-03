"""Check the detection + homography pipeline on a synthetic camera image.

We draw a 60x60 cm table with real ArUco markers at known cm positions, view it through
a made-up perspective camera, then check that detection + homography recovers the cm
positions. Run:  python tests/test_vision.py   (or pytest)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knowthyself import vision  # noqa: E402

PX_PER_CM = 10
MARGIN_CM = 10
MARKER_CM = 5


def cm_to_canvas(p):
    return (np.asarray(p, float) + MARGIN_CM) * PX_PER_CM


def render_scene(markers_cm, dict_name="4X4_1000"):
    size = int((60 + 2 * MARGIN_CM) * PX_PER_CM)
    canvas = np.full((size, size), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + dict_name))
    side = MARKER_CM * PX_PER_CM
    for mid, pos in markers_cm.items():
        img = cv2.aruco.generateImageMarker(d, mid, side)
        cx, cy = cm_to_canvas(pos).astype(int)
        canvas[cy - side // 2: cy - side // 2 + side, cx - side // 2: cx - side // 2 + side] = img

    # A tilted camera: the table appears as a trapezoid in a 1280x720 image.
    src = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    dst = np.float32([[330, 40], [960, 70], [1010, 690], [280, 650]])
    Hc = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(canvas, Hc, (1280, 720), borderValue=255)


def test_recovers_cm_positions():
    ref = {0: (0, 0), 1: (60, 0), 2: (60, 60), 3: (0, 60)}
    probes = {10: (23.0, 37.0), 11: (45.5, 12.0), 30: (10.0, 50.0)}
    image = render_scene({**ref, **probes})

    det = vision.make_detector("4X4_1000")
    centres, _, _ = vision.detect(det, image)
    assert set(ref) | set(probes) <= set(centres), "missing markers: {}".format(sorted(centres))

    H, _ = vision.fit_homography(centres, {k: np.array(v, float) for k, v in ref.items()})
    for mid, truth in probes.items():
        got = vision.to_cm(H, [centres[mid]])[0]
        err = np.linalg.norm(got - truth)
        print("marker {}: true {} -> measured ({:.2f}, {:.2f}), error {:.2f} cm".format(
            mid, truth, *got, err))
        assert err < 0.3, "marker {} off by {:.2f} cm".format(mid, err)


def test_marker_center_is_diagonal_intersection():
    sq = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
    assert np.allclose(vision.marker_center(sq), [2, 2])


if __name__ == "__main__":
    test_marker_center_is_diagonal_intersection()
    test_recovers_cm_positions()
    print("all vision tests passed")
