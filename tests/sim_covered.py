"""Check knowthyself/covered.py: find a marker a cable lies across, where ArUco cannot.

Renders a marker on the table through a camera-like homography (y flipped, a little
perspective), takes its TRUE pose from ArUco on the clean picture (converted to table cm
the way the arm code does it), then lays dark "cables" over it and compares.

    python tests/sim_covered.py
"""
import itertools
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from knowthyself.covered import CoveredFinder  # noqa: E402
from knowthyself import vision  # noqa: E402

D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
W, Hh = 1280, 720
TABLE = {0, 1, 2, 3, 10, 11, 12, 13, 30, 31}     # the markers on the table
HC = np.array([[12.5, 0.4, 100.0], [0.3, -12.5, 760.0], [0.00015, -0.0001, 1.0]])   # cm -> px


class FakePlanes:
    def to_px(self, cm, h):
        p = HC @ [cm[0], cm[1], 1.0]
        return p[:2] / p[2]

    def to_cm(self, px, h):
        p = np.linalg.inv(HC) @ [px[0], px[1], 1.0]
        return p[:2] / p[2]


def render(markers, rng, light=True):
    """markers: [(id, x, y, angle)] -> grey image. Printed with a 0.7-cell white border."""
    img = np.full((Hh, W), 140, np.float32)
    if light:   # uneven light across the table
        yy, xx = np.mgrid[0:Hh, 0:W]
        img += 25 * (xx / W - 0.5) + 10 * (yy / Hh - 0.5)
    for mid, x, y, a in markers:
        P = 40
        m = cv2.aruco.generateImageMarker(D, mid, 6 * P)
        pad = int(0.7 * P)
        t = np.full((m.shape[0] + 2 * pad,) * 2, 240, np.uint8)
        t[pad:pad + m.shape[0], pad:pad + m.shape[1]] = np.where(m > 127, 240, 20)
        n = t.shape[0]
        k = 6.0 / (6 * P)
        B = np.array([[k, 0, -k * n / 2], [0, -k, k * n / 2], [0, 0, 1]])   # v down -> y up
        c, s = math.cos(a), math.sin(a)
        A = np.array([[c, -s, x], [s, c, y], [0, 0, 1]])
        M = HC @ A @ B
        tex = cv2.warpPerspective(t, M, (W, Hh), flags=cv2.INTER_AREA).astype(np.float32)
        msk = cv2.warpPerspective(np.full_like(t, 255), M, (W, Hh)) > 0
        img[msk] = tex[msk]
    return img


def finish(img, rng):
    img = cv2.GaussianBlur(img, (0, 0), 0.9)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def truth(gray, planes, mid):
    det = cv2.aruco.ArucoDetector(D, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or mid not in ids.flatten():
        return None, None
    c = corners[list(ids.flatten()).index(mid)].reshape(4, 2)
    cm = np.array([planes.to_cm(p, 0) for p in c])
    centre = planes.to_cm(vision.marker_center(c), 0)
    v = (cm[1] - cm[0]) + (cm[2] - cm[3])
    return np.array([centre[0], centre[1], math.atan2(v[1], v[0])]), c


def cables(c, kind):
    """Dark lines placed relative to the marker's image corners c (4x2)."""
    ctr = c.mean(0)
    e = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])     # along the top edge
    n = (c[3] - c[0]) / np.linalg.norm(c[3] - c[0])     # down the side
    s = np.linalg.norm(c[1] - c[0])
    L = 3 * s
    def line(p, d, w=7):
        return (tuple(int(v) for v in p - L * d), tuple(int(v) for v in p + L * d), w)
    diag = (e + n) / np.linalg.norm(e + n)
    return {
        "across the middle": [line(ctr + 0.1 * s * n, e)],
        "across one corner": [line(c[0] + 0.18 * s * diag, (e - n) / np.linalg.norm(e - n))],
        "along one edge, outside": [line(c[0] - 0.12 * s * n, e)],
        "clipping the border": [line(c[0] + 0.05 * s * n, e)],
        "two cables": [line(ctr + 0.1 * s * n, e), line(ctr - 0.15 * s * e, n)],
        "thick, across the middle": [line(ctr, e, 14)],
        "slanted through": [line(ctr + 0.2 * s * e, (e + 2 * n) / np.linalg.norm(e + 2 * n))],
    }[kind]


def main():
    planes = FakePlanes()
    finder = CoveredFinder(D, planes)
    det = cv2.aruco.ArucoDetector(D, cv2.aruco.DetectorParameters())
    kinds = ["across the middle", "across one corner", "along one edge, outside", "clipping the border",
             "two cables", "thick, across the middle", "slanted through"]
    rng = np.random.default_rng(0)
    print("{:26s} {:>6s} {:>6s} {:>10s} {:>9s}".format("cable", "ArUco", "found", "pos err", "head err"))
    total_found = total = 0
    for kind in kinds:
        n_aruco = n_found = 0
        perr, herr = [], []
        for trial in range(12):
            x, y, a = rng.uniform(12, 60), rng.uniform(10, 48), rng.uniform(-math.pi, math.pi)
            others = [(11, x + 15 * math.cos(a + 1), y + 15 * math.sin(a + 1), a + 0.7)]  # a neighbour marker
            clean = render([(10, x, y, a)] + others, rng)
            g0 = finish(clean.copy(), np.random.default_rng(trial))
            t, c = truth(g0, planes, 10)
            assert t is not None, "clean render must be detected"
            img = clean.copy()
            for p0, p1, w in cables(c, kind):
                cv2.line(img, p0, p1, 25, w, cv2.LINE_AA)
            g = finish(img, np.random.default_rng(trial))
            _, ids, _ = det.detectMarkers(g)
            if ids is not None and 10 in ids.flatten():
                n_aruco += 1
            seen_px = []
            if ids is not None:
                cs, ids2, _ = det.detectMarkers(g)
                seen_px = [cc.reshape(4, 2).mean(0) for cc, i in zip(cs, ids2.flatten()) if i != 10]
            pose, why = finder.find(g, 10, 0.0, avoid_px=seen_px, rivals=TABLE)
            total += 1
            if pose is not None:
                n_found += 1
                perr.append(float(np.hypot(*(pose[:2] - t[:2]))))
                herr.append(abs(math.degrees((pose[2] - t[2] + math.pi) % (2 * math.pi) - math.pi)))
        total_found += n_found
        print("{:26s} {:4d}/12 {:4d}/12 {:>7s} cm {:>6s} deg".format(
            kind, n_aruco, n_found,
            "{:.2f}".format(max(perr)) if perr else "-", "{:.1f}".format(max(herr)) if herr else "-"))
        assert not perr or max(perr) < 0.3, "found poses must be accurate (worst {:.2f} cm)".format(max(perr))
        assert not herr or max(herr) < 2.0, "headings must be accurate (worst {:.1f} deg)".format(max(herr))

    # no false finds: a marker that is not there, or not the one asked for
    false = 0
    for trial in range(10):
        x, y, a = rng.uniform(12, 60), rng.uniform(10, 48), rng.uniform(-math.pi, math.pi)
        g = finish(render([(11, x, y, a), (13, x + 12, y - 5, a + 1)], rng), np.random.default_rng(trial))
        pose, _ = finder.find(g, 10, 0.0, rivals=TABLE)     # 10 is not in the picture at all
        false += pose is not None
        pose, _ = finder.find(g, 12, 0.0, rivals=TABLE)     # nor 12
        false += pose is not None
    print("false finds (asked for a marker not in the picture): {}/20".format(false))
    assert false == 0
    print("found {}/{} covered markers".format(total_found, total))
    assert total_found >= 0.8 * total
    print("ok")


if __name__ == "__main__":
    main()
