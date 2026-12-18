"""The window for tests/rehearse_lab.py --show: the fake table from above, as the camera
would see it, with the fake arm moving.

  grey             the arm's links, as wide as the body the planner keeps clear (--link-radius)
  black line, dots the links' centre lines and joints; the red dot is the grab point
  orange circle    the object (marker 31), blue square the destination (marker 12)
  red box          the obstacle, black squares its markers (20, 23)
  green / amber    where the object can go / in reach but not clear (the same map as at the lab)
  yellow line      the path the program planned round the box; red circle where it is going

With --by-hand you put things down yourself (only at the "put the object down" prompt):
  left click   put the object there          right click  put the destination there
  b            the next left click puts the box there; r turns it 15 deg; x takes it away
  m            look again and redraw the green area (as at the lab, after moving the box)
  Enter/space  fetch                         q / Esc      quit
"""
import math
import textwrap
import time

import cv2
import numpy as np

S = 10                      # px per cm
LO = np.array([-8.0, -8.0])
HI = np.array([83.0, 66.5])
TEXT_H = 140
WIN = "rehearsal (fake arm, from above)"
GREEN, AMBER = (90, 200, 90), (60, 190, 250)


def P(cm):
    v = (np.asarray(cm, float) - LO) * S
    return int(round(v[0])), int(round(v[1]))


def cm_of(px, py):
    return LO + np.array([px, py], float) / S


class Viewer:
    def __init__(self, world, by_hand=False, speed=1.0):
        self.w, self.by_hand, self.speed = world, by_hand, speed
        self.size = tuple(np.ceil((HI - LO) * S).astype(int))
        self.region, self.region_img = None, None
        self.plan = {"extra": [], "text": "", "path": None}
        self.box_next = False
        self.box_angle = 0.0
        self.note = ""
        self.stale = False          # the box or destination moved since the map was drawn
        self.drawn_for = None       # (box, destination) the map on screen is for
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, self.click)

    # drawing ---------------------------------------------------------------------
    def _region_layer(self):
        r = self.w.cam.region
        if r is self.region:
            return self.region_img
        self.region = r
        self.drawn_for = self._scene()
        if self.stale:
            self.stale = False
            self.note = ""
        if r is None:
            self.region_img = None
            return None
        M = np.array([[r.cell * S, 0, (r.lo_cm[0] - LO[0]) * S], [0, r.cell * S, (r.lo_cm[1] - LO[1]) * S]])
        size = self.size

        def warp(m):
            return cv2.warpAffine(m.astype(np.uint8) * 255, M, size, flags=cv2.INTER_LINEAR) > 127
        clear = warp(r.masks.get("clear", r.masks["reach"]))
        amber = warp(r.masks["reach"]) & ~clear if "clear" in r.masks else np.zeros_like(clear)
        self.region_img = (clear, amber)
        return self.region_img

    def draw(self, links=None):
        w = self.w
        W, H = self.size
        img = np.full((H + TEXT_H, W, 3), 255, np.uint8)
        layer = self._region_layer()
        if layer is not None:
            clear, amber = layer
            tint = img.copy()
            tint[:H][clear] = GREEN
            tint[:H][amber] = AMBER
            img = cv2.addWeighted(img, 0.85 if self.stale else 0.6, tint, 0.15 if self.stale else 0.4, 0)
        for x in range(0, 80, 5):
            cv2.line(img, P((x, LO[1])), P((x, HI[1])), (232, 232, 232), 1)
        for y in range(0, 65, 5):
            cv2.line(img, P((LO[0], y)), P((HI[0], y)), (232, 232, 232), 1)
        cv2.rectangle(img, P((0, 0)), P((75, 58.5)), (120, 120, 120), 2)
        if w.box is not None:
            poly = np.array([P(c) for c in w.box], np.int32)
            cv2.fillPoly(img, [poly], (200, 200, 250))
            cv2.polylines(img, [poly], True, (0, 0, 220), 2)
            for p in w.box_markers.values():
                c = P(p[:2])
                cv2.rectangle(img, (c[0] - 4, c[1] - 4), (c[0] + 4, c[1] + 4), (0, 0, 0), -1)
        if w.dest is not None:
            c = P(w.dest)
            cv2.rectangle(img, (c[0] - 30, c[1] - 30), (c[0] + 30, c[1] + 30), (200, 120, 30), 3)
            cv2.putText(img, "12", (c[0] - 10, c[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 120, 30), 1)
        # the arm, links where given (in between two poses) or where they are now
        keep = dict(w.arm.link)
        if links:
            w.arm.link.update(links)
        fr = w.arm.frames()
        grab = w.arm.grab()
        obj = w.obj[:2].copy()
        if w.held is not None:
            obj = grab + _R(fr[-1][1]) @ w.held
        w.arm.link.update(keep)
        piv = [pv for pv, th in fr]
        d = (grab - piv[-1]) / np.linalg.norm(grab - piv[-1])
        dm = getattr(w, "dims", None) or dict(link_r=2.0, grip_half=4.15, jaw_cm=3.0, jaw_r=0.75, obj_r=2.75)
        tip = grab + dm["jaw_cm"] * d
        pts = piv + [tip]
        body = img.copy()       # the real body: links to the grab point, the gripper's bar, thin jaws
        lk = piv + [grab]
        for a, b in zip(lk[:-1], lk[1:]):
            cv2.line(body, P(a), P(b), (150, 150, 150), int(2 * dm["link_r"] * S))
        nb = np.array([-d[1], d[0]]) * (dm["grip_half"] - dm["link_r"])
        cv2.line(body, P(grab - nb), P(grab + nb), (150, 150, 150), int(2 * dm["link_r"] * S))
        cv2.line(body, P(grab), P(tip - dm["jaw_r"] * d), (150, 150, 150), max(1, int(2 * dm["jaw_r"] * S)))
        img = cv2.addWeighted(img, 0.55, body, 0.45, 0)
        cv2.circle(img, P(obj), int(dm["obj_r"] * S), (0, 140, 255), -1)
        cv2.circle(img, P(obj), int(dm["obj_r"] * S), (0, 90, 180), 2)
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, P(a), P(b), (40, 40, 40), 3)
        for p in piv:
            cv2.circle(img, P(p), 6, (40, 40, 40), -1)
        n = np.array([-d[1], d[0]])
        for s in (1, -1):        # the jaws
            cv2.line(img, P(grab + s * 1.8 * n - 1.5 * d), P(grab + s * 1.8 * n + 2.5 * d), (40, 40, 40), 3)
        cv2.circle(img, P(grab), 4, (0, 0, 255), -1)
        # what the program planned
        pl = self.plan
        if pl["path"] is not None and len(pl["path"]) > 1:
            cv2.polylines(img, [np.array([P(c) for c in pl["path"]], np.int32)], False, (0, 200, 230), 2)
        for label, cm, _, colour in pl["extra"]:
            c = P(cm)
            cv2.circle(img, c, 9, colour, 2)
            cv2.putText(img, label, (c[0] + 10, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        # text: what the program last said, and the keys
        y = H + 22
        lines = [part for t in (w.out.lines if w.out else [])[-3:]
                 for part in textwrap.wrap(t.strip(), 125)][-4:]
        for t in lines:
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            y += 20
        if self.note:
            cv2.putText(img, self.note, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
            y += 22
        if self.by_hand:
            cv2.putText(img, "L-click object | R-click destination | b box, r turn, x remove | m redraw map | "
                        "Enter fetch | q quit", (10, H + TEXT_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (120, 60, 0), 1, cv2.LINE_AA)
        cv2.imshow(WIN, img)

    def _scene(self):
        w = self.w
        return (None if w.box_mid is None else (tuple(np.round(w.box_mid, 1)), round(self.box_angle, 2)),
                None if w.dest is None else tuple(np.round(w.dest, 1)))

    def pump(self, ms=1):
        self.draw()
        return cv2.waitKey(ms) & 0xFF

    def animate(self, before, after):
        """The links from before to after (motor-deg dicts), a few frames."""
        big = max(abs(after[k] - before[k]) for k in before)
        if big < 0.2:
            return
        n = int(min(15, max(2, big / 2)))
        for t in np.linspace(0, 1, n + 1)[1:]:
            self.draw({k: before[k] + t * (after[k] - before[k]) for k in before})
            cv2.waitKey(1)
            _pause(0.02 / self.speed)

    # by hand --------------------------------------------------------------------------
    def click(self, ev, x, y, flags, _):
        if self.w.waiting is False:
            return
        p = cm_of(x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            if self.box_next:
                self.w.put_box(p, self.box_angle)
                self.box_next = False
                self.note = "box moved: press m to look again and redraw the green area"
            else:
                self.w.obj = np.r_[p, 0.0]
        elif ev == cv2.EVENT_RBUTTONDOWN:
            self.w.dest = p
            if self.w.box is not None:
                self.note = "destination moved: press m to redraw the green area for it"

    def ask(self):
        """At the "put the object down" prompt: what the person does. Returns the key."""
        self.w.waiting = True
        try:
            while True:
                k = self.pump(30)
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    return "q"
                if k in (13, 10, 32):
                    self.note = ""
                    return ""
                if k in (ord("q"), 27):
                    return "q"
                if k == ord("m"):
                    if self._scene() != self.drawn_for:
                        self.stale = True
                        self.note = "(redrawing the green area: about 10 s -- the faded one is old)"
                    return "m"
                if k == ord("b"):
                    self.box_next = True
                    self.note = "click where the box goes"
                if k == ord("r") and self.w.box is not None:
                    self.box_angle += math.radians(15)
                    self.w.put_box(self.w.box_mid, self.box_angle)
                    self.note = "box turned: press m to redraw the green area"
                if k == ord("x") and self.w.box is not None:
                    self.w.put_box(None, 0)
                    self.note = "box taken away: press m to redraw"
        finally:
            self.w.waiting = False


_real_sleep = time.sleep


def _pause(s):
    _real_sleep(s)


def _R(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
