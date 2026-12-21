"""A dress rehearsal of a lab session: lab/chain_pick_place.py's own main(), start to end,
on a fake arm like Dec 11's (tests/sim_chain.py), with every Enter pressed for you.

--arm dec17: the 2-joint arm of Dec 17 instead, shaped as it learned itself (tests/fixtures/
dec17), reused as --reuse does -- with the play it really had (shoulder +-10 deg, elbow
+-4.5, the elbow kicking the shoulder round) where its learning said +-3.7 / +-1, a camera
as noisy as the real one, and now and then a stall. --scene N: N fetches of Dec 17's own
21:17 setup (object by the right edge, destination by the box's end), the one that failed.

It does what we do at the lab: home, discover, ranges, learn, teach the grab point, fetch
without the box, then put the box down, press m, put the object in the GREEN area and
fetch, and once in the amber area (it must refuse). The fake object is only held if the
jaws close within --grip-cm of it, so a sloppy approach fails the grab as it did Dec 11.
Every move is checked against the REAL box (a 16.5 x 3 cm rectangle), not the capsule
the code thinks it is.

Nothing in config/ or data/ is touched: it all goes to a temporary folder.

    python tests/rehearse_lab.py                 (about five minutes, text only)
    python tests/rehearse_lab.py --boxes 5 --seed 3
    python tests/rehearse_lab.py --show          (watch it in a window: tests/sim_view.py)
    python tests/rehearse_lab.py --by-hand       (you put the object, destination and box down
                                                  with the mouse, and press Enter to fetch)
    python tests/rehearse_lab.py --arm dec17 --plain 1 --boxes 4 --scene 3
"""
import argparse
import builtins
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import sim_chain as sim  # noqa: E402
cp = sim.cp
ch, collide = cp.ch, cp.collide
real_sleep = time.sleep

OBJ, DEST, BOX_IDS = 31, 12, (20, 23)
BOX_L, BOX_D = 16.5, 3.0
# the real body, as measured Dec 17: links 4 cm across (pivot to grab point), the gripper
# 8.3 cm across its jaws (a bar through the grab point, as deep as a link), thin jaws 3 cm
# past the grab point, the bottle 5.5 cm across where the jaws hold it
LINK_R, GRIP_HALF, JAW_CM, JAW_R, OBJ_R = 2.0, 4.15, 3.0, 0.75, 2.75
FIXTURES = ROOT / "tests" / "fixtures"
# Dec 17 21:17, the fetch that failed: the box's middle and heading, the object, the destination
SCENE17 = dict(box_mid=(47.45, 58.6), box_heading=math.atan2(10.6, 8.5), obj=(62.8, 8.0), dest=(29.8, 57.4))


def say(*a):
    print(*a, file=sys.__stderr__, flush=True)


class Brick(sim.FakeBrick):
    """The fake brick, plus the gripper motor A, and every move remembered (links before,
    after, holding or not) for the wall check."""

    def __init__(self, world):
        super().__init__(world.arm, stick=world.opts.get("stick", 0.0), rng=np.random.default_rng(world.seed + 7))
        self.world = world
        self.moves = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def gains(self, ports, p, i):
        return {q: {"speed_p": p, "speed_i": i} for q in ports}

    def wait(self, ports=None, timeout=10, stall_s=None):
        before = dict(self.arm.link)
        r = super().wait(ports, timeout, stall_s)
        held = None if self.world.held is None else np.array(self.world.held)
        self.moves[-1] = (before, dict(self.arm.link), held, self.world.box, list(self.world.out.lines))
        if self.world.viewer:
            self.world.viewer.animate(before, dict(self.arm.link))
        return r


class Tee:
    """The program's output to a file, its last few lines kept (what was it doing)."""

    def __init__(self, f):
        self.f, self.lines, self.buf = f, [], ""

    def write(self, t):
        self.f.write(t)
        self.buf += t
        *done, self.buf = self.buf.split("\n")
        self.lines = (self.lines + [d for d in done if d.strip()])[-3:]

    def flush(self):
        self.f.flush()


class Gripper:
    def __init__(self, world):
        self.world, self.port = world, "A"

    def open(self):
        self.world.held = None
        return {"position": 4000, "did_not_move": False}

    def close(self):
        """Held if the object is between the jaws: within --grip-cm across them and 2 cm
        along them. Closing centres it across the jaws (it slides between them); along
        them it stays where it was."""
        w = self.world
        pv, th = w.arm.frames()[-1]
        grab = w.arm.grab()
        d = (grab - pv) / np.linalg.norm(grab - pv)
        off = w.obj[:2] - grab
        along = float(off @ d)
        across = float(np.cross(np.r_[d, 0], np.r_[off, 0])[2])
        w.grips.append((abs(across), along))
        if abs(across) <= w.grip_cm and abs(along) <= 2.0:
            w.held = sim.R(-th) @ (along * d)          # in the last link's frame
        return {"position": 0, "short_of_closed": 0, "did_not_move": False, "gripped": w.held is not None}


class Camera(sim.FakeCam):
    """The fake camera with what main() asks of the real one."""

    def __init__(self, world):
        super().__init__(world.arm, np.random.default_rng(world.seed), hide=world.opts.get("hide", 0.0),
                         xy=world.opts.get("cam_xy", 0.1), deg=world.opts.get("cam_deg", 0.4))
        self.world = world
        self.ignore, self.expect = set(), set()
        self.find_covered = False
        self._latest = None
        self.region = None

    def look_poses(self, n=8, heights=None):
        w = self.world
        if w.held is not None:
            pv, th = w.arm.frames()[-1]
            w.obj[:2] = w.arm.grab() + sim.R(th) @ w.held
        self.extra = {OBJ: w.obj.copy()}
        if w.dest is not None:
            self.extra[DEST] = np.r_[w.dest, 0.0]
        self.extra.update(w.box_markers)
        return super().look_poses(n, heights)

    def set_reach(self, region):
        self.region = region

    def show(self, extra=(), text="", dots=(), path=None, **_):
        if self.world.viewer:
            self.world.viewer.plan = {"extra": list(extra), "text": text, "path": path}

    def compose(self, frame):
        return frame

    def close(self):
        pass


class World:
    out = None
    viewer = None
    waiting = False
    box_mid = None

    def __init__(self, seed, grip_cm, n_boxes, n_plain, arm="dec11", n_scene=0, box_bias=(0.0, 0.0)):
        self.seed, self.grip_cm, self.kind = seed, grip_cm, arm
        self.dims = dict(link_r=LINK_R, grip_half=GRIP_HALF, jaw_cm=JAW_CM, jaw_r=JAW_R, obj_r=OBJ_R)  # for the viewer
        self.box_bias = np.asarray(box_bias, float)   # the real box this far from where its markers say
        if arm == "dec17":
            model = ch.Chain.load(FIXTURES / "dec17" / "chain_model_10-30.json")
            model.tool = np.array(json.loads((FIXTURES / "dec17" / "grab_point.json").read_text())["uv"])
            g = np.random.default_rng(seed + 50)
            # the play seen in operation (+-8..14 deg on the shoulder, Dec 17's checks), the
            # elbow's motor riding on the shoulder's link and swinging it through its play
            # (learning sweep: 6-10 deg), a zero a degree or so out, 0.3 cm / 1 deg of camera
            # noise per marker, now and then a move that stalls part way
            self.opts = dict(hide=0.03, stick=0.04, cam_xy=0.3, cam_deg=1.0)
            self.arm = sim.ChainArm(model, [20.0, 9.0], rng=np.random.default_rng(seed), react=0.3,
                                    off_deg=g.uniform(-1.0, 1.0, model.n))
        else:
            name = next(k for k in sim.ARMS if "Dec 11" in k)
            spec, spare, self.opts = sim.ARMS[name]
            self.arm = sim.FakeArm(spec, spare, rng=np.random.default_rng(seed), react=self.opts.get("react", 0.0),
                                   base=self.opts.get("base", (25.0, 20.0)))
        self.arm.ports.append("A")             # the gripper
        self.arm.motor["A"] = self.arm.zero["A"] = 0.0
        self.g = np.random.default_rng(seed + 100)
        self.obj = np.array([60.0, 50.0, 0.0])  # out of the way while it learns
        self.dest = None
        self.box_markers, self.box = {}, None
        self.held = None
        self.grips = []
        self.cam = Camera(self)
        self.brick = Brick(self)
        self.steps = ["plain"] * n_plain + ["box"] * n_boxes + ["scene"] * n_scene + ["quit"]
        self.fetches = []          # what we asked for at each Enter: (kind, object, dest, box)
        self.box_tries = 0

    # where things can go --------------------------------------------------------
    def true_reach_points(self, n):
        """Grab points of the REAL arm (its links' true limits), on the table."""
        out = []
        while len(out) < n:
            keep = dict(self.arm.link)
            for j in self.arm.spec:
                lo, hi = j["lim"]
                self.arm.link[j["port"]] = self.g.uniform(lo + 8, hi - 8) - self.arm.zero[j["port"]]
            p = self.arm.grab()
            self.arm.link.update(keep)
            if 8 <= p[0] <= 67 and 8 <= p[1] <= 52:
                out.append(p)
        return out

    def place_plain(self):
        self.box_markers, self.box = {}, None
        while True:
            a, b = self.true_reach_points(2)
            if np.hypot(*(a - b)) > 15:
                break
        self.obj = np.r_[a, 0.0]
        self.dest = b
        self.fetches.append(["plain", a.tolist(), b.tolist(), None])

    def place_box(self):
        """The box somewhere in the arm's reach, clear of the arm as it is now and of the
        destination; the destination on the far side of it from the arm, often."""
        model = self.model
        for _ in range(500):
            mid = self.true_reach_points(1)[0]
            h = self.g.uniform(-math.pi, math.pi)
            u = np.array([math.cos(h), math.sin(h)])
            box = rect(mid, u)
            if self.true_clearance(box) < 4:
                continue
            dest = self.true_reach_points(1)[0]
            if point_rect(dest, box) < 8:
                continue
            self.put_box(mid, h)
            self.dest = dest
            self.obj = np.array([70.0, 55.0, 0.0])      # out of the way while it draws the map
            return
        raise RuntimeError("no place for the box")

    def put_box(self, mid, h):
        """The box (its markers 5.25 cm either side of its middle, along it), or none. The
        real box is box_bias from where its markers put it (the camera's height correction)."""
        if mid is None:
            self.box, self.box_markers, self.box_mid = None, {}, None
            return
        mid = np.asarray(mid, float)
        u = np.array([math.cos(h), math.sin(h)])
        self.box, self.box_mid = rect(mid + self.box_bias, u), mid
        self.box_markers = {BOX_IDS[0]: np.r_[mid - 5.25 * u, h], BOX_IDS[1]: np.r_[mid + 5.25 * u, h]}

    def pick_in_region(self, green):
        """A spot in the map's green (or amber: in reach, not green) area, 1.5 cm inside it,
        on the table and not under the box."""
        import cv2
        r = self.cam.region
        m = r.masks["clear"] if green else (r.masks["reach"] & ~r.masks["clear"])
        k = int(round(3.0 / r.cell)) | 1
        m = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        rows, cols = np.nonzero(m)
        order = self.g.permutation(len(rows))
        for i in order:
            p = r.lo_cm + r.cell * np.array([cols[i], rows[i]])
            if 6 <= p[0] <= 69 and 6 <= p[1] <= 52.5 and point_rect(p, self.box) > OBJ_R + 1 \
                    and np.hypot(*(p - self.dest)) > 12:
                return p
        return None

    def true_clearance(self, box, links=None, held=None):
        """The real arm's body (links where the slop left them) against the real box, cm.
        held: where the object sits in the last link's frame (None: not holding it)."""
        keep = dict(self.arm.link)
        if links:
            self.arm.link.update(links)
        fr = self.arm.frames()
        grab = self.arm.grab()
        self.arm.link.update(keep)
        piv = [pv for pv, th in fr]
        u = (grab - piv[-1]) / np.linalg.norm(grab - piv[-1])
        v = np.array([-u[1], u[0]])
        pts = piv + [grab]
        d = min(seg_rect(pts[k], pts[k + 1], box) for k in range(len(pts) - 1)) - LINK_R
        bar = (GRIP_HALF - LINK_R) * v
        d = min(d, seg_rect(grab - bar, grab + bar, box) - LINK_R)
        d = min(d, seg_rect(grab, grab + (JAW_CM - JAW_R) * u, box) - JAW_R)
        if held is not None:
            d = min(d, point_rect(grab + sim.R(fr[-1][1]) @ np.asarray(held, float), box) - OBJ_R)
        return d

    # the person at the keyboard ------------------------------------------------
    def answer(self, prompt=""):
        say_prompt = prompt.strip().splitlines()[-1][:70] if prompt.strip() else ""
        if "HOME pose" in prompt:
            return ""
        if "Use it anyway" in prompt:
            say("   (learning said the shape fit is rough -- answering n)")
            return "n"
        if "Where do I grab" in prompt:
            self.obj = np.r_[self.arm.grab(), 0.0]
            return ""
        if "6)" in prompt:
            self.model = self._find_model()
            if self.by_hand:
                if self.dest is None:          # a start: both somewhere in reach
                    a, b = self.true_reach_points(2)
                    self.obj, self.dest = np.r_[a, 0.0], b
                k = self.viewer.ask()
                if k == "":
                    self.fetches.append(["hand", self.obj[:2].tolist(), self.dest.tolist(), self.box_markers_list()])
                return k
            if self.viewer:
                for _ in range(15):
                    self.viewer.pump(20)
            if self.fetches and self.fetches[-1][0] == "scene-map":
                self.obj = np.r_[SCENE17["obj"], 0.0]
                self.fetches[-1] = ["scene", list(SCENE17["obj"]), list(SCENE17["dest"]), self.box_markers_list()]
                return ""
            if self.fetches and self.fetches[-1][0] == "box-map":
                # the map for this box is being drawn: wait for it, then green or amber
                t0 = time.time()
                while self.cam.region is None or self.cam.region.dest is None or \
                        np.hypot(*(self.cam.region.dest - self.dest)) > cp.DEST_TOL_CM + 0.5:
                    # (the map's destination: the marker, or up to DEST_TOL_CM inside the reach)
                    if self.viewer:
                        self.viewer.pump(100)
                    else:
                        real_sleep(0.1)
                    if time.time() - t0 > 120:
                        raise RuntimeError("the map never came")
                self.map_seconds.append(time.time() - t0)
                green = self.box_tries % 4 != 3          # every 4th: try the amber area
                p = self.pick_in_region(green)
                if p is None:
                    self.fetches[-1] = ["box-none", None, self.dest.tolist(), self.box_markers_list(), green]
                    self.box_tries += 1
                    return self._next()
                self.obj = np.r_[p, 0.0]
                self.fetches[-1] = ["green" if green else "amber", p.tolist(), self.dest.tolist(),
                                    self.box_markers_list()]
                self.box_tries += 1
                return ""
            return self._next()
        say("   unexpected prompt: " + say_prompt)
        return ""

    def _next(self):
        step = self.steps.pop(0)
        if step == "plain":
            self.place_plain()
            return ""
        if step == "scene":
            self.put_box(SCENE17["box_mid"], SCENE17["box_heading"])
            self.dest = np.array(SCENE17["dest"], float)
            self.obj = np.array([70.0, 55.0, 0.0])
            self.fetches.append(["scene-map", None, self.dest.tolist(), self.box_markers_list()])
            return "m"
        if step == "box":
            self.place_box()
            self.cam.region = None
            self.fetches.append(["box-map", None, self.dest.tolist(), self.box_markers_list()])
            return "m"
        return "q"

    def box_markers_list(self):
        return {str(k): [round(float(x), 2) for x in v] for k, v in self.box_markers.items()}

    def _find_model(self):
        m = [c for c in ch.saved_arms()]
        return m[-1] if m else None


def rect(mid, u):
    v = np.array([-u[1], u[0]])
    a, b = BOX_L / 2, BOX_D / 2
    return [mid + a * u + b * v, mid - a * u + b * v, mid - a * u - b * v, mid + a * u - b * v]


def point_rect(p, box):
    p = np.asarray(p, float)
    if inside(p, box):
        return -1.0
    return min(float(collide.seg_seg(p, p, box[i], box[(i + 1) % 4])) for i in range(4))


def inside(p, box):
    s = [float(np.cross(np.r_[box[(i + 1) % 4] - box[i], 0], np.r_[p - box[i], 0])[2]) for i in range(4)]
    return all(v >= 0 for v in s) or all(v <= 0 for v in s)


def seg_rect(a, b, box):
    if inside(a, box) or inside(b, box):
        return -1.0
    return min(float(collide.seg_seg(a, b, box[i], box[(i + 1) % 4])) for i in range(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plain", type=int, default=3, help="fetches with no box")
    ap.add_argument("--boxes", type=int, default=6, help="fetches with the box (every 4th into the amber area)")
    ap.add_argument("--grip-cm", type=float, default=1.5, help="the jaws only hold it if they close this near it")
    ap.add_argument("--log", default=None, help="where the program's own output goes (default: the temp folder)")
    ap.add_argument("--show", action="store_true", help="watch it in a window (tests/sim_view.py)")
    ap.add_argument("--by-hand", action="store_true", help="you put things down with the mouse (implies --show)")
    ap.add_argument("--speed", type=float, default=1.0, help="--show: how fast the arm moves on screen")
    ap.add_argument("--arm", choices=["dec11", "dec17"], default="dec11",
                    help="dec17: the 2-joint arm of Dec 17 as it learned itself, with its real play")
    ap.add_argument("--scene", type=int, default=0, help="fetches of Dec 17 21:17's setup (the one that failed)")
    ap.add_argument("--box-bias", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX", "DY"),
                    help="cm the real box is from where the camera's height correction puts it")
    ap.add_argument("--tight", action="store_true", help="plan the shortest way (as before Dec 18), not the roomiest")
    a = ap.parse_args()
    if a.tight:
        collide.ROOMY_CM = ()

    tmp = Path(tempfile.mkdtemp(prefix="rehearse_"))
    (tmp / "data").mkdir()
    (tmp / "config").mkdir()
    ch.CONFIG_DIR, ch.LEGACY, ch.GRAB_POINT = tmp / "config", tmp / "config" / "none.json", tmp / "config" / "grab_point.json"
    cp.ROOT = tmp

    w = World(a.seed, a.grip_cm, a.boxes, a.plain, arm=a.arm, n_scene=a.scene, box_bias=a.box_bias)
    if a.arm == "dec17":       # the arm as it learned itself, reused: no learning, no teaching
        for f in ("chain_model_10-30.json", "grab_point.json"):
            shutil.copy(FIXTURES / "dec17" / f, tmp / "config" / f)
    w.model, w.map_seconds = None, []
    w.by_hand = a.by_hand
    if a.show or a.by_hand:
        import sim_view
        w.viewer = sim_view.Viewer(w, by_hand=a.by_hand, speed=a.speed)
        if a.by_hand:
            w.steps = []
        say("Learning the arm first (about a minute){}".format(
            "; then put things down in the window and press Enter there" if a.by_hand else ""))
    cp.Brick = lambda host, port: w.brick
    cp.PoseCamera = lambda *x, **k: w.cam
    cp.gripper_mod.Gripper = lambda brick, duty=None: Gripper(w)
    cp.input = w.answer
    time.sleep = lambda s: None
    sys.argv = ["chain_pick_place.py", "fake-brick"] + (["--reuse"] if a.arm == "dec17" else ["--reteach"])

    log = Path(a.log) if a.log else tmp / "lab_output.txt"
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        old = sys.stdout
        w.out = Tee(f)
        sys.stdout = w.out
        try:
            cp.main()
        except BaseException as e:          # a crash is what this is here to find
            import traceback
            traceback.print_exc(file=f)
            sys.stdout = old
            say("CRASHED: {!r} -- see {}".format(e, log))
            raise
        finally:
            sys.stdout = old
    secs = time.time() - t0

    rec = json.loads(next((tmp / "data").glob("chain_pick_place_*.json")).read_text())
    model = w._find_model()
    say("Rehearsal (seed {}), {:.0f} s; the program's output: {}".format(a.seed, secs, log))
    if model is not None:
        say("   learned slop {} deg (true {}); gearing {}".format(
            " / ".join("{:.0f}".format(v) for v in model.info["slop_deg"]),
            " / ".join(str(j["slop"]) for j in w.arm.spec),
            " / ".join("{:.2f}".format(s) for s in model.slope)))
    if "stopped" in rec:
        say("   STOPPED: " + rec["stopped"])
    asked = [f for f in w.fetches if f[0] not in ("box-map", "box-none")]
    runs = rec["runs"]
    bad = 0
    for i, r in enumerate(runs):
        kind = asked[i][0] if i < len(asked) else "?"
        if "refused" in r:
            out = "refused: " + r["refused"]
            bad += kind not in ("amber", "hand")
        elif "blocked" in r:
            out = "BLOCKED: " + r["blocked"]
            bad += 1
        elif "placed_off_cm" in r:
            out = "placed {:.1f} cm from the destination".format(r["placed_off_cm"])
            bad += kind == "amber" or r["placed_off_cm"] > 3
        elif kind == "hand" and not r.get("steps"):
            out = "(nothing done)"
        else:
            out = "?"
            bad += 1
        grips = [s[1] for s in r["steps"] if s[0] == "grip"]
        notes = r.get("travel") or []
        say("   {:5s} object ({:4.1f},{:4.1f}) -> {}{}{}".format(
            kind, *r["object_cm"], out, "  [{} grab(s)]".format(len(grips)) if grips else "",
            "  [planned again {}x]".format(len(notes)) if notes else ""))
        for n in notes:
            say("         replanned: " + n)
        if r.get("home"):
            say("         (could not get home: {})".format(r["home"]))
    if w.grips:
        say("   jaws closed with the object {} cm across / along them (held if under {} / 2)".format(
            ", ".join("{:.1f}/{:+.1f}".format(*v) for v in w.grips), a.grip_cm))
    nones = sum(f[0] == "box-none" for f in w.fetches)
    if nones:
        say("   ({} box placement(s) had no spot to try in the map's area: skipped)".format(nones))
    if w.map_seconds:
        say("   green map took {} s to draw".format(", ".join("{:.0f}".format(v) for v in w.map_seconds)))
    # every move, against the real box down at the time
    touches, closest = 0, np.inf
    for before, after, held, box, doing in w.brick.moves:
        if box is None:
            continue
        cs = [w.true_clearance(box, {k: before[k] + t * (after[k] - before[k]) for k in before}, held)
              for t in np.linspace(0, 1, 15)]
        closest = min(closest, min(cs))
        n = sum(c < 0 for c in cs)
        touches += n > 0
        if n:
            say("   TOUCH: {:.1f} cm, {} -> {} (holding: {}); it was doing:\n      {}".format(
                min(cs), {k: round(v) for k, v in before.items()}, {k: round(v) for k, v in after.items()},
                held is not None, "\n      ".join(doing)))
    say("   real body's closest approach to the real box {:.1f} cm; {} move(s) touched it".format(closest, touches))
    say("   " + ("ok" if bad == 0 and touches == 0 and "stopped" not in rec else "NOT OK: {} fetch(es) wrong, {} touches".format(bad, touches)))
    if w.viewer and not a.by_hand:
        import cv2
        w.viewer.note = "done: any key in this window closes it"
        w.viewer.pump(1)
        cv2.waitKey(0)
    return 0 if bad == 0 and touches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
