#!/usr/bin/env python3
"""Tell the RViz live view what to show, by rewriting simulator/live/scene.json.

The container mounts simulator/ (Mac or Linux side writes, rviz/live_view.py inside the
container reads), so this works from the Mac and from inside the container alike.

    from live_scene import Scene
    view = Scene(urdf_text, table_z="down")
    view.show(joints={"joint1": 0.3, "joint2": 1.1}, text="hello", markers=[...])

Markers are plain dicts in TABLE cm (the camera frame; see URDF_translator.py), drawn by
the live view: line_strip / line_list / points / triangles / text / cylinder / cube /
sphere, with points_cm, color [r, g, b, a], size_cm or scale_cm. Use Scene.up(h) for a
height above the table (the table frame's z points down by default).

    python simulator/live_scene.py --start      # start RViz + the live view in the container
    python simulator/live_scene.py --home       # show the current arm at home
"""
import argparse
import json
import math
import os
import subprocess
import textwrap
import threading
import time
from pathlib import Path

SIM = Path(__file__).resolve().parent
SCENE_FILE = SIM / "live" / "scene.json"
CONTAINER = "ev3-arm-ros"
CONTAINER_SIM = "/home/ubuntu/project"
FORMAT = "ev3-live/1"
TEXT_WIDTH = 60          # characters per line of the title above the table

# colours
WHITE, GREY, RED, GREEN, BLUE, ORANGE, YELLOW, CYAN = (
    [1, 1, 1, 1], [0.6, 0.6, 0.6, 1], [0.9, 0.2, 0.2, 1], [0.2, 0.85, 0.3, 1],
    [0.3, 0.55, 1.0, 1], [1.0, 0.6, 0.1, 1], [1.0, 0.9, 0.2, 1], [0.2, 0.9, 0.9, 1])


def faded(c, a):
    return [c[0], c[1], c[2], a]


class Scene:
    def __init__(self, urdf, table_z="down", path=SCENE_FILE):
        self.urdf = urdf
        self.sign = -1.0 if table_z == "down" else 1.0
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seq = 0

    def up(self, h_cm):
        """Table-frame z (cm) of a point h_cm above the table."""
        return self.sign * h_cm

    def show(self, joints, text="", markers=(), text_at_cm=None, view=None):
        """view: {"center_cm": [x, y], "zoom": z} -- the table point to put in the middle of
        RViz and how much closer (rviz/live_view.py moves the table towards the camera; the
        title stays put). None: the whole table."""
        self.seq += 1
        text = "\n".join(textwrap.fill(part, TEXT_WIDTH) for part in text.split("\n")) if text else ""
        d = {"format": FORMAT, "seq": self.seq, "time": time.time(), "urdf": self.urdf,
             "joints": {k: float(v) for k, v in joints.items()}, "text": text,
             "line_dir": -self.sign, "markers": list(markers)}
        if text_at_cm is not None:
            d["text_at_cm"] = list(text_at_cm)
        if view is not None:
            d["view"] = {"center_cm": [float(v) for v in view["center_cm"]], "zoom": float(view["zoom"])}
        # a temporary file of this writer's own: two writers at once (a run with --rviz and a
        # replay, say) then only take turns on the screen -- with one shared name, one's
        # rename found the file already moved by the other, and its mirror switched off
        tmp = self.path.with_name("{}.{}.{}.tmp".format(self.path.stem, os.getpid(), threading.get_ident()))
        tmp.write_text(json.dumps(d))
        os.replace(tmp, self.path)          # the viewer never sees a half-written file

    # -- marker helpers (table cm) ---------------------------------------------------------
    def label(self, xy, text, colour=WHITE, size=2.0, h=12.0):
        return {"type": "text", "points_cm": [[xy[0], xy[1], self.up(h)]], "text": text,
                "size_cm": size, "color": colour}

    def line(self, pts, colour, width=0.6, h=1.0):
        return {"type": "line_strip", "points_cm": [[p[0], p[1], self.up(h)] for p in pts],
                "size_cm": width, "color": colour}

    def dots(self, pts, colour, size=1.2, h=1.0):
        return {"type": "points", "points_cm": [[p[0], p[1], self.up(h)] for p in pts],
                "size_cm": size, "color": colour}

    def cells(self, centres, size, colour, h=0.2):
        """Flat square tiles (size cm) at the given table points: an area, e.g. the reach map."""
        return {"type": "cubes", "points_cm": [[float(p[0]), float(p[1]), self.up(h)] for p in centres],
                "size_cm": float(size), "thick_cm": 0.2, "color": colour}

    def fan(self, centre, radius, a0, a1, colour, h=0.5, n=40):
        """Filled circle sector (angles in rad, table frame): the sweep a joint can make."""
        pts = []
        for i in range(n):
            t0 = a0 + (a1 - a0) * i / n
            t1 = a0 + (a1 - a0) * (i + 1) / n
            for t in (None, t0, t1):
                p = centre if t is None else (centre[0] + radius * math.cos(t), centre[1] + radius * math.sin(t))
                pts.append([p[0], p[1], self.up(h)])
        pts += [q for i in range(0, len(pts), 3) for q in (pts[i], pts[i + 2], pts[i + 1])]  # both windings
        return {"type": "triangles", "points_cm": pts, "color": colour}

    def disc(self, xy, radius, colour, height=1.0):
        return {"type": "cylinder", "points_cm": [[xy[0], xy[1], self.up(height / 2)]],
                "scale_cm": [2 * radius, 2 * radius, height], "color": colour}

    def box(self, xy, size, yaw, colour, height=1.0):
        return {"type": "cube", "points_cm": [[xy[0], xy[1], self.up(height / 2)]], "yaw": yaw,
                "scale_cm": [size[0], size[1], height], "color": colour}

    def capsule(self, a, b, radius, colour, height=1.0):
        """A knowthyself/collide.py obstacle: a box between two half-round ends -> [markers]."""
        (ax, ay), (bx, by) = a, b
        length = math.hypot(bx - ax, by - ay)
        out = [self.disc((ax, ay), radius, colour, height), self.disc((bx, by), radius, colour, height)]
        if length > 1e-6:
            out.append(self.box(((ax + bx) / 2, (ay + by) / 2), (length, 2 * radius),
                                math.atan2(by - ay, bx - ax), colour, height))
        return out


# ---------------------------------------------------------------------------------------
# The viewer in the container
# ---------------------------------------------------------------------------------------
def container_running():
    try:
        out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.stdout.strip() == "true"


def start_viewer():
    """(Re)start RViz + rviz/live_view.py on the container's VNC desktop. -> message."""
    if not container_running():
        return ("the {} container is not running: start it with 'docker compose up -d' in "
                "simulator/, then open http://localhost:6080".format(CONTAINER))
    r = subprocess.run(["docker", "exec", "-u", "ubuntu", CONTAINER, "bash", CONTAINER_SIM + "/rviz/start_live_view.sh"],
                       capture_output=True, text=True, timeout=30)
    return (r.stdout + r.stderr).strip() + "  -> open http://localhost:6080"


def main():
    import URDF_translator as ut
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ut.add_arm_args(ap)
    ap.add_argument("--start", action="store_true", help="start RViz + the live view in the container")
    ap.add_argument("--home", action="store_true", help="show the arm at home")
    args = ap.parse_args()
    if args.start:
        print(start_viewer())
    if args.home or not args.start:
        arm = ut.arm_from_args(args)
        view = Scene(ut.to_urdf(arm))
        view.show(arm.joint_values([0.0] * arm.n),
                  text="{} at home: {} joints on motors {} (learned {})".format(
                      Path(arm.source).name, arm.n, ", ".join(arm.joints), arm.saved))
        print("showing {} at home".format(arm.source))


if __name__ == "__main__":
    main()
