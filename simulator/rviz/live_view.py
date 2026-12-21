#!/usr/bin/env python3
"""RViz mirror of simulator/live/scene.json (runs in the ROS container).

Any simulator script (calibration_replay.py now, the live experiment later) describes what
to show by rewriting that one file; this node shows it:
  - the arm:   "urdf" -> /robot_description (RViz RobotModel), "joints" {name: rad} -> TF
               (computed here from the URDF, so no robot_state_publisher is needed and a
               new arm shape takes effect at once) and /joint_states
  - the scene: "markers" (table cm) -> /ev3_live/markers (obstacles, paths, ranges, text)

    python3 rviz/live_view.py [--scene /home/ubuntu/project/live/scene.json]

Started together with RViz by rviz/start_live_view.sh.
"""
import argparse
import json
import math
import os
import xml.etree.ElementTree as ET

import rclpy
from geometry_msgs.msg import Point, TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SCENE = os.path.join(os.path.dirname(HERE), "live", "scene.json")
CM = 0.01
CHAR_W, SPACE_W, LINE_H = 0.42, 0.45, 1.5   # text layout, in units of the text height


def text_w(word):
    """Width of a word in text heights: RViz's font is proportional, so capitals and
    digits take more room than lower case, and i l . , ( ) less."""
    w = 0.0
    for c in word:
        if c in "il.,:;!|'`()[]{}":
            w += 0.28
        elif c in "mwMW":
            w += 0.7
        elif c.isupper():
            w += 0.56
        elif c.isdigit():
            w += 0.48
        else:
            w += CHAR_W
    return w


# ---------------------------------------------------------------------------------------
# quaternions (x, y, z, w)
# ---------------------------------------------------------------------------------------
def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def q_rpy(r, p, y):
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def q_axis(axis, a):
    n = math.sqrt(sum(v * v for v in axis)) or 1.0
    s = math.sin(a / 2) / n
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(a / 2))


def parse_joints(urdf):
    """URDF text -> [{name, type, parent, child, xyz, rpy, axis}]."""
    out = []
    for j in ET.fromstring(urdf).findall("joint"):
        o = j.find("origin")
        ax = j.find("axis")
        out.append({
            "name": j.get("name"), "type": j.get("type"),
            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
            "xyz": [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()],
            "rpy": [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()],
            "axis": [float(v) for v in (ax.get("xyz") if ax is not None else "0 0 1").split()],
        })
    return out


# The camera (rviz/live_view.rviz: perspective, straight down) looks at VIEW_FOCAL (world, m)
# from VIEW_DISTANCE above. A scene's "view" {"center_cm", "zoom"} is shown by moving the
# table frame: that table point under the camera, and the table raised towards it
# (zoom = VIEW_DISTANCE / distance left), eased over a second or so. The title hangs off
# "table_home" (the table where it is without zoom), so it stays where it is.
VIEW_FOCAL = (0.40, -0.28)
VIEW_DISTANCE = 1.11
HOME_VIEW = (40.0, 28.0, 1.0)        # table cm under the camera, zoom: the whole table
VIEW_EASE = 0.5                      # of the way to the scene's view each tick (20 a second): only smooths
                                     # between scene writes (the mirror eases the view itself and places
                                     # its labels for the view it sends)


class LiveView(Node):
    def __init__(self, scene_path):
        super().__init__("ev3_live_view")
        self.path = scene_path
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_urdf = self.create_publisher(String, "/robot_description", latched)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/ev3_live/markers", latched)
        self.tf = TransformBroadcaster(self)
        self.stamp = None
        self.urdf = None
        self.joints_def = []
        self.joints = {}
        self.markers_key = None
        self.view_target = list(HOME_VIEW)
        self.view_now = list(HOME_VIEW)
        self.create_timer(0.05, self.tick)
        self.get_logger().info("watching {}".format(self.path))

    # -- scene file ------------------------------------------------------------------------
    def read(self):
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp == self.stamp:
            return
        try:
            with open(self.path) as f:
                scene = json.load(f)
        except (ValueError, OSError):
            return                      # caught mid-write: next tick
        self.stamp = stamp
        urdf = scene.get("urdf")
        if urdf and urdf != self.urdf:
            try:
                self.joints_def = parse_joints(urdf)
            except ET.ParseError as e:
                self.get_logger().error("bad URDF in the scene: {}".format(e))
            else:
                self.urdf = urdf
                self.pub_urdf.publish(String(data=urdf))
                self.get_logger().info("new arm: {} joints".format(
                    sum(j["type"] != "fixed" for j in self.joints_def)))
        self.joints = scene.get("joints") or {}
        v = scene.get("view")
        self.view_target = ([float(v["center_cm"][0]), float(v["center_cm"][1]), max(1.0, min(4.0, float(v["zoom"])))]
                            if v else list(HOME_VIEW))
        key = json.dumps([scene.get("markers"), scene.get("text")], sort_keys=True)
        if key != self.markers_key:
            self.markers_key = key
            self.pub_mk.publish(self.marker_array(scene))

    # -- output ----------------------------------------------------------------------------
    def tick(self):
        self.read()
        if not self.joints_def:
            return
        now = self.get_clock().now().to_msg()
        tfs = []
        for j in self.joints_def:
            q = q_rpy(*j["rpy"])
            xyz = j["xyz"]
            if j["type"] in ("revolute", "continuous"):
                q = q_mul(q, q_axis(j["axis"], float(self.joints.get(j["name"], 0.0))))
            elif j["type"] == "prismatic":
                d = float(self.joints.get(j["name"], 0.0))
                xyz = [xyz[i] + j["axis"][i] * d for i in range(3)]   # (axis in the parent frame: good enough here)
            if j["name"] == "world_to_table":     # the zoom: the table moved under the camera
                xyz = self.table_xyz(xyz, j["rpy"][0])
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id, t.child_frame_id = j["parent"], j["child"]
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
            (t.transform.rotation.x, t.transform.rotation.y,
             t.transform.rotation.z, t.transform.rotation.w) = q
            tfs.append(t)
        home = TransformStamped()                 # the table without zoom: the title hangs off it
        home.header.stamp = now
        home.header.frame_id, home.child_frame_id = "world", "table_home"
        (home.transform.rotation.x, home.transform.rotation.y,
         home.transform.rotation.z, home.transform.rotation.w) = q_rpy(math.pi, 0.0, 0.0)
        tfs.append(home)
        self.tf.sendTransform(tfs)
        js = JointState()
        js.header.stamp = now
        movable = [j["name"] for j in self.joints_def if j["type"] != "fixed"]
        js.name = movable
        js.position = [float(self.joints.get(n, 0.0)) for n in movable]
        self.pub_js.publish(js)

    def table_xyz(self, xyz, roll):
        """world_to_table's translation for the view (eased towards the scene's): table point
        (cx, cy) under the camera, the table raised so it looks `zoom` times bigger."""
        self.view_now = [a + VIEW_EASE * (b - a) for a, b in zip(self.view_now, self.view_target)]
        cx, cy, z = self.view_now
        return [VIEW_FOCAL[0] - cx * CM + xyz[0], VIEW_FOCAL[1] - math.cos(roll) * cy * CM + xyz[1],
                VIEW_DISTANCE * (1.0 - 1.0 / z) + xyz[2]]

    @staticmethod
    def split_text(specs, line_dir):
        """RViz's top-down view draws every space (and line break) in a text marker as a huge
        gap, so each word becomes its own marker, laid out like normal text: centred on the
        given point, lines going down the screen (table y * line_dir)."""
        out = []
        for s in specs:
            if s["type"] != "text" or not any(c in s.get("text", "") for c in " \n"):
                out.append(s)
                continue
            size = float(s.get("size_cm", 0.5))
            gap = SPACE_W * size
            x0, y0 = s["points_cm"][0][0], s["points_cm"][0][1]
            z = s["points_cm"][0][2] if len(s["points_cm"][0]) > 2 else 0.0
            lines = s["text"].split("\n")
            for li, line in enumerate(lines):
                words = line.split()
                width = sum(text_w(w) for w in words) * size + gap * max(0, len(words) - 1)
                x = x0 - width / 2
                y = y0 + line_dir * size * LINE_H * (li - (len(lines) - 1) / 2)
                for w in words:
                    t = dict(s)
                    t["text"] = w
                    t["points_cm"] = [[x + text_w(w) * size / 2, y, z]]
                    out.append(t)
                    x += text_w(w) * size + gap
        return out

    def marker_array(self, scene):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        now = self.get_clock().now().to_msg()
        specs = list(scene.get("markers") or [])
        if scene.get("text"):
            specs.append({"type": "text", "ns": "stage", "frame": "table_home",
                          "points_cm": [scene.get("text_at_cm", [40, -5, -12])],
                          "text": scene["text"], "size_cm": 2.3, "color": [1, 1, 1, 1]})
        specs = self.split_text(specs, float(scene.get("line_dir", 1.0)))
        types = {"line_strip": Marker.LINE_STRIP, "line_list": Marker.LINE_LIST, "points": Marker.SPHERE_LIST,
                 "cubes": Marker.CUBE_LIST,
                 "triangles": Marker.TRIANGLE_LIST, "text": Marker.TEXT_VIEW_FACING,
                 "cylinder": Marker.CYLINDER, "cube": Marker.CUBE, "sphere": Marker.SPHERE}
        for i, s in enumerate(specs):
            m = Marker()
            m.header.frame_id = s.get("frame", "table")
            m.header.stamp = now
            m.ns, m.id = s.get("ns", "scene"), i
            m.type, m.action = types[s["type"]], Marker.ADD
            m.pose.orientation.w = 1.0
            c = s.get("color", [1, 1, 1, 1])
            m.color = ColorRGBA(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=float(c[3]))
            pts = [[float(v) * CM for v in p] + [0.0] * (3 - len(p)) for p in s.get("points_cm", [])]
            size = float(s.get("size_cm", 0.5)) * CM
            if s["type"] in ("line_strip", "line_list", "points", "triangles", "cubes"):
                m.points = [Point(x=p[0], y=p[1], z=p[2]) for p in pts]
                m.scale.x = m.scale.y = m.scale.z = size if s["type"] != "triangles" else 1.0
                if s["type"] == "cubes":                 # flat tiles: cell size across, thin
                    m.scale.z = float(s.get("thick_cm", 0.2)) * CM
                if "colors" in s:
                    m.colors = [ColorRGBA(r=float(k[0]), g=float(k[1]), b=float(k[2]), a=float(k[3])) for k in s["colors"]]
            else:
                p = pts[0] if pts else [0.0, 0.0, 0.0]
                m.pose.position.x, m.pose.position.y, m.pose.position.z = p
                yaw = float(s.get("yaw", 0.0))
                m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                if s["type"] == "text":
                    m.text = s.get("text", "")
                    m.scale.z = size
                else:
                    sc = [float(v) * CM for v in s.get("scale_cm", [1, 1, 1])]
                    m.scale.x, m.scale.y, m.scale.z = sc
            arr.markers.append(m)
        return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=DEFAULT_SCENE)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = LiveView(args.scene)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
