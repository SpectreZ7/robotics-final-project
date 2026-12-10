"""Save every trajectory planned in RViz as the EV3 playback file.

MoveIt publishes each plan on /display_planned_path (the "ghost" arm animation in RViz).
This node listens there, so the workflow is simply: press "Plan" in RViz -> file is written.

    ros2 run ev3_arm_tools export_trajectory
    ros2 run ev3_arm_tools export_trajectory --ros-args -p rate_hz:=20.0 -p output:=/path/trajectory.json

Parameters:
  output      file the EV3 project downloads (default ~/project/ev3/trajectory.json)
  archive_dir every plan is also kept here with a timestamp, for the experiment log
  joints      arm joints, in the order the EV3 expects
  rate_hz     resampling rate of the playback file
"""
import json
import os
import time

import rclpy
from moveit_msgs.msg import DisplayTrajectory
from rclpy.node import Node

from ev3_arm_tools.trajectory_io import build_file, concat_segments

PROJECT = os.path.expanduser("~/project")


class TrajectoryExporter(Node):
    def __init__(self):
        super().__init__("ev3_trajectory_exporter")
        self.output = self.declare_parameter("output", os.path.join(PROJECT, "ev3", "trajectory.json")).value
        self.archive_dir = self.declare_parameter("archive_dir", os.path.join(PROJECT, "exports")).value
        self.joints = list(self.declare_parameter("joints", ["joint1", "joint2"]).value)
        self.rate_hz = float(self.declare_parameter("rate_hz", 20.0).value)
        self.create_subscription(DisplayTrajectory, "/display_planned_path", self.on_plan, 10)
        self.get_logger().info(f"Waiting for plans on /display_planned_path -> {self.output}")

    def on_plan(self, msg: DisplayTrajectory):
        segments = []
        for robot_traj in msg.trajectory:
            jt = robot_traj.joint_trajectory
            try:
                idx = [list(jt.joint_names).index(j) for j in self.joints]
            except ValueError:
                self.get_logger().warn(f"Plan has joints {list(jt.joint_names)}, expected {self.joints}; skipped")
                return
            times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points]
            rows = [[p.positions[i] for i in idx] for p in jt.points]
            segments.append((times, rows))

        times, rows = concat_segments(segments)
        if not times:
            self.get_logger().warn("Empty plan; nothing written")
            return
        data = build_file(self.joints, times, rows, 1.0 / self.rate_hz)
        data["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")

        self._write(self.output, data)
        os.makedirs(self.archive_dir, exist_ok=True)
        self._write(os.path.join(self.archive_dir, time.strftime("plan_%Y%m%d_%H%M%S.json")), data)

        start, end = data["points"][0][1:], data["points"][-1][1:]
        self.get_logger().info(
            f"Saved {len(data['points'])} points, {data['duration']:.2f} s, "
            f"start {start} -> goal {end} (deg) to {self.output}")

    @staticmethod
    def _write(path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(tmp, path)


def main():
    rclpy.init()
    node = TrajectoryExporter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
