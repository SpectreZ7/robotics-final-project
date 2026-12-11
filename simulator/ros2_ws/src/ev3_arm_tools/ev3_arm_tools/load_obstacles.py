"""Put the table obstacles from a YAML/JSON file into MoveIt's planning scene.

Replaces all existing world objects, so re-running after moving an obstacle updates RViz.

    ros2 run ev3_arm_tools load_obstacles --ros-args -p file:=/path/obstacles.yaml
"""
import math
import os

import rclpy
import yaml
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

DEFAULT_FILE = os.path.expanduser("~/project/ros2_ws/src/ev3_arm_description/config/obstacles.yaml")


def box_object(frame, ob, padding=0.0):
    co = CollisionObject()
    co.header.frame_id = frame
    co.id = str(ob["name"])
    prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) + 2 * padding for v in ob["size"]])
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in ob["position"])
    yaw = math.radians(float(ob.get("yaw_deg", 0.0)))
    pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    co.primitives.append(prim)
    co.primitive_poses.append(pose)
    co.operation = CollisionObject.ADD
    return co


def main():
    rclpy.init()
    node = Node("ev3_obstacle_loader")
    path = node.declare_parameter("file", DEFAULT_FILE).value
    with open(path) as f:
        spec = yaml.safe_load(f) or {}
    frame = spec.get("frame", "world")
    padding = float(spec.get("padding", 0.0))
    obstacles = spec.get("obstacles") or []

    scene = PlanningScene(is_diff=True)
    clear = CollisionObject(operation=CollisionObject.REMOVE)  # empty id = remove all world objects
    clear.header.frame_id = frame
    scene.world.collision_objects.append(clear)
    scene.world.collision_objects += [box_object(frame, ob, padding) for ob in obstacles]

    client = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    if not client.wait_for_service(timeout_sec=10.0):
        node.get_logger().error("/apply_planning_scene not available - is MoveIt (demo.launch.py) running?")
    else:
        fut = client.call_async(ApplyPlanningScene.Request(scene=scene))
        rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
        ok = fut.result() is not None and fut.result().success
        names = [o["name"] for o in obstacles]
        node.get_logger().info(f"{'Loaded' if ok else 'FAILED to load'} {len(names)} obstacles {names} "
                               f"(+{padding*100:.1f} cm safety margin) from {path}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
