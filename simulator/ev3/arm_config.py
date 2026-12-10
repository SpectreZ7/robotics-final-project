"""Wiring and calibration of the real arm. Edit THIS file, not main.py.

Joint angle convention (same as the URDF / MoveIt):
  - zero pose: both links straight along the arm's +x direction
  - positive angle = counter-clockwise seen from ABOVE (the camera view)
Use the direction test in main.py (press UP at the start screen) to check each joint,
and flip `direction` if it turns the wrong way.
"""
from pybricks.parameters import Port, Direction

# Names must match "joint_names" in trajectory.json.
JOINTS = [
    {
        "name": "joint1",                 # shoulder
        "port": Port.B,
        "direction": Direction.COUNTERCLOCKWISE,
        "gears": None,                    # e.g. [12, 36] (motor gear, joint gear) or [[12, 20], [12, 36]]
        "min_deg": -150, "max_deg": 150,  # keep equal to (or inside) the URDF limits
        # Stall homing only: speed sign picks the direction, angle = joint angle at the hard stop.
        "home_speed": -60, "home_angle_deg": -150,
    },
    {
        "name": "joint2",                 # elbow
        "port": Port.C,
        "direction": Direction.COUNTERCLOCKWISE,
        "gears": None,
        "min_deg": -150, "max_deg": 150,
        "home_speed": -60, "home_angle_deg": -150,
    },
]

# Pressing tool (medium motor). Set to None if not mounted.
TOOL = {"port": Port.A, "press_deg": 90, "speed": 400}
PRESS_AT_END = False

# "manual": put the arm in the zero pose by hand, then press CENTER.
# "stall":  each joint drives slowly into its hard stop (only if the arm has safe mechanical stops!).
HOMING = "manual"

MOVE_TO_START_SPEED = 45   # deg/s (joint side) for the unplanned move to the first trajectory point
START_TOLERANCE_DEG = 5    # ask for confirmation if the arm is further than this from the plan start
TIME_SCALE = 1.0           # > 1 plays the trajectory slower (2.0 = half speed)

TRAJECTORY_FILE = "trajectory.json"
LOG_FILE = "run_log.csv"   # commanded vs measured angles, for the experiments
