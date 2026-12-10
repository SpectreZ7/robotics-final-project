# Ubuntu 22.04 + ROS 2 Humble desktop with a browser VNC desktop, plus MoveIt 2.
FROM tiryoh/ros2-desktop-vnc:humble

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-moveit \
        ros-humble-moveit-setup-assistant \
        ros-humble-pick-ik \
        ros-humble-ros2-control \
        ros-humble-ros2-controllers \
        ros-humble-xacro \
        ros-humble-joint-state-publisher-gui \
        ros-humble-rmw-cyclonedds-cpp \
        liburdfdom-tools \
        python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

# The base image's websockify pulls NumPy 2 into /usr/local, which breaks Ubuntu's
# matplotlib and other apt Python packages built for NumPy 1.x.
RUN pip3 install --no-cache-dir "numpy<2"

# Every terminal in the desktop gets ROS + the project workspace.
RUN printf '%s\n' \
    'source /opt/ros/humble/setup.bash' \
    'export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp' \
    '[ -f "$HOME/project/ros2_ws/install/setup.bash" ] && source "$HOME/project/ros2_ws/install/setup.bash"' \
    'alias cb="cd ~/project/ros2_ws && colcon build --symlink-install && source install/setup.bash"' \
    >> /etc/bash.bashrc
