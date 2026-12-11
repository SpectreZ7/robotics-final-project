#!/bin/bash
# Start (or restart) the live view inside the ROS container: the scene mirror + RViz on the
# VNC desktop (http://localhost:6080). From the Mac:
#   docker exec -u ubuntu ev3-arm-ros bash /home/ubuntu/project/rviz/start_live_view.sh
# Logs: /tmp/ev3_live/*.log in the container.
source /opt/ros/humble/setup.bash
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-$HOME/.Xauthority}
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG=/tmp/ev3_live
mkdir -p "$LOG" "$HERE/../live"
for f in "$LOG"/*.pid; do
  [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null
done
sleep 0.5
nohup python3 "$HERE/live_view.py" > "$LOG/live_view.log" 2>&1 &
echo $! > "$LOG/live_view.pid"
nohup rviz2 -d "$HERE/live_view.rviz" > "$LOG/rviz.log" 2>&1 &
echo $! > "$LOG/rviz.pid"
echo "live view started (pids $(cat "$LOG"/live_view.pid) $(cat "$LOG"/rviz.pid))"
