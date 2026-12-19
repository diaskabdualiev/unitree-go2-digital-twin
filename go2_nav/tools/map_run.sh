#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
cd $ROOT
source go2_nav/env.sh
export ROS_DOMAIN_ID=7
rm -f go2_nav/maps/hub_3d.db
setsid ros2 launch go2_nav/slam3d.launch.py rviz:=false map:=$PWD/go2_nav/maps/hub_3d.db > /tmp/hub/slam.log 2>&1 &
LP=$!
sleep 12
python3 go2_nav/drive_route.py --speed 0.6 "4,14.2 10,14.2 10,17.0 4,17.0 9.3,17.0 10.95,17.0 10.95,18.3 10.95,17.0 10,17.0 10,14.5 16,14.5 16,18.5 16,14.5 20.95,14.5 20.95,18.0 26,18.3 20.95,18.0 20.95,14.5 30,14.2 30,7.8 22.28,7.8 22.28,4.3 22.28,7.8 11.62,7.8 11.62,4.3 11.62,7.8 0.95,7.8 0.95,4.3 2.5,3.5 0.95,4.5 0.95,7.8 1.8,9.5 1.8,11"
echo "route exit $?"
sleep 3
timeout 5 ros2 topic echo /map --once --field info 2>/dev/null | head -12
timeout 5 ros2 run tf2_ros tf2_echo map base_link 2>/dev/null | grep -m1 -A1 Translation
kill -INT -$LP; sleep 12; kill -9 -$LP 2>/dev/null
ls -la go2_nav/maps/
