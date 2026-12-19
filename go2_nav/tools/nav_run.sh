#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
cd $ROOT
source go2_nav/env.sh
export ROS_DOMAIN_ID=7
setsid ros2 launch go2_nav/nav.launch.py rviz:=false map:=$PWD/go2_nav/maps/hub_3d.db initial_pose:="$1" > /tmp/hub/nav.log 2>&1 &
echo $! > /tmp/hub/nav.pid
sleep 25
shift
python3 go2_nav/delivery.py "$@"
echo "delivery exit $?"
