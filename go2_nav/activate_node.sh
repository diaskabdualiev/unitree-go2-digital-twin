#!/bin/bash
# Bring a ROS 2 lifecycle node to "active", retrying until it answers.
# slam_toolbox is such a node; the stock launch file sends "configure" once and loses it if the
# node has not been discovered yet, which happens with localhost-only DDS discovery.
NODE=${1:?usage: activate_node.sh /node_name}
for attempt in $(seq 1 60); do
    state=$(timeout 5 ros2 lifecycle get "$NODE" 2>/dev/null | awk '{print $1}')
    case "$state" in
        active) echo "[activate_node] $NODE is active"; exit 0 ;;
        unconfigured) timeout 10 ros2 lifecycle set "$NODE" configure > /dev/null 2>&1 ;;
        inactive) timeout 10 ros2 lifecycle set "$NODE" activate > /dev/null 2>&1 ;;
        *) sleep 0.5 ;;
    esac
done
echo "[activate_node] gave up on $NODE (last state: '$state')"
exit 1
