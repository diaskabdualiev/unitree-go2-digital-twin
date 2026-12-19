# Source this file in every terminal that runs ROS 2 tools for the Go2 twin:
#     source $ROOT/go2_nav/env.sh
#
# The twin and go2_ctrl talk plain DDS (CycloneDDS, loopback interface, domain 0, like unitree_mujoco).
# ROS 2 sees their topics directly when it uses the same DDS implementation and the same interface.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # repository root
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery><ParticipantIndex>auto</ParticipantIndex><Peers><Peer address="localhost"/></Peers></Discovery></Domain></CycloneDDS>'
