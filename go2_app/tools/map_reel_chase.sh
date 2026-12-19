#!/bin/bash
# Mapping run for the reel, recorded with the chase camera (Isaac Sim window, frames in $OUT/rec, pose per frame in rec/poses.csv): the twin, RTAB-Map from an empty map (into $OUT, the working
# map go2_nav/maps/hub_3d.db is not touched), the same route as go2_nav/tools/map_run.sh, and the logs:
# map snapshots ($OUT/maps), pose and lidar scans ($OUT/slam). Own DDS/ROS domain 7.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
P=$ROOT; T=$P/go2_nav/tools
OUT=${OUT:-/tmp/g2r/D}; rm -rf $OUT; mkdir -p $OUT/rec /tmp/hub
cd $P/IsaacLab
uv run --no-sync python ../go2_twin/selftest.py --idle ${IDLE:-1500} --log $OUT/sim.log -- --scene hub --viz kit --camera chase --record $OUT/rec --record_fps ${FPS:-5} --record_res 1920x1080 --no-lidar_points > $OUT/selftest.out 2>&1 < /dev/null &
for i in $(seq 1 300); do grep -q POLICY_ON $OUT/selftest.out && break; sleep 1; done
grep -q POLICY_ON $OUT/selftest.out || { echo "twin not ready"; tail -20 $OUT/sim.log; exit 1; }
echo "POLICY_ON $(date +%T)"
cd $P; source go2_nav/env.sh; export ROS_DOMAIN_ID=7
setsid ros2 launch go2_nav/slam3d.launch.py rviz:=false map:=$OUT/hub_rec.db > $OUT/slam.log 2>&1 < /dev/null &
LP=$!
python3 go2_app/tools/map_log.py $OUT/maps > $OUT/map_log.out 2>&1 < /dev/null &
python3 go2_app/tools/slam_log.py $OUT/slam > $OUT/slam_log.out 2>&1 < /dev/null &
sleep 12
echo "ROUTE $(date +%T)"
python3 go2_nav/drive_route.py --speed 0.6 --timeout ${RT:-240} "$(grep -o 'drive_route.py --speed 0.6 "[^"]*"' go2_nav/tools/map_run.sh | sed 's/.*0.6 "//; s/"$//')" < /dev/null
echo "route exit $? $(date +%T)"
sleep 4
pkill -TERM -f "map_log.py $OUT/maps"; pkill -TERM -f "slam_log.py $OUT/slam"; sleep 3
kill -INT -$LP; sleep 12; kill -9 -$LP 2>/dev/null
pkill -f "selftest.py --idle" ; sleep 3; pkill -f "run.py --engine physx --domain 7"
for p in $(pgrep -x go2_ctrl); do tr '\0' '\n' < /proc/$p/environ | grep -q '^GO2_DDS_DOMAIN=7$' && kill $p; done
ls $OUT/maps | wc -l; echo MAP_DONE
ls --full-time $OUT/rec | awk 'NR>1{print $NF, $6, $7}' > $OUT/frames.txt
