#!/bin/bash
# One delivery ordered through the order page, recorded: viewport frames of the twin (chase camera) in
# $OUT/rec and the state log of the page in $OUT/state.jsonl. Opens the Isaac Sim window. Own DDS domain 7.
#   ROOM=room_102 OUT=/tmp/go2_reel go2_app/tools/record_demo.sh
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
P=$ROOT; T=$P/go2_nav/tools
OUT=${OUT:-/tmp/go2_reel}; ROOM=${ROOM:-room_102}; PORT=${PORT:-8090}
mkdir -p /tmp/hub; rm -rf $OUT; mkdir -p $OUT/rec; rm -f /tmp/go2_parcel
cd $P/IsaacLab
uv run --no-sync python ../go2_twin/selftest.py --idle ${IDLE:-330} --log $OUT/sim.log -- --scene hub --viz kit --camera chase \
  --record $OUT/rec --record_fps 25 --no-lidar_points > $OUT/selftest.out 2>&1 < /dev/null &
for i in $(seq 1 240); do grep -q POLICY_ON $OUT/selftest.out && break; sleep 1; done
grep -q POLICY_ON $OUT/selftest.out || { echo "twin not ready"; tail -20 $OUT/sim.log; exit 1; }
echo "POLICY_ON $(date +%T)"
$T/nav_up.sh "$($T/ros.sh timeout 10 python3 $T/odom_pose.py)"; sleep 35
$T/ros.sh python3 $T/drift.py
cd $P
setsid $T/ros.sh python3 go2_app/server.py --port $PORT --log $OUT/state.jsonl > $OUT/server.log 2>&1 < /dev/null &
SRV=$!
$T/ros.sh python3 go2_app/tools/slam_log.py $OUT/slam > $OUT/slam_log.out 2>&1 < /dev/null &
SLAM=$!; sleep 4
echo "ORDER $(date +%T) frames $(ls $OUT/rec | wc -l)"
curl -s -X POST -d "{\"room\":\"$ROOM\"}" http://127.0.0.1:$PORT/api/order; echo
for i in $(seq 1 200); do sleep 2; curl -s http://127.0.0.1:$PORT/api/state | grep -q '"busy": false' && break; done
echo "END $(date +%T) frames $(ls $OUT/rec | wc -l)"; curl -s http://127.0.0.1:$PORT/api/state | python3 -c "import json,sys; s=json.load(sys.stdin); print(s['stage'], s['history'])"
sleep 4
ls --full-time $OUT/rec | awk 'NR>1{print $NF, $6, $7}' > $OUT/frames.txt
pkill -TERM -f "slam_log.py $OUT/slam"; sleep 2
kill -- -$SRV 2>/dev/null; kill -INT -$(cat /tmp/hub/nav.pid); sleep 8; kill -9 -$(cat /tmp/hub/nav.pid) 2>/dev/null
pkill -f "selftest.py --idle" ; sleep 3; pkill -f "run.py --engine physx --domain 7"
for p in $(pgrep -x go2_ctrl); do tr '\0' '\n' < /proc/$p/environ | grep -q '^GO2_DDS_DOMAIN=7$' && kill $p; done  # the controller selftest.py started
echo RECORD_DONE
