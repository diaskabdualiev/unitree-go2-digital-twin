#!/bin/bash
# Recorded deliveries for the reel: orders go through the order page (state log for the phone animation),
# viewport frames of the twin, robot pose per frame (rec/poses.csv), and what Nav2 sees (slam/). Own DDS domain 7.
#   CAM=chase ROOMS="room_102" FPS=25 OUT=/tmp/g2r/A go2_app/tools/record_reel2.sh
#   CAM=top ROOMS="room_101 room_201 room_103 room_102" FPS=5 OUT=/tmp/g2r/B go2_app/tools/record_reel2.sh
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
P=$ROOT; T=$P/go2_nav/tools
OUT=${OUT:-/tmp/g2r/A}; CAM=${CAM:-chase}; ROOMS=${ROOMS:-room_102}; FPS=${FPS:-25}; PORT=${PORT:-8090}
N=$(echo $ROOMS | wc -w); IDLE=${IDLE:-$((120 + 160 * N))}
mkdir -p /tmp/hub; rm -rf $OUT; mkdir -p $OUT/rec; rm -f /tmp/go2_parcel
cd $P/IsaacLab
uv run --no-sync python ../go2_twin/selftest.py --idle $IDLE --log $OUT/sim.log -- --scene hub --viz kit --camera $CAM \
  --goods --record $OUT/rec --record_fps $FPS --record_res 1920x1080 --no-lidar_points > $OUT/selftest.out 2>&1 < /dev/null &
for i in $(seq 1 300); do grep -q POLICY_ON $OUT/selftest.out && break; sleep 1; done
grep -q POLICY_ON $OUT/selftest.out || { echo "twin not ready"; tail -20 $OUT/sim.log; exit 1; }
echo "POLICY_ON $(date +%T)"
$T/nav_up.sh "$($T/ros.sh timeout 10 python3 $T/odom_pose.py)"; sleep 35
$T/ros.sh python3 $T/drift.py
cd $P
setsid $T/ros.sh python3 go2_app/server.py --port $PORT --log $OUT/state.jsonl > $OUT/server.log 2>&1 < /dev/null &
SRV=$!
$T/ros.sh python3 go2_app/tools/slam_log.py $OUT/slam > $OUT/slam_log.out 2>&1 < /dev/null &
sleep 4
for ROOM in $ROOMS; do
  echo "ORDER $ROOM $(date +%T) frames $(ls $OUT/rec | wc -l)"
  curl -s -X POST -d "{\"room\":\"$ROOM\"}" http://127.0.0.1:$PORT/api/order; echo
  sleep 3
  for i in $(seq 1 220); do sleep 2; curl -s http://127.0.0.1:$PORT/api/state | grep -q '"busy": false' && break; done
  echo "END $ROOM $(date +%T) frames $(ls $OUT/rec | wc -l)"
done
curl -s http://127.0.0.1:$PORT/api/state | python3 -c "import json,sys; s=json.load(sys.stdin); print(s['stage'], s['history'])"
sleep 4
ls --full-time $OUT/rec | awk 'NR>1{print $NF, $6, $7}' > $OUT/frames.txt
pkill -TERM -f "slam_log.py $OUT/slam"; sleep 3
kill -- -$SRV 2>/dev/null; kill -INT -$(cat /tmp/hub/nav.pid); sleep 8; kill -9 -$(cat /tmp/hub/nav.pid) 2>/dev/null
pkill -f "selftest.py --idle" ; sleep 3; pkill -f "run.py --engine physx --domain 7"
for p in $(pgrep -x go2_ctrl); do tr '\0' '\n' < /proc/$p/environ | grep -q '^GO2_DDS_DOMAIN=7$' && kill $p; done
echo RECORD_DONE
