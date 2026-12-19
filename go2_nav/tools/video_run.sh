#!/bin/bash
# one recorded delivery: twin with Kit renderer, chase camera, frames to /tmp/hub/rec
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
REC=/tmp/hub/rec; mkdir -p $REC; rm -f /tmp/go2_parcel
cd $ROOT/IsaacLab
uv run --no-sync python ../go2_twin/selftest.py --idle ${IDLE:-420} --log /tmp/hub/video_sim.log -- --scene hub --viz kit --camera chase --record $REC --record_fps 25 --no-lidar_points > /tmp/hub/selftest_video.out 2>&1 < /dev/null &
echo $! > /tmp/hub/video_selftest.pid
for i in $(seq 1 240); do grep -q POLICY_ON /tmp/hub/selftest_video.out && break; sleep 1; done
grep -q POLICY_ON /tmp/hub/selftest_video.out || { echo "twin not ready"; tail -20 /tmp/hub/video_sim.log; exit 1; }
echo "POLICY_ON $(date +%T) frames so far $(ls $REC | wc -l)"
/tmp/hub/bin/nav_up.sh "$(/tmp/hub/bin/ros.sh timeout 10 python3 /tmp/hub/bin/odom_pose.py)"; sleep 35
/tmp/hub/bin/ros.sh python3 /tmp/hub/bin/drift.py
cd $ROOT; echo "ORDER START $(date +%T) frames $(ls $REC | wc -l)"
/tmp/hub/bin/ros.sh timeout 400 python3 go2_nav/delivery.py ${ROOM:-room_102} --wait 5 --report /tmp/hub/video_order.jsonl
echo "ORDER END $(date +%T) frames $(ls $REC | wc -l)"
sleep 3
kill -INT -$(cat /tmp/hub/nav.pid); sleep 8; kill -9 -$(cat /tmp/hub/nav.pid) 2>/dev/null
echo VIDEO_RUN_DONE
