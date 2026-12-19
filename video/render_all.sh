#!/bin/bash
# Renders every clip of the reel (about 10 minutes). Then:
#   A_FELL=<time from the A_blind line> B_FINISH=<time from the B_full line> python3 -I video/build_reel.py
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # repository root
A=$ROOT/assets/arena/arena.usdc
LINGER=2 bash "$(dirname "$0")/render.sh" B_full arena 40 GO2_SCAN_VIS=1 GO2_LINGER=2
# Blind policy. Of 7 single runs (seeds 1-7, 2026-12-07) four tripped on the first deck within 3 s and three fell
# in the pits about 2.8 m in after 11-14 s; seed 7 is one of the latter (falls at 11.4 s), so the clip shows it walking.
SEED=7 LINGER=3 bash "$(dirname "$0")/render.sh" A_blind blind 14 GO2_NO_RESET=1 GO2_LINGER=3
bash "$(dirname "$0")/render.sh" C_lidar arena 9 GO2_LIDAR_VIS=1 GO2_CAM_EYE=0,-2.4,2.5 GO2_CAM_LOOK=0,1.2,0.1 GO2_CAM_FOCAL=20
# head camera with the obstacles marked + depth -> D_cam.mp4 (written by corridor_run.py itself); from the middle
# of the pallets into the K-rails, where the rails, a partition and both QR codes come into view
bash "$(dirname "$0")/render.sh" D_pov arena 14 GO2_POV=$ROOT/media/go2-arena/D_cam.mp4 GO2_START=0.48,3.234,71.2 GO2_START_Z=0.022 GO2_WP0=1

# the two views of the photos, on the stand-alone courses of arena.usdc; the robot waits behind the camera
bash "$(dirname "$0")/render.sh" S_krails arena 1 GO2_USD=$A GO2_START=1.9,-2.6,90 GO2_V_MAX=0 GO2_CAM_WORLD=1 GO2_CAM_EYE=-0.35,-1.0,1.8 GO2_CAM_LOOK=1.7,3.2,0.0 GO2_CAM_FOCAL=16
bash "$(dirname "$0")/render.sh" S_pallets arena 1 GO2_USD=$A GO2_START=5.2,-2.6,90 GO2_V_MAX=0 GO2_CAM_WORLD=1 GO2_CAM_EYE=4.25,-1.15,1.75 GO2_CAM_LOOK=6.4,3.2,0.0 GO2_CAM_FOCAL=16
echo ALL-DONE
