#!/bin/bash
# The three clips of the training part of reel v4 (about 15 minutes): 1024 robots on 64 copies of the corridor
# with the policy at three moments of the training. Then: python3 -I video/build_reel_v4.py
# Rendered 1620x2880, larger than the reel, because the lens of the Kit camera cannot be set: the reel shows a part.
# Before: IsaacLab/.venv/bin/python -I scenes/corridor_grid.py   (assets/arena/corridor_grid.usdc)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # repository root
R=$ROOT/IsaacLab/logs/rsl_rl/unitree_go2_velocity
V="$(dirname "$0")/render_crowd.sh"
SIZE=GO2_CAM_SIZE=1620x2880
# iteration 0: untrained; a nearer camera, the robots fall where they start
bash $V crowd_0 $R/2026-12-06_00-31-15_arena/model_0.pt 6 $SIZE GO2_CAM_EYE=0,-6,12 GO2_CAM_LOOK=0,16,0
# iteration 4300: after the random terrain, before the fine-tuning on this corridor
bash $V crowd_4300 $R/2026-12-06_03-49-16_arena_heading/model_4300.pt 6 $SIZE
# iteration 8398: the final policy (policies/go2_corridor_heightmap_2026-12-06)
bash $V crowd_8398 $R/2026-12-06_07-41-51_corridor3/model_8398.pt 6 $SIZE
echo ALL-DONE
