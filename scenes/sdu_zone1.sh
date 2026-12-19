#!/bin/sh
# Rebuild the SDU zone used by `run.py --scene sdu`: store row, atrium in front of it, first classroom wing.
# Coloured floor patches: green = SDU store, blue / yellow / red / violet = classrooms 1-4 (north to south).
cd "$(dirname "$0")/.." && IsaacLab/.venv/bin/python -I scenes/blockout.py assets/sdu/sdu.usdc assets/sdu/sdu_zone1.usdc \
  --x -150 -93 --y -66 -9 \
  --mark store,-134.8,-49.5,-129.2,-43.8,0.2,0.7,0.3 \
  --mark room1,-119.2,-24.6,-110.3,-19.2,0.25,0.45,0.9 \
  --mark room2,-119.2,-30.6,-110.3,-25.2,0.9,0.75,0.2 \
  --mark room3,-119.2,-36.6,-110.3,-31.2,0.85,0.35,0.3 \
  --mark room4,-119.2,-42.6,-110.3,-37.2,0.6,0.35,0.8
