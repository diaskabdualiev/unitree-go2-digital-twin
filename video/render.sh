#!/bin/bash
# render.sh <name> <policy: arena|blind> <seconds> [ENV=VALUE ...]      (SEED=<n> in the environment: other random draws)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # repository root
cd $ROOT/IsaacLab
name=$1; pol=$2; secs=$3; shift 3
if [ "$pol" = arena ]; then CK=$PWD/logs/rsl_rl/unitree_go2_velocity/2026-12-06_07-41-51_corridor3/model_8398.pt
else CK=$ROOT/policies/go2_rough_newton_2026-12-02/model_3999.pt; fi
OUT=$(dirname $CK)/videos; DST=$ROOT/media/go2-arena; mkdir -p $DST; rm -rf $OUT
env GO2_CORRIDOR_POLICY=$pol GO2_RUNS=1 GO2_TIME_LIMIT=$secs GO2_VIDEO=1 GO2_CAM_SIZE=1080x1920 GO2_CAM_EYE=0,-1.5,1.7 GO2_CAM_LOOK=0,0.7,0.15 GO2_CAM_FOCAL=24 "$@" \
  LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 timeout 1500 uv run --no-sync python ../go2_lab/corridor_run.py \
  --task Unitree-Go2-Corridor --checkpoint $CK ${SEED:+--seed $SEED} --video --video_length $(( (secs + ${LINGER:-0}) * 50 )) > /tmp/render_$name.log 2>&1
echo "$name exit $?"; grep -E "CORRIDOR robot|Traceback|Error" /tmp/render_$name.log | cut -c1-110 | tail -3
i=0; for f in $(ls $OUT/play/*.mp4 2>/dev/null | sort); do mv $f $DST/${name}_$i.mp4; echo "  -> ${name}_$i.mp4"; i=$((i+1)); done
rm -rf $OUT
