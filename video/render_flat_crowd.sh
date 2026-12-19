#!/bin/bash
# render_flat_crowd.sh <name> <checkpoint.pt> <seconds> [ENV=VALUE ...]: go2_lab/flat_crowd.py -> media/go2-arena/<name>.mp4
# Many robots learning to walk on flat ground (the delivery reel).
# Low priority (nice 19).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # repository root
name=$1; CK=$(realpath "$2"); secs=$3; shift 3
[ -f "$CK" ] || { echo "no checkpoint: $2"; exit 1; }   # before anything is removed below
cd $ROOT/IsaacLab
OUT=$(dirname $CK)/videos; DST=$ROOT/media/go2-arena; mkdir -p $DST; rm -rf $OUT
env GO2_CAM_SIZE=1080x1920 "$@" LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 nice -n 19 timeout 1500 uv run --no-sync \
  python ../go2_lab/flat_crowd.py --task Unitree-Go2-Flat-Crowd --checkpoint $CK --video --video_length $(( secs * 50 )) \
  > /tmp/render_$name.log 2>&1 &
pid=$!
wait $pid; echo "$name exit $?"; grep -E "Traceback|Error" /tmp/render_$name.log | cut -c1-160 | tail -3
f=$(ls $OUT/play/*.mp4 2>/dev/null | sort | head -1); [ -n "$f" ] && mv $f $DST/$name.mp4 && echo "  -> $name.mp4"
rm -rf $OUT
