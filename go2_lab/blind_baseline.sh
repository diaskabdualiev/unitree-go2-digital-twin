#!/bin/bash
# Blind baseline for the comparison in the reel: the training of the height-map policy, without the height map.
#   stage 1  Unitree-Go2-Velocity-Arena-Blind   from policies/go2_rough_newton_2026-12-02/model_3999.pt, +N1 iterations
#   stage 2  Unitree-Go2-Corridor-Train-Blind   from stage 1, +N2 iterations
# After each stage the corridor is run 10 times (seed 42) and 30 times (seed 7), as for the height-map policy.
# Summary: IsaacLab/logs/train_logs/blind_baseline.txt (the last line is BASELINE-DONE or BASELINE-FAILED).
#
#   bash go2_lab/blind_baseline.sh [N1=1900] [N2=4100] [NUM_ENVS]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # repository root
P=$ROOT
cd $P/IsaacLab || exit 1
N1=${1:-1900}; N2=${2:-4100}; ENVS=${3:+--num_envs $3}
RUNS=$PWD/logs/rsl_rl/unitree_go2_velocity
OUT=$PWD/logs/train_logs/blind_baseline${BB_TAG:-}.txt
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
note() { echo "$(date '+%F %T') $*" | tee -a $OUT; }

train() {  # task, run name, iterations, checkpoint -> path of the last checkpoint in $CK
  local log=logs/train_logs/$2_$(date +%F_%H-%M).log
  note "train $1 +$3 from $4 (log $log)"
  uv run --no-sync python ../go2_lab/train.py --task $1 physics=newton_mjwarp --max_iterations $3 --run_name $2 --checkpoint $4 $ENVS > $log 2>&1
  local rc=$?
  local dir=$(ls -d $RUNS/*_$2 2>/dev/null | tail -1)
  CK=$(ls -v $dir/model_*.pt 2>/dev/null | tail -1)
  local level=$(grep -a "Curriculum/terrain_levels" $log | tail -1 | tr -s ' ')
  note "  exit $rc last checkpoint ${CK:-NONE} $level"
  [ -n "$CK" ]
}

runs() {  # label, checkpoint
  for spec in "10 42" "30 7"; do
    set -- $1 $2 $spec
    GO2_CORRIDOR_POLICY=blind GO2_RUNS=$3 timeout 1500 uv run --no-sync python ../go2_lab/corridor_run.py \
      --task Unitree-Go2-Corridor --checkpoint $2 --seed $4 > /tmp/bb_$1_$3.log 2>&1
    note "  $1, $3 runs, seed $4: $(grep -a 'CORRIDOR summary' /tmp/bb_$1_$3.log | sed 's/CORRIDOR summary: //')"
  done
}

note "blind baseline: N1=$N1 N2=$N2 $ENVS"
train Unitree-Go2-Velocity-Arena-Blind blind_arena $N1 $P/policies/go2_rough_newton_2026-12-02/model_3999.pt || { note BASELINE-FAILED; exit 1; }
CK1=$CK; runs random_terrain_only $CK1
train Unitree-Go2-Corridor-Train-Blind blind_corridor $N2 $CK1 || { note BASELINE-FAILED; exit 1; }
runs corridor_trained $CK
note BASELINE-DONE
