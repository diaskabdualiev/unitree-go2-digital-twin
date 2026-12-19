"""Print a short progress report for the newest Go2 training run.

Run from the IsaacLab folder:

    uv run --no-sync python ../go2_lab/progress.py            # newest run
    uv run --no-sync python ../go2_lab/progress.py <run_dir>   # a specific run

Reads the TensorBoard event file that training writes, so it works while training is running.
"""

import glob
import os
import sys
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOG_ROOT = os.path.join("logs", "rsl_rl", "unitree_go2_velocity")

# (label, tag, what a good value looks like)
ROWS = [
    ("mean reward", "Train/mean_reward", "should grow"),
    ("episode length", "Train/mean_episode_length", "max 1000 = robot never falls"),
    ("command speed limit", "Curriculum/lin_vel_cmd_levels", "grows 0.1 -> 1.0 m/s"),
    ("velocity error xy", "Metrics/base_velocity/error_vel_xy", "should shrink"),
    ("velocity error yaw", "Metrics/base_velocity/error_vel_yaw", "should shrink"),
    ("fell over (share)", "Episode_Termination/bad_orientation", "should go to 0"),
    ("body hit ground (share)", "Episode_Termination/base_contact", "should go to 0"),
    ("survived episode (share)", "Episode_Termination/time_out", "should go to 1"),
    ("action noise std", "Policy/mean_std", "slowly shrinks"),
    ("steps per second", "Perf/total_fps", ""),
]


def main():
    if len(sys.argv) > 1:
        run_dir = sys.argv[1]
    else:
        runs = sorted(glob.glob(os.path.join(LOG_ROOT, "*", "")))
        if not runs:
            sys.exit(f"No runs in {os.path.abspath(LOG_ROOT)} yet.")
        run_dir = runs[-1]

    events = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
    if not events:
        sys.exit(f"No TensorBoard event file in {run_dir} yet.")

    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    tags = set(acc.Tags()["scalars"])

    def series(tag):
        return acc.Scalars(tag) if tag in tags else []

    ref = series("Loss/value") or series("Train/mean_reward")
    if not ref:
        sys.exit("The run has not logged anything yet.")
    iteration = ref[-1].step
    age = time.time() - os.path.getmtime(events[-1])
    checkpoints = sorted(
        glob.glob(os.path.join(run_dir, "model_*.pt")), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0])
    )

    print(f"run:        {os.path.abspath(run_dir)}")
    print(f"iteration:  {iteration}    last log write: {age:.0f} s ago" + ("  (looks stopped)" if age > 120 else ""))
    print(f"checkpoint: {os.path.basename(checkpoints[-1]) if checkpoints else 'none yet'}")
    if len(ref) >= 2 and ref[-1].step > ref[0].step:
        per_it = (ref[-1].wall_time - ref[0].wall_time) / (ref[-1].step - ref[0].step)
        print(f"speed:      {per_it:.2f} s per iteration")
    print()
    print(f"{'metric':<26}{'now':>10}{'100 it ago':>12}{'start':>10}   note")
    for label, tag, note in ROWS:
        s = series(tag)
        if not s:
            continue
        past = next((e.value for e in reversed(s) if e.step <= s[-1].step - 100), s[0].value)
        print(f"{label:<26}{s[-1].value:>10.3f}{past:>12.3f}{s[0].value:>10.3f}   {note}")


if __name__ == "__main__":
    main()
