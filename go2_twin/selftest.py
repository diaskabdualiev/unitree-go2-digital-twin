"""Automatic check of the twin: start the simulator without a window, start go2_ctrl in a pseudo-terminal,
"press" 1 (stand), 2 (policy), W (forward) and report base height and speed.

Runs in its own DDS domain, so it does not disturb a simulator/controller that is already running.
Run from the IsaacLab folder:

    uv run --no-sync python ../go2_twin/selftest.py [--engine newton|physx]
"""

import argparse
import os
import pty
import re
import select
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
CTRL_DIR = os.path.join(PROJECT, "third_party", "unitree_rl_lab", "deploy", "robots", "go2", "build")

parser = argparse.ArgumentParser()
parser.add_argument("--engine", dest="physics", default="physx")
parser.add_argument("--domain", type=int, default=7)
parser.add_argument("--log", default="/tmp/go2_twin_selftest.log")
parser.add_argument("--idle", type=float, default=0.0,
                    help="Instead of walking, stand on the policy for this many seconds and leave the driving to someone else "
                    "(velocity commands on rt/cmd_vel), e.g. a navigation stack under test.")
parser.add_argument("--cmdvel", action="store_true",
                    help="Drive with velocity commands on rt/cmd_vel (0.5 m/s forward, 0.3 rad/s turn) instead of the W key, "
                    "and report the lidar and odometry topics.")
parser.add_argument("extra", nargs="*", help="Extra arguments for run.py.")
args = parser.parse_args()

env = dict(
    os.environ, LD_PRELOAD="/lib/aarch64-linux-gnu/libgomp.so.1", GO2_DDS_DOMAIN=str(args.domain),
    GO2_KEYS="terminal",  # keys are fed as characters through the pseudo-terminal
)  # fmt: skip
sim_log = open(args.log, "w")
sim = subprocess.Popen(
    [sys.executable, os.path.join(ROOT, "run.py"), "--engine", args.physics, "--domain", str(args.domain),
     "--duration", str(40 + args.idle), *args.extra],
    stdout=sim_log, stderr=subprocess.STDOUT, env=env,
)  # fmt: skip


def sim_lines():
    with open(args.log, errors="replace") as f:
        return [line for line in f.read().splitlines() if "[go2_twin]" in line]


deadline = time.time() + 300
while not any("READY" in line for line in sim_lines()):
    if sim.poll() is not None or time.time() > deadline:
        print("Simulator did not become ready. Last output:")
        print("".join(open(args.log, errors="replace").readlines()[-25:]))
        sys.exit(1)
    time.sleep(0.5)
t0 = time.time()
print(sim_lines()[0])

pid, fd = pty.fork()
if pid == 0:
    os.chdir(CTRL_DIR)
    os.execve("./go2_ctrl", ["./go2_ctrl", "--network", "lo"], env)

ctrl_out = b""


def pump(seconds, key=None):
    """Let the controller run for `seconds`; optionally keep a key pressed (repeat every 0.1 s)."""
    global ctrl_out
    end = time.time() + seconds
    while time.time() < end:
        if key:
            os.write(fd, key)
        if select.select([fd], [], [], 0.1)[0]:
            try:
                ctrl_out += os.read(fd, 65536)
            except OSError:
                break


# wait until the controller has connected to the simulator and is reading the keyboard
deadline = time.time() + 30
while b"Keyboard remote" not in ctrl_out and time.time() < deadline:
    pump(0.2)
if b"Keyboard remote" not in ctrl_out:
    print("Controller did not connect to the simulator within 30 s.")
pump(1.5)
os.write(fd, b"1"); pump(6.0)  # stand up
os.write(fd, b"2"); pump(4.0)  # policy on, stand still
if args.idle > 0:
    topics = ""
    print("POLICY_ON", flush=True)
    pump(args.idle)
elif args.cmdvel:
    tool = os.path.join(ROOT, "dds", "build", "dds_tool")
    echo = subprocess.Popen([tool, "echo", "4", str(args.domain)], stdout=subprocess.PIPE, text=True)
    drive = subprocess.Popen([tool, "cmdvel", "0.5", "0.0", "0.3", "6", str(args.domain)])
    pump(6.0)  # walk on velocity commands, no keys
    drive.wait()
    topics = echo.communicate()[0]
else:
    topics = ""
    pump(6.0, key=b"w")  # walk forward
pump(3.0)  # stop
os.write(fd, b"0"); pump(1.0)
try:
    os.kill(pid, 15)
except ProcessLookupError:
    pass
sim.wait(timeout=180)

if topics:
    print("--- topics seen by another DDS program (4 s)")
    print("  " + topics.strip().replace("\n", "\n  "))
print("--- controller")
for line in re.sub(rb"\x1b\[[0-9;]*m", b"", ctrl_out).decode(errors="replace").splitlines():
    if re.search(r"Connected|FSM|Policy directory|error|critical", line):
        print("  " + line.strip().lstrip("w")[:140])
print("--- simulator (after the controller connects: stand, +6 s policy, +4 s forward for 6 s, stop, relax)")
for line in sim_lines()[1:]:
    print("  " + line[11:])
errors = [line for line in open(args.log, errors="replace") if "Traceback" in line or "Error" in line]
if errors:
    print("--- errors in simulator log:", len(errors))
    print("".join(errors[:5]))
