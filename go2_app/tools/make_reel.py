#!/usr/bin/env python3
"""Cut the demo reel from one recorded delivery (go2_app/tools/record_demo.sh).

    python3 go2_app/tools/make_reel.py /tmp/go2_reel ~/Videos/go2-delivery-reel.mp4

Parts: title card, the order page (room picked, order placed), the delivery filmed by the chase camera with
the page's live map in the corner, end card. The page pictures are the real page drawn by headless Chrome
from the state log of the run (server.py ?replay=T). Walking legs are sped up; the speed is shown on screen.
"""

import bisect
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, VIDEO = sys.argv[1], os.path.expanduser(sys.argv[2])
PORT, FPS, W, H = 8092, 25, 1280, 720
SPEED = {"to_shop": 1.5, "loading": 1.0, "to_room": 1.5, "handover": 1.0, "to_home": 3.0}
STATS = os.environ.get("REEL_STATS", "10 / 10 deliveries   ·   105 s per order on average")
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font = lambda size, bold=False: ImageFont.truetype(BOLD if bold else REGULAR, size)  # noqa: E731

# ---- the run: frames (one per 1/25 simulated second) with the wall time each was saved at, and the state log
frames = sorted(f for f in os.listdir(f"{OUT}/rec") if f.endswith(".png"))
saved = [os.stat(f"{OUT}/rec/{f}").st_mtime for f in frames]
log = [json.loads(line) for line in open(f"{OUT}/state.jsonl")]
order = next(e for e in log if e.get("event") == "order")
end = next(e for e in log if e.get("event") == "end")
room = order["room"].split("_")[1]
frame_at = lambda t: min(len(frames) - 1, bisect.bisect_left(saved, t))  # noqa: E731
stages, last = [], None  # (stage, first frame, last frame)
for e in log:
    if "stage" in e and e["stage"] != last and e["stage"] in SPEED:
        if stages:
            stages[-1][2] = frame_at(e["t"])
        stages.append([e["stage"], frame_at(e["t"]), None])
        last = e["stage"]
stages[-1][2] = frame_at(end["t"] + 1.5)
print("stages:", [(s, a, b, f"{(b - a) / FPS:.1f}s") for s, a, b in stages], "order ok:", end["ok"])

CAPTION = {
    "to_shop": "Order placed on the web page  ·  the robot walks to the shop",
    "loading": "The order is put into the box on its back",
    "to_room": f"Autonomous navigation to room {room}  ·  ROS 2 Nav2, lidar localisation",
    "handover": f"Order handed over in room {room}",
    "to_home": "The robot returns to its base",
}

# ---- source frame for every output frame of the delivery part
shots = []  # (source frame, stage)
for stage, a, b in stages:
    k = 0
    while a + round(k * SPEED[stage]) < b:
        shots.append((a + round(k * SPEED[stage]), stage))
        k += 1
ui_frames = sorted({(i // 5) * 5 for i, _ in shots})

# ---- pictures of the page
os.makedirs(f"{OUT}/ui", exist_ok=True)
server = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "server.py"), "--port", str(PORT), "--log",
                           f"{OUT}/state.jsonl", "--no_orders"], stdout=subprocess.DEVNULL)  # fmt: skip
time.sleep(1.5)


def shot(job):
    name, query, w, h = job
    path = f"{OUT}/ui/{name}.png"
    for _ in range(3):
        if os.path.exists(path) and os.path.getsize(path) > 2000:
            break
        subprocess.run([os.path.join(HERE, "shot.sh"), f"http://127.0.0.1:{PORT}/?{query}", path, str(w), str(h)], timeout=60)
    return path


jobs = [("page_0", f"replay={order['t'] - 5}", W, H), ("page_1", f"replay={order['t'] - 5}&select={order['room']}", W, H),
        ("page_2", f"replay={order['t'] + 1.2}", W, H)]
jobs += [(f"ov_{i:05d}", f"replay={saved[i]}&view=overlay&timer=0", 470, 400) for i in ui_frames]
try:
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(shot, jobs))
finally:
    server.terminate()
print("page pictures:", len(jobs))


# ---- compose
def card(lines):
    im = Image.new("RGB", (W, H), (15, 19, 24))
    d = ImageDraw.Draw(im)
    y = H // 2 - sum(s + 22 for _, s, _, _ in lines) // 2
    for text, size, bold, colour in lines:
        d.text((W // 2, y), text, font=font(size, bold), fill=colour, anchor="ma")
        y += size + 22
    return im


def label(im, text, xy, size=24, bold=True, pad=12, fill=(15, 19, 24, 215), colour=(255, 255, 255)):
    d = ImageDraw.Draw(im, "RGBA")
    box = d.textbbox(xy, text, font=font(size, bold))
    d.rounded_rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), 10, fill=fill)
    d.text(xy, text, font=font(size, bold), fill=colour)


os.makedirs(f"{OUT}/out", exist_ok=True)
for f in os.listdir(f"{OUT}/out"):
    os.remove(f"{OUT}/out/{f}")
n = 0


def put(im, seconds=None):
    global n
    for _ in range(1 if seconds is None else round(seconds * FPS)):
        im.save(f"{OUT}/out/f_{n:05d}.jpg", quality=92)
        n += 1


put(card([("Go2 Delivery", 64, True, (255, 255, 255)),
          ("A robot dog brings orders from the shop to your room", 28, False, (200, 208, 218)),
          ("Digital twin of Unitree Go2 in NVIDIA Isaac Sim", 22, False, (139, 150, 165))]), 2.6)
for name, seconds in (("page_0", 1.2), ("page_1", 1.6), ("page_2", 2.0)):
    put(Image.open(f"{OUT}/ui/{name}.png").convert("RGB").resize((W, H)), seconds)
for i, stage in shots:
    im = Image.open(f"{OUT}/rec/{frames[i]}").convert("RGB").resize((W, H))
    ov = Image.open(f"{OUT}/ui/ov_{(i // 5) * 5:05d}.png").convert("RGBA").resize((400, 340), Image.LANCZOS)
    im.paste(ov, (W - 400 - 16, 16), ov)
    label(im, CAPTION[stage], (28, H - 58))
    if SPEED[stage] != 1.0:
        label(im, f"x{SPEED[stage]:g}", (28, 28), size=22, fill=(34, 197, 94, 230), colour=(6, 33, 15))
    put(im)
put(card([(STATS, 40, True, (255, 255, 255)),
          ("Isaac Sim  ·  RL walking policy through Unitree go2_ctrl  ·  RTAB-Map  ·  ROS 2 Nav2", 22, False, (200, 208, 218)),
          ("Simulation only: the IMU is noise-free, nobody else walks in the building", 19, False, (139, 150, 165))]), 4.5)

os.makedirs(os.path.dirname(VIDEO), exist_ok=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{OUT}/out/f_%05d.jpg", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", VIDEO], check=True)
print(f"{VIDEO}: {n / FPS:.1f} s, {os.path.getsize(VIDEO) / 1e6:.1f} MB")
