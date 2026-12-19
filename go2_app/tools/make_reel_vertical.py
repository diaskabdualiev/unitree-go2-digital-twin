#!/usr/bin/env python3
"""Vertical reel (1080 x 1920) with a voice-over, cut from one recorded delivery (record_demo.sh).

    python3 go2_app/tools/make_reel_vertical.py /tmp/go2_reel go2_app/reel/voice_ru ~/Videos/go2-delivery-reel-ru.mp4

Top: the chase camera. Middle: subtitles of the voice-over. Bottom: what the navigation stack sees, drawn from
slam_log.py of the same run: the map built by RTAB-Map, the costmap's inflation band around the walls, the lidar
scan, the path planned by Nav2 and the robot's pose as estimated on the map (not the simulator's true pose).
The voice folder holds the wav files and script.json (texts, which line is said over which leg). The footage of
a walking leg is sped up to the length of its narration; the factor is shown on screen. Subtitle timing inside
a line is split by the number of characters, so it is approximate.
"""

import bisect
import json
import math
import os
import subprocess
import sys
import wave
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT, VOICE, VIDEO = sys.argv[1], sys.argv[2], os.path.expanduser(sys.argv[3])
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
with open(os.path.join(VOICE, "script.json")) as f:
    S = json.load(f)
W, H, FPS = 1080, 1920, 25
CAM_Y, CAM_H = 170, 608
SUB_Y, SUB_H = 790, 180
MAP_X, MAP_Y, MAP_W = 40, 1040, 1000
BG, DIM, GREEN, YELLOW = (12, 15, 20), (139, 150, 165), (52, 224, 120), (250, 204, 21)
SCAN = (255, 120, 40)
UBUNTU, DEJAVU = "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fonts = {}


def font(size, weight="Bold"):
    if (size, weight) not in _fonts:
        try:
            f = ImageFont.truetype(UBUNTU, size)
            f.set_variation_by_name(weight)
        except Exception:
            f = ImageFont.truetype(DEJAVU, size)
        _fonts[size, weight] = f
    return _fonts[size, weight]


# ---- the run: frames (one per 1/25 simulated second, with the wall time each was saved), order log, SLAM log
frames = sorted(f for f in os.listdir(f"{OUT}/rec") if f.endswith(".png"))
saved = [os.stat(f"{OUT}/rec/{f}").st_mtime for f in frames]
log = [json.loads(line) for line in open(f"{OUT}/state.jsonl")]
order = next(e for e in log if e.get("event") == "order")
end = next(e for e in log if e.get("event") == "end")
ROOM = order["room"].split("_")[1]
tr = lambda s: s.replace("{room}", ROOM)  # noqa: E731
frame_at = lambda t: min(len(frames) - 1, bisect.bisect_left(saved, t))  # noqa: E731
stage_range, last = {}, None
for e in log:
    if "stage" in e and e["stage"] != last and e["stage"] in S["stages"]:
        if last:
            stage_range[last][1] = frame_at(e["t"])
        stage_range[e["stage"]] = [frame_at(e["t"]), None]
        last = e["stage"]
stage_range[last][1] = frame_at(end["t"] + 1.0)

poses, plans, scans = [], [], []
for line in open(f"{OUT}/slam/slam.jsonl"):
    e = json.loads(line)
    {"pose": poses, "plan": plans, "scan": scans}[e["kind"]].append(e)
pose_t, plan_t, scan_t = ([e["t"] for e in k] for k in (poses, plans, scans))
grids = np.load(f"{OUT}/slam/grids.npz")
occ, cost = grids["map"], grids["cost"]
ox, oy, res = (float(v) for v in grids["map_info"])
with open(os.path.join(PROJECT, "assets", "hub", "places.json")) as f:
    PLACES = json.load(f)["places"]
HOME = PLACES["home"]  # the map began at the home pad: map = scene - home

# ---- the map picture: free / unknown / walls, and the costmap's inflation band as a coloured fringe
ys, xs = np.where(occ != -1)
cx0, cx1 = max(0, xs.min() - 4), min(occ.shape[1], xs.max() + 5)
cy0, cy1 = max(0, ys.min() - 4), min(occ.shape[0], ys.max() + 5)
SC = MAP_W / (cx1 - cx0)
MAP_H = round((cy1 - cy0) * SC)
rgb = np.full(occ.shape + (3,), (14, 17, 22), np.float32)
rgb[occ == 0] = (30, 37, 48)
c = np.clip(cost.astype(np.float32), 0, 99) / 99.0
band = (cost > 0) & (occ != 100)
colour = np.array((70, 90, 200.0)) + (np.array((205, 70, 175.0)) - np.array((70, 90, 200.0))) * c[..., None]
alpha = (0.2 + 0.5 * c)[..., None]
rgb[band] = (rgb * (1 - alpha) + colour * alpha)[band]
rgb[occ == 100] = (236, 240, 246)
crop = rgb[cy0:cy1, cx0:cx1][::-1].astype(np.uint8)
MAP_BASE = Image.fromarray(crop).resize((crop.shape[1] * 4, crop.shape[0] * 4), Image.NEAREST).resize((MAP_W, MAP_H), Image.LANCZOS).convert("RGBA")
ROUND = Image.new("L", (MAP_W, MAP_H), 0)
ImageDraw.Draw(ROUND).rounded_rectangle((0, 0, MAP_W - 1, MAP_H - 1), 22, fill=255)
K = 2  # the drawing over the map is made at this scale and shrunk, for smooth lines


def to_px(x, y):
    """Map frame [m] -> pixels of the (K times enlarged) map panel."""
    return ((x - ox) / res - cx0) * SC * K, (cy1 - (y - oy) / res) * SC * K


def wav_seconds(name):
    with wave.open(os.path.join(VOICE, name)) as w:
        return w.getnframes() / w.getframerate()


# ---- timeline: which source frame, subtitle and sound go where
LEAD, GAP = 0.25, 0.35
timeline, cues, sounds, t = [], [], [], 0.0
for part in S["parts"]:
    a, b = stage_range[part["stage"]]
    start, at = t, t + LEAD
    for name in part["lines"]:
        line = S["lines"][name]
        seconds = wav_seconds(line["wav"])
        sounds.append((at, line["wav"]))
        spoken = [ch[-1].replace("*", "") for ch in line["chunks"]]
        u = at
        for i, ch in enumerate(line["chunks"]):
            du = seconds * len(spoken[i]) / sum(map(len, spoken))
            cues.append(dict(t0=u, t1=u + du + (0.3 if i == len(spoken) - 1 else 0), text=ch[0], size=line.get("size", 54), line=name, i=i))
            u += du
        at += seconds + GAP
    narration, have = at - GAP + part.get("tail", 0.4) - start, (b - a) / FPS
    seconds, speed = (narration, have / narration) if part.get("fit", True) else (max(narration, have), 1.0)
    count = round(seconds * FPS)
    timeline += [(a + min(b - a - 1, int(k * speed)), part["stage"], speed) for k in range(count)]
    t = start + count / FPS
    print(f"{part['stage']:9s} footage {have:5.1f} s -> {seconds:5.1f} s  x{speed:.2f}")
STATS_T = next(cu["t0"] for cu in cues if cu["line"] == S["stats"]["line"] and cu["i"] == S["stats"]["chunk"])
N = len(timeline)


def parse(text):
    """'plain *highlighted* plain' -> words, each a list of [text, highlighted] runs."""
    words, cur, hi = [], [], False
    for ch in text:
        if ch == "*":
            hi = not hi
        elif ch == " ":
            if cur:
                words.append(cur)
            cur = []
        elif cur and cur[-1][1] == hi:
            cur[-1][0] += ch
        else:
            cur.append([ch, hi])
    return words + ([cur] if cur else [])


def subtitle(d, text, size):
    f = font(size, "ExtraBold")
    space, lines, cur, width = d.textlength(" ", font=f), [], [], 0.0
    for word in parse(text):
        w = sum(d.textlength(run, font=f) for run, _ in word)
        if cur and width + space + w > W - 90:
            lines.append((cur, width))
            cur, width = [], 0.0
        width += (space if cur else 0) + w
        cur.append(word)
    lines.append((cur, width))
    step = round(size * 1.24)
    y = SUB_Y + (SUB_H - step * len(lines)) // 2
    for words, width in lines:
        x = (W - width) / 2
        for word in words:
            for run, hi in word:
                d.text((x, y), run, font=f, fill=YELLOW if hi else (255, 255, 255))
                x += d.textlength(run, font=f)
            x += space
        y += step


def pill(d, xy, text, size=28, fill=(12, 15, 20, 220), colour=(255, 255, 255), right=False, weight="Bold"):
    f = font(size, weight)
    w, pad = d.textlength(text, font=f), round(size * 0.45)
    x = xy[0] - w - 2 * pad if right else xy[0]
    d.rounded_rectangle((x, xy[1], x + w + 2 * pad, xy[1] + size + 2 * pad - 4), (size + 2 * pad) // 2, fill=fill)
    d.text((x + pad, xy[1] + pad - 5), text, font=f, fill=colour)


def map_panel(wall, stage):
    layer = Image.new("RGBA", (MAP_W * K, MAP_H * K), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    i = max(0, bisect.bisect_right(pose_t, wall) - 1)
    p = poses[i]
    walked = [to_px(q["x"], q["y"]) for q in poses[bisect.bisect_left(pose_t, order["t"]):i + 1:2]]
    if len(walked) > 1:
        d.line(walked, fill=(255, 255, 255, 70), width=3 * K, joint="curve")
    j = bisect.bisect_right(plan_t, wall) - 1
    if stage in ("to_shop", "to_room", "to_home") and j >= 0 and wall - plan_t[j] < 4.0 and len(plans[j]["pts"]) > 1:
        path = [to_px(x, y) for x, y in plans[j]["pts"]]
        d.line(path, fill=GREEN + (70,), width=10 * K, joint="curve")
        d.line(path, fill=GREEN + (255,), width=4 * K, joint="curve")
    j = bisect.bisect_right(scan_t, wall) - 1
    if j >= 0:
        q, r = poses[max(0, bisect.bisect_right(pose_t, scans[j]["t"]) - 1)], 2.4 * K
        for rng, ang in zip(scans[j]["r"], scans[j]["a"]):
            u, v = to_px(q["x"] + rng * math.cos(q["yaw"] + ang), q["y"] + rng * math.sin(q["yaw"] + ang))
            d.ellipse((u - r, v - r, u + r, v + r), fill=SCAN + (235,))
    f = font(23 * K, "Bold")
    for name, key, col in (("shop_pickup", "shop_pickup", (34, 197, 94)), (order["room"], "room", (242, 191, 38)), ("home", "home", (242, 140, 26))):
        u, v = to_px(PLACES[name]["x"] - HOME["x"], PLACES[name]["y"] - HOME["y"])
        d.ellipse((u - 9 * K, v - 9 * K, u + 9 * K, v + 9 * K), fill=col + (255,), outline=(255, 255, 255, 255), width=2 * K)
        text = tr(S["places"][key])
        tx = u + 15 * K if u + 15 * K + d.textlength(text, font=f) < MAP_W * K - 10 else u - 15 * K - d.textlength(text, font=f)
        d.text((tx, v - 15 * K), text, font=f, fill=(255, 255, 255, 255), stroke_width=3 * K, stroke_fill=(12, 15, 20, 230))
    u, v = to_px(p["x"], p["y"])
    co, si = math.cos(p["yaw"]), math.sin(p["yaw"])
    arrow = [(u + (dx * co - dy * si) * K, v - (dx * si + dy * co) * K) for dx, dy in ((22, 0), (-14, 13), (-7, 0), (-14, -13))]
    d.polygon(arrow, fill=(255, 255, 255, 255), outline=(12, 15, 20, 255), width=K)
    out = MAP_BASE.copy()
    out.alpha_composite(layer.resize((MAP_W, MAP_H), Image.LANCZOS))
    return out.convert("RGB")


def render(n):
    src, stage, speed = timeline[n]
    t = n / FPS
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle((0, 0, W * (n + 1) / N, 7), fill=GREEN)
    d.text((40, 52), S["brand"], font=font(48, "ExtraBold"), fill=(255, 255, 255))
    d.text((40, 112), S["brand_sub"], font=font(27, "Medium"), fill=DIM)
    pill(d, (W - 40, 62), tr(S["order"]), size=28, fill=(30, 37, 48, 255), right=True)
    im.paste(Image.open(f"{OUT}/rec/{frames[src]}").convert("RGB").resize((W, CAM_H), Image.LANCZOS), (0, CAM_Y))
    pill(d, (24, CAM_Y + 22), tr(S["stages"][stage]), size=30)
    if speed >= 1.2:
        pill(d, (W - 24, CAM_Y + 22), f"×{speed:.1f}", size=30, fill=GREEN + (240,), colour=(6, 33, 15), right=True, weight="ExtraBold")
    cue = next((cu for cu in cues if cu["t0"] <= t < cu["t1"]), None)
    if cue:
        subtitle(d, cue["text"], cue["size"])
    d.text((MAP_X, MAP_Y - 50), S["map_title"], font=font(30, "ExtraBold"), fill=(255, 255, 255))
    d.text((MAP_X + d.textlength(S["map_title"] + "  ", font=font(30, "ExtraBold")), MAP_Y - 47), S["map_sub"], font=font(27, "Medium"), fill=DIM)
    im.paste(map_panel(saved[src], stage), (MAP_X, MAP_Y), ROUND)
    x, y, f = MAP_X + 6, MAP_Y + MAP_H + 24, font(27, "Medium")
    for key, col in (("scan", SCAN), ("plan", GREEN), ("band", (150, 70, 170))):
        if key == "plan":
            d.rounded_rectangle((x, y + 13, x + 44, y + 21), 4, fill=col)
        elif key == "band":
            d.rounded_rectangle((x, y + 4, x + 44, y + 30), 6, fill=col)
        else:
            for k in range(4):
                d.ellipse((x + k * 12, y + 12, x + k * 12 + 8, y + 20), fill=col)
        d.text((x + 56, y), S["legend"][key], font=f, fill=(215, 221, 229))
        x += 56 + d.textlength(S["legend"][key], font=f) + 46
    if t >= STATS_T:
        y0 = CAM_Y + 84  # above the robot, which walks in the lower half of the picture
        d.rounded_rectangle((40, y0, W - 40, y0 + 232), 26, fill=(12, 15, 20, 232))
        for k, (big, small) in enumerate(S["stats"]["items"]):
            cx = 40 + (W - 80) * (2 * k + 1) / 4
            d.text((cx, y0 + 22), big, font=font(88, "ExtraBold"), fill=GREEN, anchor="ma")
            d.text((cx, y0 + 124), small, font=font(28, "Medium"), fill=(215, 221, 229), anchor="ma")
        d.text((W / 2, y0 + 182), S["stats"]["note"], font=font(24, "Medium"), fill=DIM, anchor="ma")
    im.save(f"{OUT}/vert/f_{n:05d}.jpg", quality=92)


if __name__ == "__main__":
    os.makedirs(f"{OUT}/vert", exist_ok=True)
    for f in os.listdir(f"{OUT}/vert"):
        os.remove(f"{OUT}/vert/{f}")
    if len(sys.argv) > 4:  # only these frames (seconds), for a look before the full run
        for sec in sys.argv[4:]:
            render(min(N - 1, int(float(sec) * FPS)))
        sys.exit(0)
    with Pool(10) as pool:
        pool.map(render, range(N), chunksize=8)
    rate = 24000
    track = np.zeros(int((N / FPS + 0.2) * rate), np.int32)
    for t0, name in sounds:
        with wave.open(os.path.join(VOICE, name)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (rate, 1, 2), name
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        track[int(t0 * rate):int(t0 * rate) + len(x)] += x[:len(track) - int(t0 * rate)]
    with wave.open(f"{OUT}/vert/voice.wav", "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.clip(track, -32768, 32767).astype(np.int16).tobytes())
    os.makedirs(os.path.dirname(VIDEO), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{OUT}/vert/f_%05d.jpg", "-i", f"{OUT}/vert/voice.wav",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-movflags", "+faststart", VIDEO], check=True)
    print(f"{VIDEO}: {N / FPS:.1f} s, {os.path.getsize(VIDEO) / 1e6:.1f} MB")
