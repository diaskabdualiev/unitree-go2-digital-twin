"""Build reel v4 "Unitree Go2 Rescue": goal -> comparison -> training -> result, in English and in Russian.

Asked by Dias on 2026-12-09 after reel v3: "make it better, simply", "add a shot where a thousand or many dogs try
to walk this course, as it was trained", "as at first: goal, comparison, result". What differs from reel v3
(video/build_reel_plain.py; its drawing helpers, clips and timings are used here):
  - four parts, each named in the small first line of its text: Goal (the photos and the same views in
    simulation), Comparison (what the robot sees, A-D, then the four side by side), Training (new), Result (the walk
    of the whole corridor and the numbers);
  - the training part: 1024 robots on 64 copies of the corridor (go2_lab/corridor_crowd.py, video/render_crowd_all.sh;
    rendered larger than the reel, a part of the frame is shown) with the policy of iteration 0, of iteration 4300
    (the end of the random terrain = the start of the fine-tuning on the corridor) and of iteration 8398 (the final
    one), actions sampled as in training, sped up 2x. Training itself ran 4096 robots, all on one corridor; the
    text gives both numbers;
  - less text: the question is not repeated on every option, the last card is five statements instead of eight;
  - shorter option clips, so that the reel with the new part stays under 60 s.
The numbers are those of reel v3: height map + training on this corridor 29 of 30 runs (2026-12-06), the blind policy
after the same training 30 of 30 (2026-12-07). The falling robot of clip A is the under-trained blind policy of
2026-12-02.

    python3 -I video/build_reel_v4.py [en ru]
"""

import os
import subprocess
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_reel_plain as v3  # noqa: E402
from build_reel_plain import (A_FELL, B_COURSES, B_FINISH, C_SS, D_SS, ENC, FPS, H, HOOK_SS, INSET_W, INSET_Y, M, TOP_Y, W,  # noqa: E402
                              block, canvas, dim, ff, scrim_top)

OPTION_S = 3.8  # length of every option clip (4.5 in v3)
CROWD = (("crowd_0.mp4", 0, 1.5, 0.944), ("crowd_4300.mp4", 4300, 1.5, 0.964), ("crowd_8398.mp4", 8398, 1.2, 0.93))
#        clip, iteration of its policy, zoom (1 = the whole rendered frame), bottom edge of the shown part (1 = bottom of the frame)
CROWD_SS, CROWD_D, CROWD_SPEED = 1.0, 2.2, 2.0  # skip the settling after the start; length in the reel; speed-up
LAST = 8398  # iteration of the final policy

TEXT = {
    "en": {
        "hook": "Can you solve this\nUnitree Go2 Rescue\ntask?",
        "goal": ("Goal", ["Walk three courses in a row", "On its own, no operator"], "the real course", "the same course in simulation"),
        "compare": "Comparison: what does the robot see?",
        "A": ("Nothing: it walks blind", "joint angles + IMU only"),
        "B": ("A height map", "187 heights around the feet"),
        "C": ("Lidar", "the Go2's own lidar looks at the floor"),
        "D": ("Depth camera + detector", "what is ahead, and how far"),
        "D_note": "boxes: from the simulator's geometry · QR codes: read by OpenCV",
        "pick": "Which one would you pick?",
        "train": ("Training", "4096 robots at once", "1024 in the shot · iteration {i} of {n} · 2×"),
        "result": ("Result", "B. Height map + training"),
        "stages": ["1/3 pallets · no operator · 2×", "2/3 K-rails · no operator · 2×",
                   "3/3 tiles · no operator · 2×", "finish in {t} s · no operator"],
        "end": [("Result", 40, False, 26),
                ("29 of 30 runs", 76, True, 2), ("height map + training on this course", 42, False, 44),
                ("30 of 30 runs", 76, True, 2), ("blind, after the same training", 42, False, 54),
                ("Simulation only so far", 36, False, 2), ("Unitree Go2 · Isaac Lab · PPO", 36, False, 64),
                ("Which one would you pick?", 56, True, 0)],
        "dec": ".",
    },
    "ru": {
        "hook": "Сможешь решить\nзадачу\nUnitree Go2 Rescue?",
        "goal": ("Цель", ["Пройти три трассы подряд", "Сам, без оператора"], "настоящая трасса", "та же трасса в симуляции"),
        "compare": "Сравнение: что видит робот?",
        "A": ("Ничего: идёт вслепую", "только углы суставов и IMU"),
        "B": ("Карта высот", "187 высот вокруг ног"),
        "C": ("Лидар", "родной лидар Go2 смотрит на пол"),
        "D": ("Камера глубины + детектор", "что впереди и как далеко"),
        "D_note": "рамки: из геометрии симулятора · QR-коды читает OpenCV",
        "pick": "Что выберешь?",
        "train": ("Обучение", "4096 роботов одновременно", "в кадре 1024 · итерация {i} из {n} · ×2"),
        "result": ("Итог", "B. Карта высот + обучение"),
        "stages": ["1/3 поддоны · без оператора · ×2", "2/3 K-rails · без оператора · ×2",
                   "3/3 плиты · без оператора · ×2", "финиш за {t} с · без оператора"],
        "end": [("Итог", 40, False, 26),
                ("29 из 30 заездов", 76, True, 2), ("карта высот + обучение на этой трассе", 42, False, 44),
                ("30 из 30 заездов", 76, True, 2), ("вслепую, после той же тренировки", 42, False, 54),
                ("Пока только симуляция", 36, False, 2), ("Unitree Go2 · Isaac Lab · PPO", 36, False, 64),
                ("Что выберешь?", 56, True, 0)],
        "dec": ",",
    },
}
L, T = None, None  # texts and the temporary folder of the language being built


def save(img, name):
    path = os.path.join(T, name)
    img.save(path)
    return path


def titled(part, title, sub=None, note=None, scrim=True):
    """Overlay with the text of a part: its name (small), the statement (bold), one or two smaller lines."""
    ov = canvas()
    if scrim:
        scrim_top(ov)
    lines = [(part, 40, False, 12), (title, 64, True, 8)]
    if sub:
        lines.append((sub, 42, False, 8))
    if note:
        lines.append((note, 30, False, 0))
    return ov, block(ov, lines, TOP_Y)


def still(inp):
    return ["-loop", 1, "-framerate", FPS, "-t", inp[1], "-i", inp[0]]


# ------------------------------------------------------------------ segments
def seg_goal(i, photo, sim_clip, zoom=1.0, d_photo=1.4, d_fade=0.4, d_sim=1.4):
    d = d_photo + d_fade + d_sim
    part, titles, real, sim_tag = L["goal"]
    sim = os.path.join(T, f"sim_{i}.png")
    ff("-ss", 0.3, "-i", os.path.join(M, sim_clip), "-frames:v", 1, sim)
    ovs = [save(titled(part, titles[i], tag)[0], f"ov_goal_{i}_{k}.png") for k, tag in enumerate((real, sim_tag))]
    out = os.path.join(T, f"s1_{i}.mp4")
    mid = d_photo + d_fade / 2
    # zoom > 1: keep the left and the bottom of both pictures (what is cut is the far end and the right edge)
    zw, zh = 2 * round(W * zoom / 2), 2 * round(H * zoom / 2)
    fit = f"scale={zw}:{zh},crop={W}:{H}:0:{zh - H},format=yuv420p,setsar=1"
    ff(*still((os.path.join(M, "photos", photo), d)), *still((sim, d)), *still((ovs[0], d)), *still((ovs[1], d)),
       "-filter_complex",
       f"[0:v]{fit}[a];[1:v]{fit}[b];"
       f"[a][b]xfade=transition=fade:duration={d_fade}:offset={d_photo}[x];"
       f"[x][2:v]overlay=enable='lt(t,{mid})'[y];[y][3:v]overlay=enable='gte(t,{mid})'[v]",
       "-map", "[v]", "-t", d, *ENC, out)
    return out


def seg_option(letter, clip, ss, inset=False):
    """inset: the clip is not a full frame; it goes below the text on black."""
    title, sub = L[letter]
    ov, bottom = titled(L["compare"], f"{letter}. {title}", sub, L["D_note"] if inset else None, scrim=not inset)
    if inset and bottom > INSET_Y:
        raise SystemExit("the text of the inset option runs into the clip")
    out = os.path.join(T, f"s2_{letter}.mp4")
    fit = (f"[0:v]fps={FPS},scale={INSET_W}:-2,pad={W}:{H}:{(W - INSET_W) // 2}:{INSET_Y}:color=black[bg]" if inset
           else f"[0:v]fps={FPS},scale={W}:{H}[bg]")
    ff("-ss", ss, "-t", OPTION_S, "-i", os.path.join(M, clip), *still((save(ov, f"ov_opt_{letter}.png"), OPTION_S)),
       "-filter_complex", f"{fit};[bg][1:v]overlay=0:0[v]", "-map", "[v]", "-t", OPTION_S, *ENC, out)
    return out


def seg_crowd(k):
    clip, iteration, zoom, low = CROWD[k]
    src = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", os.path.join(M, clip)], capture_output=True, text=True).stdout.strip()
    sw, sh = (int(v) for v in src.split(","))
    cw = 2 * round(sw / zoom / 2)
    ch = 2 * round(cw * H / W / 2)
    bottom = round(low * sh)
    if cw < W or bottom - ch < 0:
        raise SystemExit(f"{clip}: the part {cw}x{ch} ending at {bottom} does not fit {sw}x{sh} or is smaller than the reel frame")
    part, title, sub = L["train"]
    ov, _ = titled(part, title, sub.format(i=iteration, n=LAST))
    out = os.path.join(T, f"s35_{k}.mp4")
    ff("-ss", CROWD_SS, "-t", CROWD_D * CROWD_SPEED, "-i", os.path.join(M, clip), *still((save(ov, f"ov_crowd_{k}.png"), CROWD_D)),
       "-filter_complex",
       f"[0:v]setpts=PTS/{CROWD_SPEED},fps={FPS},crop={cw}:{ch}:{(sw - cw) // 2}:{bottom - ch},scale={W}:{H}:flags=lanczos[bg];"
       f"[bg][1:v]overlay=0:0[v]", "-map", "[v]", "-t", CROWD_D, *ENC, out)
    return out


def seg_answer(speed=2.0):
    marks = [0.0, B_COURSES[0] / speed, B_COURSES[1] / speed, B_FINISH / speed, 1e6]
    finish = f"{B_FINISH:.1f}".replace(".", L["dec"])
    part, title = L["result"]
    d = (B_FINISH + 1.6) / speed
    ovs = [save(titled(part, title, L["stages"][stage].format(t=finish))[0], f"ov_ans_{stage}.png") for stage in range(4)]
    chain, last = [f"[0:v]setpts=PTS/{speed},fps={FPS},scale={W}:{H}[b0]"], "b0"
    for k in range(4):  # 0..2: this course is being walked, 3: finished
        chain.append(f"[{last}][{k + 1}:v]overlay=enable='between(t,{marks[k]:.2f},{marks[k + 1]:.2f})'[b{k + 1}]")
        last = f"b{k + 1}"
    out = os.path.join(T, "s4.mp4")
    args = ["-i", os.path.join(M, "B_full_0.mp4")]
    for p in ovs:
        args += still((p, d + 1))
    ff(*args, "-filter_complex", ";".join(chain), "-map", f"[{last}]", "-t", d, *ENC, out)
    return out


def seg_end(d=5.0):
    frame = os.path.join(T, "end_frame.png")
    ff("-ss", B_FINISH + 1.0, "-i", os.path.join(M, "B_full_0.mp4"), "-frames:v", 1, frame)
    card = Image.open(frame).convert("RGBA").resize((W, H))
    dim(card, 150)
    block(card, L["end"], (H - block(card, L["end"], 0, measure=True)) // 2 - 40)
    out = os.path.join(T, "s5.mp4")
    ff(*still((save(card.convert("RGB"), "card.png"), d)), "-vf", "fade=t=in:st=0:d=0.3,format=yuv420p", *ENC, out)
    return out


def build(lang):
    global L, T
    L, T = TEXT[lang], os.path.join(M, f"tmp_reel_v4_{lang}")
    os.makedirs(T, exist_ok=True)
    v3.L, v3.T = L, T  # the cover and the four-clip grid are v3's, with these texts
    out = os.path.join(M, f"reel_v4_{lang}.mp4")
    a_ss = max(0.0, A_FELL - 2.9)
    parts = [
        v3.seg_hook(d=2.8),
        seg_goal(0, "krails.jpg", "S_krails_0.mp4", zoom=1.32),
        seg_goal(1, "pallets.jpg", "S_pallets_0.mp4"),
        seg_option("A", "A_blind_0.mp4", a_ss),
        seg_option("B", "B_full_0.mp4", 3.0),
        seg_option("C", "C_lidar_0.mp4", C_SS),
        seg_option("D", "D_cam.mp4", D_SS, inset=True),
        v3.seg_pick({"A": ("A_blind_0.mp4", a_ss + 0.8, False), "B": ("B_full_0.mp4", 4.0, False),
                     "C": ("C_lidar_0.mp4", C_SS + 0.5, False), "D": ("D_cam.mp4", D_SS + 0.5, True)}, d=2.6),
        *[seg_crowd(k) for k in range(len(CROWD))],
        seg_answer(),
        seg_end(),
    ]
    lst = os.path.join(T, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    ff("-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", "-movflags", "+faststart", out)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out],
                         capture_output=True, text=True).stdout.strip()
    print(f"{out}: {float(dur):.1f} s, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    for lang in sys.argv[1:] or ["en", "ru"]:
        build(lang)
