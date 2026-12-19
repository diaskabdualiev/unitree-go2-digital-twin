"""Build reel v3 "Unitree Go2 Rescue" with plain text, in English and in Russian, from the rendered clips.

The clips, their order and the timings are those of video/build_reel.py (reel_v2). What differs (asked by Dias,
2026-12-09: "text the way Instagram puts it", "a reel, text in Russian and in English"):
  - text as if typed in Instagram: one sans font (Roboto, video/fonts), white, centred, soft shadow, a faint dark
    gradient at the top of the frame for contrast; no bands, badges, rounded chips or formulas;
  - two files: media/go2-arena/reel_v3_en.mp4 and reel_v3_ru.mp4, 1080x1920, 30 fps, no sound;
  - the K-rails photo is zoomed 1.32 keeping its left and bottom, so the event banner and the people at the far
    end are out of the frame (reel_v2 hid them under a title band); the event is still not named anywhere;
  - the ending states what was measured: height map + training on this corridor 29 of 30 runs (2026-12-06), and
    the blind policy after the same training 30 of 30 (2026-12-07, IsaacLab/logs/train_logs/blind_baseline.txt).
    reel_v2's last card said "blind policy 0/10", which compared an under-trained blind policy with a trained one.
    The falling robot in clip A is that under-trained blind policy of 2026-12-02.

    python3 -I video/build_reel_plain.py [en ru]
"""

import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "media", "go2-arena")
BOLD, MED = (os.path.join(ROOT, "video", "fonts", f) for f in ("Roboto-Bold.ttf", "Roboto-Medium.ttf"))
W, H, FPS = 1080, 1920, 30
ENC = ["-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-an", "-threads", "6"]

# --- timings of the source clips [s]
A_FELL = float(os.environ.get("A_FELL", "11.4"))  # the blind robot falls in A_blind_0.mp4 (seed 7, video/render_all.sh)
B_FINISH = float(os.environ.get("B_FINISH", "36.5"))  # the height-map robot finishes in B_full_0.mp4 (render log)
B_COURSES = (10.4 * B_FINISH / 36.9, 23.2 * B_FINISH / 36.9)  # left the pallets, left the K-rails (measured on a 36.9 s run)
OPTION_S = 4.5  # length of every option clip
HOOK_SS = 12.0  # cover: the height-map robot in the K-rails, from this second of B_full_0.mp4
C_SS, D_SS = float(os.environ.get("C_SS", "2.5")), float(os.environ.get("D_SS", "0.3"))
TOP_Y = 250  # top of the text block: below the Reels header, inside the 3:4 crop of the profile grid
INSET_W, INSET_Y = 994, 520  # the head-camera clip (1080x1312) is not a full frame: its width and top in the frame

TEXT = {
    "en": {
        "hook": "Can you solve this\nUnitree Go2 Rescue\ntask?",
        "real": [("Three obstacle courses", "the real course", "the same course in simulation"),
                 ("One robot dog, on its own", "the real course", "the same course in simulation")],
        "question": "What should the robot's policy see?",
        "A": ("Nothing: walk blind", "joint angles + IMU only"),
        "B": ("A height map", "187 heights around the feet"),
        "C": ("Lidar, then a height map", "the Go2's own lidar looks at the floor"),
        "D": ("Depth camera + detector", "what is ahead, and how far"),
        "D_note": "boxes: from the simulator's geometry · QR codes: read by OpenCV",
        "pick": "Which one would you pick?",
        "answer": "B. Height map +\nreinforcement learning",
        "stages": ["1/3 pallets · no operator · 2× speed", "2/3 K-rails · no operator · 2× speed",
                   "3/3 tiles · no operator · 2× speed", "finish in {t} s · no operator"],
        "end": [("Whole course,\nno operator", 72, True, 46),
                ("Height map + training on this course", 44, False, 4), ("29 of 30 runs", 68, True, 40),
                ("Plot twist: blind policy, same training", 44, False, 4), ("30 of 30 runs", 68, True, 46),
                ("Simulation only (so far)", 38, False, 2), ("Unitree Go2 · Isaac Lab · PPO", 38, False, 60),
                ("Which one would you pick?", 54, True, 0)],
        "dec": ".",
    },
    "ru": {
        "hook": "Сможешь решить\nзадачу\nUnitree Go2 Rescue?",
        "real": [("Три трассы с препятствиями", "настоящая трасса", "та же трасса в симуляции"),
                 ("Один робот-пёс, без оператора", "настоящая трасса", "та же трасса в симуляции")],
        "question": "Что должна видеть политика робота?",
        "A": ("Ничего: идёт вслепую", "только углы суставов и IMU"),
        "B": ("Карта высот", "187 высот вокруг ног"),
        "C": ("Лидар и карта высот по нему", "родной лидар Go2 смотрит на пол"),
        "D": ("Камера глубины + детектор", "что впереди и как далеко"),
        "D_note": "рамки: из геометрии симулятора · QR-коды читает OpenCV",
        "pick": "Что выберешь?",
        "answer": "B. Карта высот +\nобучение с подкреплением",
        "stages": ["1/3 поддоны · без оператора · ускорено ×2", "2/3 K-rails · без оператора · ускорено ×2",
                   "3/3 плиты · без оператора · ускорено ×2", "финиш за {t} с · без оператора"],
        "end": [("Вся трасса,\nбез оператора", 72, True, 46),
                ("Карта высот + обучение на этой трассе", 44, False, 4), ("29 из 30 заездов", 68, True, 40),
                ("Но: слепая политика, та же тренировка", 44, False, 4), ("30 из 30 заездов", 68, True, 46),
                ("Пока только симуляция", 38, False, 2), ("Unitree Go2 · Isaac Lab · PPO", 38, False, 60),
                ("Что выберешь?", 54, True, 0)],
        "dec": ",",
    },
}
L, T = None, None  # texts and the temporary folder of the language being built


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *[str(a) for a in args]], check=True)


def canvas():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def save(img, name):
    path = os.path.join(T, name)
    img.save(path)
    return path


def still(clip, t, name):
    path = os.path.join(T, name)
    ff("-ss", t, "-i", os.path.join(M, clip), "-frames:v", 1, path)
    return path


def scrim_top(img, h=760, a0=125):
    """Faint dark gradient from the top edge, so that white text reads on the light wall of the hall."""
    col = Image.new("L", (1, h))
    col.putdata([round(a0 * (1 - i / h) ** 1.4) for i in range(h)])
    layer = Image.new("RGBA", (W, h), (0, 0, 0, 0))
    layer.putalpha(col.resize((W, h)))
    img.alpha_composite(layer, (0, 0))


def dim(img, alpha):
    img.alpha_composite(Image.new("RGBA", img.size, (0, 0, 0, alpha)))


def block(img, lines, y, xc=W // 2, measure=False):
    """White centred lines with a soft shadow. lines: (text, size, bold, gap below). Returns the y below the block."""
    shadow, text = Image.new("RGBA", img.size, (0, 0, 0, 0)), Image.new("RGBA", img.size, (0, 0, 0, 0))
    ds, dt = ImageDraw.Draw(shadow), ImageDraw.Draw(text)
    for string, size, bold, gap in lines:
        f = ImageFont.truetype(BOLD if bold else MED, size)
        for line in string.split("\n"):
            w = dt.textlength(line, font=f)
            if w > img.size[0] - 60:
                raise SystemExit(f"text too wide ({w:.0f} px at {size}): {line}")
            ds.text((xc - w / 2, y + 3), line, font=f, fill=(0, 0, 0, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
            dt.text((xc - w / 2, y), line, font=f, fill=(255, 255, 255, 255))
            y += round(size * 1.22)
        y += gap
    if not measure:
        shadow = shadow.filter(ImageFilter.GaussianBlur(7))
        shadow.putalpha(shadow.getchannel("A").point(lambda v: min(255, int(v * 1.5))))
        img.alpha_composite(shadow)
        img.alpha_composite(text)
    return y


# ------------------------------------------------------------------ segments
def seg_hook(d=3.2):
    ov = canvas()
    dim(ov, 105)
    lines = [(L["hook"], 88, True, 0)]
    block(ov, lines, (H - block(ov, lines, 0, measure=True)) // 2 - 120)
    out = os.path.join(T, "s0.mp4")
    ff("-ss", HOOK_SS, "-t", d, "-i", os.path.join(M, "B_full_0.mp4"),
       "-loop", 1, "-framerate", FPS, "-t", d, "-i", save(ov, "ov_hook.png"), "-filter_complex",
       f"[0:v]fps={FPS},scale={W}:{H}[bg];[bg][1:v]overlay=0:0,fade=t=in:st=0:d=0.35[v]",
       "-map", "[v]", "-t", d, *ENC, out)
    return out


def seg_real(i, photo, sim_clip, zoom=1.0, d_photo=1.5, d_fade=0.5, d_sim=1.5):
    d = d_photo + d_fade + d_sim
    line, real, sim_tag = L["real"][i]
    sim = still(sim_clip, 0.3, f"sim_{i}.png")
    ovs = []
    for k, tag in enumerate((real, sim_tag)):
        ov = canvas()
        scrim_top(ov)
        block(ov, [(line, 64, True, 10), (tag, 44, False, 0)], TOP_Y)
        ovs.append(save(ov, f"ov_real_{i}_{k}.png"))
    out = os.path.join(T, f"s1_{i}.mp4")
    mid = d_photo + d_fade / 2
    # zoom > 1: keep the left and the bottom of both pictures (what is cut is the far end and the right edge)
    zw, zh = 2 * round(W * zoom / 2), 2 * round(H * zoom / 2)
    fit = f"scale={zw}:{zh},crop={W}:{H}:0:{zh - H},format=yuv420p,setsar=1"
    ff("-loop", 1, "-framerate", FPS, "-t", d, "-i", os.path.join(M, "photos", photo),
       "-loop", 1, "-framerate", FPS, "-t", d, "-i", sim,
       "-loop", 1, "-framerate", FPS, "-t", d, "-i", ovs[0], "-loop", 1, "-framerate", FPS, "-t", d, "-i", ovs[1],
       "-filter_complex",
       f"[0:v]{fit}[a];[1:v]{fit}[b];"
       f"[a][b]xfade=transition=fade:duration={d_fade}:offset={d_photo}[x];"
       f"[x][2:v]overlay=enable='lt(t,{mid})'[y];[y][3:v]overlay=enable='gte(t,{mid})'[v]",
       "-map", "[v]", "-t", d, *ENC, out)
    return out


def seg_option(letter, clip, ss, inset=False):
    """inset: the clip is not a full frame; it goes below the text on black."""
    title, sub = L[letter]
    ov = canvas()
    lines = [(L["question"], 38, False, 14), (f"{letter}. {title}", 64, True, 8), (sub, 44, False, 8)]
    if inset:
        lines.append((L["D_note"], 30, False, 0))
    else:
        scrim_top(ov)
    if block(ov, lines, TOP_Y) > INSET_Y and inset:
        raise SystemExit("the text of the inset option runs into the clip")
    out = os.path.join(T, f"s2_{letter}.mp4")
    fit = (f"[0:v]fps={FPS},scale={INSET_W}:-2,pad={W}:{H}:{(W - INSET_W) // 2}:{INSET_Y}:color=black[bg]" if inset
           else f"[0:v]fps={FPS},scale={W}:{H}[bg]")
    ff("-ss", ss, "-t", OPTION_S, "-i", os.path.join(M, clip), "-loop", 1, "-framerate", FPS, "-t", OPTION_S,
       "-i", save(ov, f"ov_opt_{letter}.png"), "-filter_complex", f"{fit};[bg][1:v]overlay=0:0[v]",
       "-map", "[v]", "-t", OPTION_S, *ENC, out)
    return out


def seg_pick(clips, d=3.2):
    cw, ch, gap, y0 = 428, 760, 20, 340
    x0 = (W - 2 * cw - gap) // 2
    pos = {"A": (x0, y0), "B": (x0 + cw + gap, y0), "C": (x0, y0 + ch + gap), "D": (x0 + cw + gap, y0 + ch + gap)}
    ov = canvas()
    block(ov, [(L["pick"], 64, True, 0)], 226)
    for letter, (x, y) in pos.items():
        block(ov, [(letter, 64, True, 0)], y + 14, xc=x + 46)
    inputs, filters = [], [f"color=c=black:s={W}x{H}:r={FPS}:d={d}[bg0]"]
    for k, letter in enumerate("ABCD"):
        clip, ss, inset = clips[letter]
        inputs += ["-ss", ss, "-t", d, "-i", os.path.join(M, clip)]
        scale = (f"scale={cw}:-2,pad={cw}:{ch}:0:(oh-ih)/2:color=black" if inset else f"scale={cw}:{ch}")
        filters.append(f"[{k}:v]fps={FPS},{scale}[c{k}]")
        filters.append(f"[bg{k}][c{k}]overlay={pos[letter][0]}:{pos[letter][1]}[bg{k + 1}]")
    filters.append("[bg4][4:v]overlay=0:0[v]")
    out = os.path.join(T, "s3.mp4")
    ff(*inputs, "-loop", 1, "-framerate", FPS, "-t", d, "-i", save(ov, "ov_pick.png"), "-filter_complex", ";".join(filters),
       "-map", "[v]", "-t", d, *ENC, out)
    return out


def seg_answer(speed=2.0):
    marks = [0.0, B_COURSES[0] / speed, B_COURSES[1] / speed, B_FINISH / speed, 1e6]
    finish = f"{B_FINISH:.1f}".replace(".", L["dec"])
    ovs = []
    for stage in range(4):  # 0..2: this course is being walked, 3: finished
        ov = canvas()
        scrim_top(ov)
        block(ov, [(L["answer"], 62, True, 12), (L["stages"][stage].format(t=finish), 42, False, 0)], TOP_Y)
        ovs.append(save(ov, f"ov_ans_{stage}.png"))
    d = (B_FINISH + 1.6) / speed
    chain, last = [f"[0:v]setpts=PTS/{speed},fps={FPS},scale={W}:{H}[b0]"], "b0"
    for k in range(4):
        chain.append(f"[{last}][{k + 1}:v]overlay=enable='between(t,{marks[k]:.2f},{marks[k + 1]:.2f})'[b{k + 1}]")
        last = f"b{k + 1}"
    out = os.path.join(T, "s4.mp4")
    args = ["-i", os.path.join(M, "B_full_0.mp4")]
    for p in ovs:
        args += ["-loop", 1, "-framerate", FPS, "-t", d + 1, "-i", p]
    ff(*args, "-filter_complex", ";".join(chain), "-map", f"[{last}]", "-t", d, *ENC, out)
    return out


def seg_end(d=6.0):
    card = Image.open(still("B_full_0.mp4", B_FINISH + 1.0, "end_frame.png")).convert("RGBA").resize((W, H))
    dim(card, 150)
    block(card, L["end"], (H - block(card, L["end"], 0, measure=True)) // 2 - 40)
    out = os.path.join(T, "s5.mp4")
    ff("-loop", 1, "-framerate", FPS, "-t", d, "-i", save(card.convert("RGB"), "card.png"),
       "-vf", "fade=t=in:st=0:d=0.3,format=yuv420p", *ENC, out)
    return out


def build(lang):
    global L, T
    L, T = TEXT[lang], os.path.join(M, f"tmp_reel_v3_{lang}")
    os.makedirs(T, exist_ok=True)
    out = os.path.join(M, f"reel_v3_{lang}.mp4")
    a_ss = max(0.0, A_FELL - 3.2)
    parts = [
        seg_hook(),
        seg_real(0, "krails.jpg", "S_krails_0.mp4", zoom=1.32),
        seg_real(1, "pallets.jpg", "S_pallets_0.mp4"),
        seg_option("A", "A_blind_0.mp4", a_ss),
        seg_option("B", "B_full_0.mp4", 3.0),
        seg_option("C", "C_lidar_0.mp4", C_SS),
        seg_option("D", "D_cam.mp4", D_SS, inset=True),
        seg_pick({"A": ("A_blind_0.mp4", a_ss + 0.8, False), "B": ("B_full_0.mp4", 4.0, False),
                  "C": ("C_lidar_0.mp4", C_SS + 0.5, False), "D": ("D_cam.mp4", D_SS + 0.5, True)}),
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
