"""Build the vertical reel "Can you solve this Unitree Go2 Rescue task?" from rendered clips.

Inputs, in media/go2-arena (clips come from video/render_all.sh, i.e. go2_lab/corridor_run.py --video):
  photos/krails.jpg, pallets.jpg                the real courses (photos by Dias), 1080x1920
  S_krails_0.mp4, S_pallets_0.mp4               the same views in the simulator
  A_blind_0.mp4   blind policy, falls on the pallets
  B_full_0.mp4    height-map policy walks the whole corridor; points = its height map
  C_lidar_0.mp4   two lidars: 16 beams on the back (pink) and the Go2's own L1 under the head, which sees the floor
  D_cam.mp4       head camera, 1080x1312: colour picture with the obstacles marked, depth picture below it
Output: media/go2-arena/reel_v2.mp4, 1080x1920, 30 fps, no sound.

The event is not named anywhere (asked by Dias): no title with it, the cover is the simulator instead of the
photo with the event banners, and the K-rails photo is cropped so that the title band covers the banner and
the people at the far end.

    python3 -I video/build_reel.py

The numbers on the last card are measured (go2_lab/corridor_run.py, 2026-12-06): blind policy 0 of 10 runs,
height-map policy trained on random terrain only 1 of 10, the same policy fine-tuned on this corridor 29 of 30.
"""

import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "media", "go2-arena")
T = os.path.join(M, "tmp_reel")
OUT = os.path.join(M, sys.argv[1] if len(sys.argv) > 1 else "reel_v2.mp4")
W, H, FPS = 1080, 1920, 30
FONTS = "/usr/share/fonts/truetype/dejavu/"
SERIF_B, SERIF, SANS, SANS_B = (FONTS + f for f in ("DejaVuSerif-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"))
NAVY = (8, 14, 30)
WHITE, MUTED, TEAL = (255, 255, 255), (170, 186, 214), (46, 230, 208)
COL = {"A": (255, 107, 94), "B": (46, 230, 208), "C": (126, 224, 129), "D": (165, 139, 255)}
ENC = ["-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-an"]

# --- timings of the source clips [s]
A_FELL = float(os.environ.get("A_FELL", "10.0"))  # when the blind robot fell in A_blind_0.mp4 (from the render log)
B_FINISH = float(os.environ.get("B_FINISH", "36.9"))  # the height-map robot finished the corridor (from the render log)
B_COURSES = (10.4 * B_FINISH / 36.9, 23.2 * B_FINISH / 36.9)  # left the pallets, left the K-rails (measured on a 36.9 s run)
OPTION_S = 4.5  # length of every option clip
HOOK_SS = 12.0  # cover: the height-map robot in the K-rails, from this second of B_full_0.mp4
C_SS, D_SS = float(os.environ.get("C_SS", "2.5")), float(os.environ.get("D_SS", "0.3"))  # starts of the C and D clips
# last card: runs that reached the finish (go2_lab/corridor_run.py)
RESULTS = [("A", "Blind policy", 0, 10), ("B", "Height map,\nrandom terrain only", 1, 10), ("B", "Height map + training\non this course", 29, 30)]


def ff(*args):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *[str(a) for a in args]]
    subprocess.run(cmd, check=True)


def font(path, size):
    return ImageFont.truetype(path, size)


def canvas():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def band(img, y0, y1, alpha=222):
    ImageDraw.Draw(img).rectangle([0, y0, W, y1], fill=(*NAVY, alpha))


def centred(draw, y, text, fnt, fill=WHITE, spacing=14):
    """Centred lines; returns the y below the block."""
    for line in text.split("\n"):
        w = draw.textlength(line, font=fnt)
        draw.text(((W - w) / 2, y), line, font=fnt, fill=fill)
        y += fnt.size + spacing
    return y


def badge(draw, cx, cy, r, letter, colour):
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour)
    f = font(SANS_B, int(r * 1.15))
    box = draw.textbbox((0, 0), letter, font=f)
    draw.text((cx - (box[0] + box[2]) / 2, cy - (box[1] + box[3]) / 2), letter, font=f, fill=NAVY)


def chip(draw, x, y, text, fnt, fg, bg, pad=(22, 12), outline=None):
    w = draw.textlength(text, font=fnt)
    box = [x, y, x + w + 2 * pad[0], y + fnt.size + 2 * pad[1]]
    draw.rounded_rectangle(box, radius=(box[3] - box[1]) // 2, fill=bg, outline=outline, width=3)
    draw.text((x + pad[0], y + pad[1] - 3), text, font=fnt, fill=fg)
    return box[2]


def formula(tex, max_w=980, height=92):
    """LaTeX-like formula as a white transparent image (matplotlib mathtext, Computer Modern)."""
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(12, 1.5), dpi=200)
    fig.text(0.5, 0.5, tex, color="white", fontsize=34, ha="center", va="center")
    path = os.path.join(T, f"f_{abs(hash(tex))}.png")
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    im = Image.open(path).convert("RGBA")
    s = min(max_w / im.width, height / im.height)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)


def save(img, name):
    path = os.path.join(T, name)
    img.save(path)
    return path


def still(clip, t, name):
    path = os.path.join(T, name)
    ff("-ss", t, "-i", os.path.join(M, clip), "-frames:v", 1, path)
    return path


# ------------------------------------------------------------------ segments
def seg_hook(d=3.2):
    ov = canvas()
    band(ov, 0, H, 150)
    dr = ImageDraw.Draw(ov)
    y = centred(dr, 640, "Can you solve this", font(SERIF_B, 76))
    y = centred(dr, y + 6, "Unitree Go2\nRescue", font(SERIF_B, 112), fill=TEAL, spacing=10)
    centred(dr, y + 10, "task?", font(SERIF_B, 76))
    out = os.path.join(T, "s0.mp4")
    ff("-ss", HOOK_SS, "-t", d, "-i", os.path.join(M, "B_full_0.mp4"),
       "-loop", 1, "-framerate", FPS, "-t", d, "-i", save(ov, "ov_hook.png"), "-filter_complex",
       f"[0:v]fps={FPS},scale={W}:{H}[bg];[bg][1:v]overlay=0:0,fade=t=in:st=0:d=0.35[v]",
       "-map", "[v]", "-t", d, *ENC, out)
    return out


def seg_real(i, photo, sim_clip, line, d_photo=1.5, d_fade=0.5, d_sim=1.5, zoom=1.0):
    d = d_photo + d_fade + d_sim
    sim = still(sim_clip, 0.3, f"sim_{i}.png")
    ovs = []
    for tag, tag_fg, tag_bg, sub in (("REAL", WHITE, (214, 60, 60), "the real course"),
                                     ("SIM", NAVY, TEAL, "the same course, rebuilt in Isaac Sim")):
        ov = canvas()
        band(ov, 0, 300, 250)  # nearly opaque: it also hides the event banner at the far end of the K-rails photo
        dr = ImageDraw.Draw(ov)
        centred(dr, 48, line, font(SERIF_B, 54))
        f = font(SANS_B, 38)
        x = chip(dr, 60, 176, tag, f, tag_fg, tag_bg)
        dr.text((x + 24, 186), sub, font=font(SANS, 38), fill=MUTED)
        ovs.append(save(ov, f"ov_real_{i}_{tag}.png"))
    out = os.path.join(T, f"s1_{i}.mp4")
    mid = d_photo + d_fade / 2
    # zoom > 1: keep the left and the bottom of both pictures (what is cut is the far end, behind the title band)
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


def option_overlay(letter, title, sub, tex, note=None):
    ov = canvas()
    band(ov, 0, 330)
    band(ov, 1640, H)
    dr = ImageDraw.Draw(ov)
    centred(dr, 34, "What should the robot's policy see?", font(SANS, 36), fill=MUTED)
    badge(dr, 122, 206, 66, letter, COL[letter])
    dr.text((218, 132), title, font=font(SERIF_B, 54), fill=WHITE)
    dr.text((220, 216), sub, font=font(SANS, 36), fill=MUTED)
    f = formula(tex)
    ov.alpha_composite(f, ((W - f.width) // 2, 1640 + (H - 1640 - f.height) // 2 - (48 if note else 20)))
    if note:
        centred(dr, 1846, note, font(SANS, 27), fill=MUTED)
    return save(ov, f"ov_opt_{letter}.png")


def seg_option(letter, clip, ss, title, sub, tex, inset=False, note=None):
    """inset: the clip is not a full frame; it goes between the two bands at its own height."""
    out = os.path.join(T, f"s2_{letter}.mp4")
    fit = (f"[0:v]fps={FPS},scale={W}:-2,pad={W}:{H}:0:330:color=0x080e1e[bg]" if inset
           else f"[0:v]fps={FPS},scale={W}:{H}[bg]")
    ff("-ss", ss, "-t", OPTION_S, "-i", os.path.join(M, clip), "-loop", 1, "-framerate", FPS, "-t", OPTION_S,
       "-i", option_overlay(letter, title, sub, tex, note), "-filter_complex", f"{fit};[bg][1:v]overlay=0:0[v]",
       "-map", "[v]", "-t", OPTION_S, *ENC, out)
    return out


def seg_pick(clips, d=3.2):
    cw, ch, gap, y0 = 468, 832, 24, 216
    x0 = (W - 2 * cw - gap) // 2
    pos = {"A": (x0, y0), "B": (x0 + cw + gap, y0), "C": (x0, y0 + ch + gap), "D": (x0 + cw + gap, y0 + ch + gap)}
    ov = canvas()
    dr = ImageDraw.Draw(ov)
    centred(dr, 66, "Which one would you pick?", font(SERIF_B, 66))
    for letter, (x, y) in pos.items():
        dr.rounded_rectangle([x - 4, y - 4, x + cw + 4, y + ch + 4], radius=18, outline=COL[letter], width=8)
        badge(dr, x + 58, y + 58, 40, letter, COL[letter])
    inputs, filters = [], [f"color=c=0x080e1e:s={W}x{H}:r={FPS}:d={d}[bg0]"]
    for k, letter in enumerate("ABCD"):
        clip, ss, inset = clips[letter]
        inputs += ["-ss", ss, "-t", d, "-i", os.path.join(M, clip)]
        scale = (f"scale={cw}:-2,pad={cw}:{ch}:0:(oh-ih)/2:color=0x080e1e" if inset else f"scale={cw}:{ch}")
        filters.append(f"[{k}:v]fps={FPS},{scale}[c{k}]")
        filters.append(f"[bg{k}][c{k}]overlay={pos[letter][0]}:{pos[letter][1]}[bg{k + 1}]")
    filters.append("[bg4][4:v]overlay=0:0[v]")
    out = os.path.join(T, "s3.mp4")
    ff(*inputs, "-loop", 1, "-framerate", FPS, "-t", d, "-i", save(ov, "ov_pick.png"), "-filter_complex", ";".join(filters),
       "-map", "[v]", "-t", d, *ENC, out)
    return out


def seg_answer(speed=2.0):
    names = ["PALLETS", "K-RAILS", "TILES"]
    marks = [0.0, B_COURSES[0] / speed, B_COURSES[1] / speed, B_FINISH / speed, 1e6]
    ovs = []
    for stage in range(4):  # 0..2: this course is being walked, 3: finished
        ov = canvas()
        band(ov, 0, 330)
        band(ov, 1730, H)
        dr = ImageDraw.Draw(ov)
        badge(dr, 122, 122, 66, "B", COL["B"])
        dr.text((218, 54), "Height map +", font=font(SERIF_B, 54), fill=WHITE)
        dr.text((218, 124), "reinforcement learning", font=font(SERIF_B, 54), fill=WHITE)
        f, x = font(SANS_B, 36), 60
        for k, name in enumerate(names):
            done, active = k < stage, k == stage
            text = ("✓ " if done else "") + name
            fg, bg = (NAVY, TEAL) if active else ((TEAL, (*NAVY, 0)) if done else (MUTED, (*NAVY, 0)))
            x = chip(dr, x, 230, text, f, fg, bg, outline=TEAL if done or active else MUTED) + 18
        if stage == 3:
            chip(dr, x, 230, f"{B_FINISH:.0f} s", f, NAVY, WHITE)
        centred(dr, 1762, "Unitree Go2 · Isaac Lab · PPO, 4096 simulated robots", font(SANS, 34), fill=MUTED)
        centred(dr, 1822, f"autonomous, {speed:g}× speed", font(SANS_B, 34), fill=WHITE)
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


def seg_results(d=5.0):
    bg = Image.open(still("B_full_0.mp4", B_FINISH + 1.0, "end_frame.png")).convert("RGBA").resize((W, H))
    ov = Image.new("RGBA", (W, H), (*NAVY, 232))
    dr = ImageDraw.Draw(ov)
    y = centred(dr, 250, "Whole course,\nno human in the loop", font(SERIF_B, 68))
    centred(dr, y + 6, "runs that reached the finish", font(SANS, 38), fill=MUTED)
    y = 620
    for letter, name, k, n in RESULTS:
        badge(dr, 122, y + 62, 54, letter, COL[letter])
        dr.multiline_text((206, y + 6), name, font=font(SANS_B, 40), fill=WHITE, spacing=10)
        score = f"{k}/{n}"
        f = font(SERIF_B, 76)
        dr.text((W - 70 - dr.textlength(score, font=f), y + 12), score, font=f, fill=COL[letter])
        dr.rounded_rectangle([206, y + 126, W - 70, y + 146], radius=10, fill=(40, 52, 82))
        if k:
            dr.rounded_rectangle([206, y + 126, 206 + (W - 276) * k / n, y + 146], radius=10, fill=COL[letter])
        y += 230
    centred(dr, 1420, "Simulation only (so far).", font(SANS, 40), fill=MUTED)
    centred(dr, 1600, "Which one would you pick?", font(SERIF_B, 58), fill=TEAL)
    card = Image.alpha_composite(bg, ov).convert("RGB")
    out = os.path.join(T, "s5.mp4")
    ff("-loop", 1, "-framerate", FPS, "-t", d, "-i", save(card, "card.png"), "-vf", "fade=t=in:st=0:d=0.3,format=yuv420p",
       *ENC, out)
    return out


def main():
    os.makedirs(T, exist_ok=True)
    a_ss = max(0.0, A_FELL - 3.2)
    parts = [
        seg_hook(),
        seg_real(0, "krails.jpg", "S_krails_0.mp4", "Three obstacle courses", zoom=1.2),
        seg_real(1, "pallets.jpg", "S_pallets_0.mp4", "One robot dog, on its own"),
        seg_option("A", "A_blind_0.mp4", a_ss, "Nothing: walk blind", "joint angles + IMU only",
                   r"$a_t=\pi(\,q_t,\ \dot{q}_t,\ \omega_t,\ g_t,\ v^{cmd}\,)$"),
        seg_option("B", "B_full_0.mp4", 3.0, "A height map", "187 heights around the feet",
                   r"$a_t=\pi(\,q_t,\ \dot{q}_t,\ \omega_t,\ g_t,\ v^{cmd},\ h_1\ldots h_{187}\,)$"),
        seg_option("C", "C_lidar_0.mp4", C_SS, "Lidar → elevation map", "the Go2's own lidar looks down at the floor",
                   r"$h=\mathrm{map}(\mathrm{lidar}_t)\,,\quad a_t=\pi(\,\ldots,\ h\,)$"),
        seg_option("D", "D_cam.mp4", D_SS, "Depth camera + detector", "what is ahead, and how far",
                   r"$a_t=\pi(\,\mathrm{depth}_t,\ \mathrm{objects}_t,\ q_t,\ \dot{q}_t\,)$", inset=True,
                   note="boxes: ground truth from the simulator  ·  QR codes: read by OpenCV"),
        seg_pick({"A": ("A_blind_0.mp4", a_ss + 0.8, False), "B": ("B_full_0.mp4", 4.0, False),
                  "C": ("C_lidar_0.mp4", C_SS + 0.5, False), "D": ("D_cam.mp4", D_SS + 0.5, True)}),
        seg_answer(),
        seg_results(),
    ]
    lst = os.path.join(T, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    ff("-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", "-movflags", "+faststart", OUT)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", OUT],
                         capture_output=True, text=True).stdout.strip()
    print(f"{OUT}: {float(dur):.1f} s, {os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
