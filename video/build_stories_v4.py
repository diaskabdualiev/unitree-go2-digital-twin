"""Stories v4 "Unitree Go2 Rescue": the four parts of reel v4 as four separate stories, in English and in Russian.

Asked by Dias on 2026-12-09: "prepare stories with the text, I will download and post them". The clips, the texts and
the timings are those of reel v4 (video/build_reel_v4.py). One change: the photo of the pallets course is Dias's own
edit without the sponsor banners (media/go2-arena/photos/pallets_clean.jpg).

    python3 -I video/build_stories_v4.py [en ru]
"""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_reel_plain as v3  # noqa: E402
import build_reel_v4 as v4  # noqa: E402
from build_reel_plain import A_FELL, C_SS, D_SS, M, ff  # noqa: E402

NAMES = ("1_goal", "2_comparison", "3_training", "4_result")
OUT = os.path.join(M, "stories_v4")


def build(lang):
    v4.L, v4.T = v4.TEXT[lang], os.path.join(M, f"tmp_stories_v4_{lang}")
    v3.L, v3.T = v4.L, v4.T
    os.makedirs(v4.T, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    a_ss = max(0.0, A_FELL - 2.9)
    stories = [
        [v3.seg_hook(d=2.8),
         v4.seg_goal(0, "krails.jpg", "S_krails_0.mp4", zoom=1.32),
         v4.seg_goal(1, "pallets_clean.jpg", "S_pallets_0.mp4")],
        [v4.seg_option("A", "A_blind_0.mp4", a_ss),
         v4.seg_option("B", "B_full_0.mp4", 3.0),
         v4.seg_option("C", "C_lidar_0.mp4", C_SS),
         v4.seg_option("D", "D_cam.mp4", D_SS, inset=True),
         v3.seg_pick({"A": ("A_blind_0.mp4", a_ss + 0.8, False), "B": ("B_full_0.mp4", 4.0, False),
                      "C": ("C_lidar_0.mp4", C_SS + 0.5, False), "D": ("D_cam.mp4", D_SS + 0.5, True)}, d=2.6)],
        [v4.seg_crowd(k) for k in range(len(v4.CROWD))],
        [v4.seg_answer(), v4.seg_end()],
    ]
    for name, parts in zip(NAMES, stories):
        lst = os.path.join(v4.T, f"list_{name}.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{p}'\n" for p in parts)
        out = os.path.join(OUT, f"go2_rescue_{lang}_{name}.mp4")
        ff("-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", "-movflags", "+faststart", out)
        dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out],
                             capture_output=True, text=True).stdout.strip()
        print(f"{out}: {float(dur):.1f} s, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    for lang in sys.argv[1:] or ["en", "ru"]:
        build(lang)
