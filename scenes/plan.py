"""Top-down plan of a building made by fbx_to_usd.py, cut at a chosen height, with a metre grid.

Window with a height slider (zoom and pan with the toolbar, "save" writes a PNG next to the USD):
    IsaacLab/.venv/bin/python -I scenes/plan.py assets/sdu/sdu.usdc

Straight to a picture, no window:
    IsaacLab/.venv/bin/python -I scenes/plan.py assets/sdu/sdu.usdc --png assets/sdu/plan.png --cut 1.2

Everything is cut by one horizontal plane (like an architect's plan); stairs are drawn from above
when they are within --stairs metres of the plane. Coordinates on the picture are the scene's metres.
"""

import argparse
import os

import numpy as np
from pxr import Usd, UsdGeom

# kind, colour, line width, shown at start
LAYERS = [
    ("chairs", "#b0b0b0", 0.3, False),
    ("tables", "#e0a040", 0.4, False),
    ("shelves", "#40a060", 0.4, False),
    ("railings", "#b060c0", 0.4, False),
    ("floors", "#d0a000", 0.5, False),
    ("windows", "#20b0d0", 1.2, True),
    ("walls", "#000000", 0.9, True),
    ("doors", "#e02020", 1.4, True),
]
STAIRS = "stairs"


def triangles(mesh):
    """Mesh faces as an (n, 3, 3) array of triangle corners (n-gons are fanned)."""
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    out = []
    for k in range(1, counts.max() - 1):
        faces = counts > k + 1
        s = starts[faces]
        out.append(np.stack([indices[s], indices[s + k], indices[s + k + 1]], axis=1))
    return points[np.concatenate(out)]


def cut(tris, z):
    """Segments (n, 2, 2) where the triangles cross the horizontal plane at height z."""
    low, high = tris[:, :, 2].min(1), tris[:, :, 2].max(1)
    tris = tris[(low < z) & (high > z)]
    d = tris[:, :, 2] - z
    d[d == 0] = 1e-9
    segments = [np.empty((0, 2, 2))]
    for lone in range(3):  # the corner that is alone on its side of the plane
        a, b, c = lone, (lone + 1) % 3, (lone + 2) % 3
        hit = (d[:, a] * d[:, b] < 0) & (d[:, a] * d[:, c] < 0)
        t = tris[hit]
        da, db, dc = d[hit, a, None], d[hit, b, None], d[hit, c, None]
        p = t[:, a] + (t[:, b] - t[:, a]) * da / (da - db)
        q = t[:, a] + (t[:, c] - t[:, a]) * da / (da - dc)
        segments.append(np.stack([p[:, :2], q[:, :2]], axis=1))
    return np.concatenate(segments)


def steps_near(stairs, z, reach):
    mid = stairs[:, :, 2].mean(1)
    return stairs[np.abs(mid - z) < reach][:, :, :2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("usd")
    parser.add_argument("--png", help="Write this picture and exit, without a window.")
    parser.add_argument("--cut", type=float, default=1.2, help="Height of the cutting plane, m.")
    parser.add_argument("--stairs", type=float, default=1.5, help="Show stairs this close to the plane, m.")
    parser.add_argument("--x", type=float, nargs=2, help="Only this x range, m.")
    parser.add_argument("--y", type=float, nargs=2, help="Only this y range, m.")
    parser.add_argument("--scale", type=float, default=20.0, help="Pixels per metre in --png.")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg" if args.png else "TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.ticker import MultipleLocator
    from matplotlib.widgets import Button, CheckButtons, Slider

    stage = Usd.Stage.Open(args.usd)
    kinds = {p.GetName(): triangles(UsdGeom.Mesh(p)) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    everything = np.concatenate([t.reshape(-1, 3) for t in kinds.values()])
    lowest, highest = everything.min(0), everything.max(0)
    x0, y0 = np.floor(lowest[:2] / 10) * 10
    x1, y1 = np.ceil(highest[:2] / 10) * 10
    if args.x:
        x0, x1 = args.x
    if args.y:
        y0, y1 = args.y

    if args.png:
        fig, ax = plt.subplots(figsize=((x1 - x0) * args.scale / 100 + 1, (y1 - y0) * args.scale / 100 + 1), dpi=100)
    else:
        fig, ax = plt.subplots(figsize=(16, 9))
        fig.subplots_adjust(left=0.04, right=0.88, top=0.96, bottom=0.12)

    steps = PolyCollection([], facecolor="#9cc4ff", edgecolor="#3070d0", linewidth=0.2)
    ax.add_collection(steps)
    lines, shown = {}, {}
    for kind, colour, width, visible in LAYERS:
        if kind in kinds:
            lines[kind] = LineCollection([], colors=colour, linewidths=width)
            shown[kind] = visible or bool(args.png)
            ax.add_collection(lines[kind])
    shown[STAIRS] = True

    def draw(z):
        for kind, collection in lines.items():
            collection.set_segments(cut(kinds[kind], z) if shown[kind] else [])
        steps.set_verts(steps_near(kinds[STAIRS], z, args.stairs) if STAIRS in kinds and shown[STAIRS] else [])
        ax.set_title(f"{os.path.basename(args.usd)}: cut at {z:.2f} m")
        fig.canvas.draw_idle()

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    draw(args.cut)

    if args.png:
        step = 10 if x1 - x0 > 120 else 5
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MultipleLocator(step))
            axis.set_minor_locator(MultipleLocator(step / 5))
        ax.grid(which="major", color="#7090ff", linewidth=0.5, alpha=0.6)
        ax.grid(which="minor", color="#7090ff", linewidth=0.2, alpha=0.3)
        ax.tick_params(labeltop=True, labelright=True, labelsize=8)
        fig.tight_layout()
        fig.savefig(args.png)
        print(f"{args.png}: cut at {args.cut:g} m, x {x0:g}..{x1:g} m, y {y0:g}..{y1:g} m")
        return

    ax.grid(color="#7090ff", linewidth=0.4, alpha=0.5)  # follows the zoom
    slider = Slider(fig.add_axes([0.10, 0.03, 0.62, 0.03]), "cut height, m",
                    np.floor(lowest[2]), np.ceil(highest[2]), valinit=args.cut, valstep=0.05)  # fmt: skip
    slider.on_changed(draw)

    names = list(lines) + [STAIRS]
    checks = CheckButtons(fig.add_axes([0.89, 0.55, 0.10, 0.35]), names, [shown[n] for n in names])

    def toggle(name):
        shown[name] = not shown[name]
        draw(slider.val)

    checks.on_clicked(toggle)

    def save(_event):
        path = os.path.join(os.path.dirname(os.path.abspath(args.usd)), f"plan_cut_{slider.val:.2f}m.png")
        fig.savefig(path, dpi=250)
        print(f"saved {path}", flush=True)

    button = Button(fig.add_axes([0.89, 0.03, 0.08, 0.04]), "save")
    button.on_clicked(save)

    def on_key(event):  # arrows move the plane by 5 cm, with shift by 50 cm
        moves = {"left": -0.05, "right": 0.05, "shift+left": -0.5, "shift+right": 0.5}
        if event.key in moves:
            slider.set_val(float(np.clip(slider.val + moves[event.key], slider.valmin, slider.valmax)))

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


if __name__ == "__main__":
    main()
