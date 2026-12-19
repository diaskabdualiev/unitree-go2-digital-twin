"""Floor levels of a building made by fbx_to_usd.py: a map from above and two side views.

    IsaacLab/.venv/bin/python -I scenes/levels.py assets/sdu/sdu.usdc assets/sdu/levels

Writes <prefix>_top.png  - height of the lowest floor slab under every spot, areas labelled in metres,
       <prefix>_side.png - all floor slabs and stairs seen from the south (x-z) and from the east (y-z).
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from pxr import Usd, UsdGeom
from scipy import ndimage

CELL = 0.5  # m, map resolution
LEVEL = 0.25  # m, heights are rounded to this for labelling
MIN_AREA = 40.0  # m2, smaller patches get no label


def triangles(mesh):
    """Mesh faces as an (n, 3, 3) array of triangle corners (n-gons are fanned)."""
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    out = []
    for k in range(1, counts.max() - 1):
        s = starts[counts > k + 1]
        out.append(np.stack([indices[s], indices[s + k], indices[s + k + 1]], axis=1))
    return points[np.concatenate(out)]


def walkable_points(tris, per_m2, rng, min_up=0.9):
    """Random points on the faces that look up (tops of slabs, treads, ramps)."""
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    tris, area = tris[normal[:, 2] > min_up * 2 * area + 1e-12], area[normal[:, 2] > min_up * 2 * area + 1e-12]
    owner = np.repeat(np.arange(len(tris)), np.ceil(area * per_m2).astype(int) + 1)
    u, v = rng.random(len(owner)), rng.random(len(owner))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tris[owner]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("usd")
    parser.add_argument("prefix")
    args = parser.parse_args()

    stage = Usd.Stage.Open(args.usd)
    meshes = {p.GetName(): triangles(UsdGeom.Mesh(p)) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    rng = np.random.default_rng(0)
    floor = walkable_points(meshes["floors"], 4 / CELL**2, rng)
    stairs = walkable_points(meshes["stairs"], 4 / CELL**2, rng, min_up=0.5)

    x0, y0 = np.floor(floor.min(0)[:2] / 10) * 10
    x1, y1 = np.ceil(floor.max(0)[:2] / 10) * 10
    shape = (int((y1 - y0) / CELL), int((x1 - x0) / CELL))
    lowest = np.full(shape, np.inf)
    cells = ((floor[:, 1] - y0) / CELL).astype(int), ((floor[:, 0] - x0) / CELL).astype(int)
    np.minimum.at(lowest, cells, floor[:, 2])
    lowest[np.isinf(lowest)] = np.nan

    # ---- from above
    fig, ax = plt.subplots(figsize=((x1 - x0) / 5 + 2, (y1 - y0) / 5 + 1), dpi=100)
    image = ax.imshow(lowest, origin="lower", extent=(x0, x1, y0, y1), cmap="turbo", interpolation="nearest")
    ax.scatter(stairs[::4, 0], stairs[::4, 1], s=0.3, color="black", linewidths=0)
    rounded = np.round(lowest / LEVEL) * LEVEL
    for level in np.unique(rounded[~np.isnan(rounded)]):
        patches, count = ndimage.label(rounded == level)
        for patch in range(1, count + 1):
            where = patches == patch
            if where.sum() * CELL**2 < MIN_AREA:
                continue
            # label at the cell farthest from the patch's edge, so it lands inside odd shapes
            row, col = np.unravel_index(np.argmax(ndimage.distance_transform_edt(where)), shape)
            ax.text(x0 + (col + 0.5) * CELL, y0 + (row + 0.5) * CELL, f"{level:+.2f}", fontsize=7, ha="center",
                    va="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8))  # fmt: skip
    fig.colorbar(image, ax=ax, shrink=0.7, label="lowest floor under this spot, m")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(10))
        axis.set_minor_locator(MultipleLocator(2))
    ax.grid(which="major", color="white", linewidth=0.5, alpha=0.6)
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    ax.set_title("Lowest floor level from above (black dots: stairs)")
    fig.tight_layout()
    fig.savefig(args.prefix + "_top.png")

    # ---- from the side
    fig, axes = plt.subplots(2, 1, figsize=(60, 16), dpi=100, gridspec_kw={"height_ratios": [1, 1]})
    for ax, column, name in ((axes[0], 0, "x"), (axes[1], 1, "y")):
        ax.scatter(floor[::3, column], floor[::3, 2], s=0.4, color="#404040", linewidths=0, label="floor slabs")
        ax.scatter(stairs[:, column], stairs[:, 2], s=0.4, color="#2060e0", linewidths=0, label="stairs")
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(2))
        ax.yaxis.set_major_locator(MultipleLocator(1.5))
        ax.yaxis.set_minor_locator(MultipleLocator(0.75))
        ax.grid(which="major", color="#7090ff", linewidth=0.5, alpha=0.7)
        ax.grid(which="minor", color="#7090ff", linewidth=0.2, alpha=0.4)
        ax.set_xlabel(f"{name}, m")
        ax.set_ylabel("height, m")
        ax.tick_params(labelright=True)
        ax.set_title(f"Side view along {name}: every floor slab (height stretched)")
    fig.tight_layout()
    fig.savefig(args.prefix + "_side.png")

    levels, areas = np.unique(rounded[~np.isnan(rounded)], return_counts=True)
    print("lowest-floor levels, m: area, m2")
    for level, cells_ in zip(levels, areas):
        if cells_ * CELL**2 >= MIN_AREA:
            print(f"  {level:+6.2f}: {cells_ * CELL**2:7.0f}")
    print(f"wrote {args.prefix}_top.png and {args.prefix}_side.png")


if __name__ == "__main__":
    main()
