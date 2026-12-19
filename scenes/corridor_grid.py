"""Copies of the championship corridor side by side, for the training shot of the reel (go2_lab/corridor_crowd.py).

In the fine-tuning all 4096 robots walked on ONE corridor, each in its own physics world, so on a picture they
are a white heap. Here assets/arena/corridor.usdc is repeated NX x NY times on one slab; the crowd task spreads
its robots over the copies (the env origins, corridor_grid.json), a few per corridor, so that every robot is seen.
The physics of a robot is the same: its own world and one corridor under it.

    IsaacLab/.venv/bin/python -I scenes/corridor_grid.py [--nx 8 --ny 8]

Writes assets/arena/corridor_grid.usdc and corridor_grid.json (origins of the copies [m], the bounds).
"""

import argparse
import json
import os
import sys

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402  (the helpers and the sizes of the one-corridor scene)

ARENA = arena.OUT_DIR
ONCE = ("concrete", "hall_floor", "hall_walls")  # not repeated: one slab, one hall around all the copies


def soup(prim):
    mesh = UsdGeom.Mesh(prim)
    return mesh, np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)


def set_soup(mesh, points, uv=None, quads=False):
    n = len(points)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32)))
    per = 4 if quads else 3
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(n // per, per, dtype=np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(n, dtype=np.int32)))
    if uv is not None:
        UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype=np.float32)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--nx", type=int, default=8, help="Corridors side by side.")
    parser.add_argument("--ny", type=int, default=8, help="Rows of corridors, one behind the other.")
    parser.add_argument("--pitch-x", type=float, default=3.6, help="From one corridor to the next [m] (a corridor is 2.74 wide).")
    parser.add_argument("--pitch-y", type=float, default=17.6, help="From one row to the next [m] (a corridor is 15.44 long).")
    parser.add_argument("--hall-h", type=float, default=70.0, help="Height of the hall walls [m]: above the camera of the shot.")
    args = parser.parse_args()

    out = os.path.join(ARENA, "corridor_grid.usdc")
    Sdf.Layer.FindOrOpen(os.path.join(ARENA, "corridor.usdc")).Export(out)  # same folder: ./textures still resolve
    stage = Usd.Stage.Open(out)
    origins = np.array([[(i - (args.nx - 1) / 2) * args.pitch_x, j * args.pitch_y, 0.0]
                        for j in range(args.ny) for i in range(args.nx)], dtype=np.float32)

    lo, hi, total = np.full(3, np.inf), np.full(3, -np.inf), 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetName() in ONCE:
            continue
        mesh, pts = soup(prim)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        if not (np.array(mesh.GetFaceVertexIndicesAttr().Get()) == np.arange(len(pts))).all() or len(set(counts)) != 1:
            raise SystemExit(f"{prim.GetPath()}: not a plain soup, cannot be repeated by this script")
        st = np.array(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get(), dtype=np.float32)
        grid = (pts[None] + origins[:, None]).reshape(-1, 3)
        set_soup(mesh, grid, np.tile(st, (len(origins), 1)), quads=counts[0] == 4)
        lo, hi, total = np.minimum(lo, grid.min(0)), np.maximum(hi, grid.max(0)), total + len(grid) // counts[0]

    # one slab under all the copies (the collider the robots start on), the drawn hall floor and walls around it
    rng = np.random.default_rng(7)
    _, tile, grain, _ = arena.TEXTURES["concrete"]
    slab = dict(material="concrete", centre=[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, -0.1],
                size=[hi[0] - lo[0] + 6.0, hi[1] - lo[1] + 6.0, 0.2], yaw=0.0)
    set_soup(UsdGeom.Mesh(stage.GetPrimAtPath("/World/concrete")), arena.box_tris(slab).reshape(-1, 3),
             arena.box_uv(slab, tile, grain, rng).reshape(-1, 2))
    x0, y0, x1, y1 = lo[0] - arena.HALL, lo[1] - arena.HALL, hi[0] + arena.HALL, hi[1] + arena.HALL
    floor = np.array([[[x0, y0, -0.002], [x1, y0, -0.002], [x1, y1, -0.002]], [[x0, y0, -0.002], [x1, y1, -0.002], [x0, y1, -0.002]]])
    set_soup(UsdGeom.Mesh(stage.GetPrimAtPath("/World/hall_floor")), floor.reshape(-1, 3), arena.planar_uv(floor, tile, grain).reshape(-1, 2))
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    walls = np.array([t for a, b in zip(ring, ring[1:]) for t in (
        [[*a, 0.0], [*b, 0.0], [*b, args.hall_h]], [[*a, 0.0], [*b, args.hall_h], [*a, args.hall_h]])])
    set_soup(UsdGeom.Mesh(stage.GetPrimAtPath("/World/hall_walls")), walls.reshape(-1, 3))
    stage.GetRootLayer().Save()

    with open(os.path.join(ARENA, "corridor_grid.json"), "w") as f:
        json.dump({"note": "origins of the copies of the corridor in corridor_grid.usdc [m]; made by scenes/corridor_grid.py",
                   "nx": args.nx, "ny": args.ny, "origins": [[round(float(v), 3) for v in o] for o in origins],
                   "min": [round(float(v), 2) for v in lo], "max": [round(float(v), 2) for v in hi]}, f)
    print(f"{out}: {len(origins)} corridors, {total} faces, x {lo[0]:.1f}..{hi[0]:.1f}, y {lo[1]:.1f}..{hi[1]:.1f}, "
          f"{os.path.getsize(out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
