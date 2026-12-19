"""Obstacle courses of the competition (Alem Techfest 2026), from the organisers' CAD files (OBJ, centimetres).

The OBJ files are the Fusion 360 models of the plywood courses; the photos of the real courses match them
(ramps course: tilted panels with X battens in the middle, V battens at the ends; walls of upright boards).
Each course is scaled to metres, put on the floor (z = 0) and laid out in a row along x, 2 m apart, on one
concrete slab. Everything collides as a triangle mesh (PhysX static colliders handle concave shapes).

    IsaacLab/.venv/bin/python -I scenes/arena.py

Writes assets/arena/arena_cad.usdc and assets/arena/places.json (start pose in front of every course).
"""

import json
import os
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockout import add_mesh, box, material  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT, "assets", "arena", "src")
OUT_DIR = os.path.join(PROJECT, "assets", "arena")
GAP = 2.0  # m between courses
# name, file, colour (plywood shades differ a little so the courses are told apart on camera)
COURSES = [
    ("flat", "flat.obj", (0.80, 0.66, 0.46)),
    ("tiles", "tiles.obj", (0.78, 0.62, 0.42)),
    ("ramps", "ramps.obj", (0.84, 0.70, 0.50)),
    ("pallets", "pallets.obj", (0.74, 0.58, 0.38)),
]


def load_obj(path):
    verts, tris = [], []
    with open(path, errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                tris += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(verts)[np.asarray(tris)] * 0.01  # cm -> m, (n, 3, 3)


def main():
    stage = Usd.Stage.CreateNew(os.path.join(OUT_DIR, "arena_cad.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    x = 0.0
    places, extents = {}, []
    for name, fname, colour in COURSES:
        tris = load_obj(os.path.join(SRC, fname))
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        tris = tris - np.array([lo[0] - x, lo[1], lo[2]])  # left edge at x, front edge at y = 0, floor at z = 0
        size = hi - lo
        add_mesh(stage, f"/World/{name}", tris, material(stage, name, colour, 0.7))
        extents.append((x, x + size[0], size[1]))
        # start: on the slab, 1 m in front of the course, in the middle of its width, facing into it (+y)
        places[name] = {"x": round(x + size[0] / 2, 3), "y": -1.0, "yaw": 90.0,
                        "size_m": [round(float(v), 3) for v in size]}
        print(f"{name:8s} {size[0]:5.2f} x {size[1]:5.2f} x {size[2]:4.2f} m, {len(tris)} triangles, x {x:.2f}")
        x += size[0] + GAP

    # concrete slab under everything, 3 m of margin
    x_end, y_end = x - GAP, max(e[2] for e in extents)
    add_mesh(stage, "/World/slab", box(-3, -3, -0.2, x_end + 3, y_end + 3, 0.0), material(stage, "concrete", (0.55, 0.55, 0.53), 0.9))

    dome = UsdLux.DomeLight.Define(stage, "/World/sky")
    dome.CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(900.0)
    sun.CreateAngleAttr(3.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 20.0, 0.0))
    stage.GetRootLayer().Save()
    with open(os.path.join(OUT_DIR, "places_cad.json"), "w") as f:
        json.dump({"frame": "scene", "note": "start poses [m, deg]; made by scenes/arena.py", "places": places}, f, indent=1)
    print(f"slab {x_end + 6:.1f} x {y_end + 6:.1f} m -> {OUT_DIR}/arena_cad.usdc")


if __name__ == "__main__":
    main()
