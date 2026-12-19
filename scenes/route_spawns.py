"""Start points along the corridor route, for training on the corridor itself (go2_lab corridor task).

Samples the route of assets/arena/corridor.json every STEP metres, finds the floor height there by casting
rays down on the collision meshes of corridor.usdc, and keeps the points where the floor is flat around the
robot (no rail, frame or step under it). Each start faces the next waypoint. Adds "spawns" to corridor.json:
[x, y, floor_z, yaw_deg, next_waypoint_index].

    IsaacLab/.venv/bin/python -I scenes/route_spawns.py
"""

import json
import math
import os

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARENA = os.path.join(PROJECT, "assets", "arena")
STEP = 0.15  # m along the route
SIDE = (-0.25, 0.0, 0.25)  # also try these offsets to the side of the route [m]
FOOTPRINT = (0.28, 0.13)  # half length / half width of the area under the feet [m]
FLAT_TOL = 0.015  # m, largest distance of the floor from a fitted plane (a tilted plate is fine, a rail is not)
MAX_TILT_DEG = 16.0


def corridor_mesh():
    stage = Usd.Stage.Open(os.path.join(ARENA, "corridor.usdc"))
    parts = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        m = UsdGeom.Mesh(prim)
        pts = np.array(m.GetPointsAttr().Get(), dtype=float)
        counts = np.array(m.GetFaceVertexCountsAttr().Get())
        idx = np.array(m.GetFaceVertexIndicesAttr().Get())
        faces, k = [], 0
        for c in counts:
            faces += [[idx[k], idx[k + j], idx[k + j + 1]] for j in range(1, c - 1)]
            k += c
        parts.append(trimesh.Trimesh(pts, np.array(faces), process=False))
    return trimesh.util.concatenate(parts)


def main():
    path = os.path.join(ARENA, "corridor.json")
    data = json.load(open(path))
    places = data["places"]
    route = np.array([places["start"][:2]] + places["route"], dtype=float)
    mesh = corridor_mesh()
    caster = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)

    def floor(xy):
        o = np.column_stack([xy, np.full(len(xy), 5.0)])
        loc, ray, _ = caster.intersects_location(o, np.tile([0, 0, -1.0], (len(o), 1)), multiple_hits=False)
        z = np.full(len(xy), np.nan)
        z[ray] = loc[:, 2]
        return z

    spawns = []
    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        seg = b - a
        n = max(1, int(np.linalg.norm(seg) / STEP))
        yaw = math.atan2(seg[1], seg[0])
        c, s = math.cos(yaw), math.sin(yaw)
        for k, off in ((k, off) for k in range(n) for off in SIDE):
            p = a + seg * k / n + off * np.array([-s, c])
            grid = np.array([[u, v] for u in np.linspace(-FOOTPRINT[0], FOOTPRINT[0], 5) for v in np.linspace(-FOOTPRINT[1], FOOTPRINT[1], 3)])
            pts = p + grid @ np.array([[c, s], [-s, c]])
            z = floor(pts)
            if np.isnan(z).any() or z.max() > 0.5:
                continue
            A = np.column_stack([pts, np.ones(len(pts))])
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
            resid = np.abs(A @ coef - z).max()
            tilt = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
            if resid > FLAT_TOL or tilt > MAX_TILT_DEG:
                continue
            # next waypoint index in places["route"] (route[0] here is the start)
            spawns.append([round(float(p[0]), 3), round(float(p[1]), 3), round(float(z.max()), 3), round(math.degrees(yaw), 1), i])
    places["spawns"] = spawns
    json.dump(data, open(path, "w"), indent=1)
    zs = np.array([s[2] for s in spawns])
    print(f"{len(spawns)} spawns along {np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)):.1f} m of route; floor z {zs.min():.3f}..{zs.max():.3f}")
    for name, y0, y1 in (("pallets", -1, 5.3), ("krails", 5.3, 10.6), ("tiles", 10.6, 18)):
        print(f"  {name}: {sum(1 for s in spawns if y0 <= s[1] < y1)}")


if __name__ == "__main__":
    main()
