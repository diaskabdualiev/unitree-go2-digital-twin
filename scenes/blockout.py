"""Clean block-out of one zone of a building, made from the plan of a converted model (fbx_to_usd.py).

The source model is only read for its plan: the walls are cut by a horizontal plane and every cut line is
raised into a plain wall of one height; the floor is one flat slab; doors are left out, so every doorway
is open. Tables of the ground floor are copied as they are. Everything gets collisions.

    IsaacLab/.venv/bin/python -I scenes/blockout.py assets/sdu/sdu.usdc assets/sdu/sdu_zone1.usdc \\
        --x -150 -93 --y -66 -9

Coordinates stay the same as in the source model (metres), so the plan pictures can be used as a map.
"""

import argparse
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan import cut, triangles  # noqa: E402

WALL_HEIGHT = 3.0  # m
CUT_HEIGHT = 1.2  # m, where the plan is taken: above tables, below door tops
FURNITURE_TOP = 1.6  # m, tables whose top is below this belong to the ground floor


def material(stage, name, colour, roughness=0.8, opacity=1.0):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def add_mesh(stage, path, points, mat, collide=True, uv=None):
    """Triangle soup (n, 3, 3) as one double-sided mesh; uv (n, 3, 2) = texture coordinates of its vertices."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    n = len(points)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points.reshape(-1, 3)])
    mesh.CreateFaceVertexCountsAttr([3] * n)
    mesh.CreateFaceVertexIndicesAttr(list(range(3 * n)))
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([Gf.Vec2f(*map(float, t)) for t in uv.reshape(-1, 2)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    return mesh


def box(x0, y0, z0, x1, y1, z1):
    """Triangles (12, 3, 3) of an axis-aligned box."""
    c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([c[[q[0], q[1], q[2]]] for q in quads] + [c[[q[0], q[2], q[3]]] for q in quads])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--x", type=float, nargs=2, required=True, help="Zone, x range, m.")
    parser.add_argument("--y", type=float, nargs=2, required=True, help="Zone, y range, m.")
    parser.add_argument("--mark", action="append", default=[], metavar="NAME,X0,Y0,X1,Y1,R,G,B",
                        help="Coloured patch on the floor (a named place), may be repeated.")
    args = parser.parse_args()
    (x0, x1), (y0, y1) = args.x, args.y

    src = Usd.Stage.Open(args.source)
    kinds = {p.GetName(): triangles(UsdGeom.Mesh(p)) for p in src.Traverse() if p.IsA(UsdGeom.Mesh)}

    def in_zone(xy):
        return (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)

    # walls: every line of the plan becomes a vertical rectangle from the floor to WALL_HEIGHT
    seg = np.concatenate([cut(kinds[k], CUT_HEIGHT) for k in ("walls", "windows") if k in kinds])
    seg = seg[in_zone(seg.mean(1))]
    seg = seg[np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1) > 1e-4]
    a0 = np.concatenate([seg[:, 0], np.zeros((len(seg), 1))], axis=1)
    b0 = np.concatenate([seg[:, 1], np.zeros((len(seg), 1))], axis=1)
    up = np.array([0.0, 0.0, WALL_HEIGHT])
    walls = np.concatenate([np.stack([a0, b0, b0 + up], axis=1), np.stack([a0, b0 + up, a0 + up], axis=1)])

    stage = Usd.Stage.CreateNew(args.out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    add_mesh(stage, "/World/walls", walls, material(stage, "wall", (0.82, 0.80, 0.76)))
    add_mesh(stage, "/World/floor", box(x0 - 1, y0 - 1, -0.3, x1 + 1, y1 + 1, 0.0), material(stage, "floor", (0.45, 0.46, 0.48), 0.6))
    # the zone is cut out of a bigger building: close its edge, so the robot cannot walk off the slab
    t = 0.2
    edge = np.concatenate([
        box(x0 - t, y0 - t, 0, x1 + t, y0, WALL_HEIGHT), box(x0 - t, y1, 0, x1 + t, y1 + t, WALL_HEIGHT),
        box(x0 - t, y0, 0, x0, y1, WALL_HEIGHT), box(x1, y0, 0, x1 + t, y1, WALL_HEIGHT),
    ])  # fmt: skip
    add_mesh(stage, "/World/edge", edge, material(stage, "edge", (0.25, 0.27, 0.32)))

    if "tables" in kinds:
        tables = kinds["tables"]
        keep = in_zone(tables.mean(1)) & (tables[:, :, 2].max(1) < FURNITURE_TOP) & (tables[:, :, 2].min(1) > -0.3)
        if keep.any():
            add_mesh(stage, "/World/tables", tables[keep], material(stage, "table", (0.72, 0.55, 0.35), 0.5))
            print(f"tables: {int(keep.sum())} triangles")

    for i, mark in enumerate(args.mark):
        name, *v = mark.split(",")
        mx0, my0, mx1, my1, r, g, b = map(float, v)
        add_mesh(stage, f"/World/marks/{name}", box(mx0, my0, 0.0, mx1, my1, 0.004), material(stage, f"mark_{name}", (r, g, b), 0.4), collide=False)

    dome = UsdLux.DomeLight.Define(stage, "/World/sky")
    dome.CreateIntensityAttr(450.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(700.0)
    sun.CreateAngleAttr(2.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 20.0, 0.0))

    stage.GetRootLayer().Save()
    print(f"{args.out}: zone x {x0:g}..{x1:g}, y {y0:g}..{y1:g}; {len(seg)} wall pieces, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
