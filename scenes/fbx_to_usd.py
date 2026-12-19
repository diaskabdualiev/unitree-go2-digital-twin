"""Convert the university building model (binary FBX from 3ds Max) into a light USD scene.

    cd ~/unitree-go2-digital-twin
    IsaacLab/.venv/bin/python -I scenes/fbx_to_usd.py ~/Downloads/uni12312.fbx assets/sdu/sdu.usdc

What it does:
- reads geometry and object transforms straight from the FBX (own reader, nothing else is needed);
- converts centimetres / Y-up to metres / Z-up;
- drops copies of furniture that hang in the air away from the building, and spline objects;
- merges 9.5 thousand objects into a dozen meshes by kind (floors, walls, doors, furniture, ...),
  each with one flat colour: few draw calls, no materials, no textures;
- adds a dome light. The file has no physics yet (no colliders).
"""

import collections
import math
import re
import struct
import sys
import zlib

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

# ---------------------------------------------------------------- FBX reader


def read_fbx(path):
    data = open(path, "rb").read()
    if not data.startswith(b"Kaydara FBX Binary"):
        raise SystemExit("not a binary FBX file")
    version = struct.unpack_from("<I", data, 23)[0]
    word, header = (8, "<QQQ") if version >= 7500 else (4, "<III")
    scalar = {"Y": ("<h", 2), "C": ("<?", 1), "I": ("<i", 4), "F": ("<f", 4), "D": ("<d", 8), "L": ("<q", 8)}
    array = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "?"}

    def read_property(o):
        kind = chr(data[o])
        o += 1
        if kind in scalar:
            fmt, size = scalar[kind]
            return struct.unpack_from(fmt, data, o)[0], o + size
        if kind in array:
            count, encoding, length = struct.unpack_from("<III", data, o)
            o += 12
            raw = data[o : o + length]
            if encoding:
                raw = zlib.decompress(raw)
            return np.frombuffer(raw, dtype=array[kind], count=count), o + length
        length = struct.unpack_from("<I", data, o)[0]
        o += 4
        value = data[o : o + length]
        return (value.decode("utf8", "replace") if kind == "S" else None), o + length

    def read_node(o):
        end, count, length = struct.unpack_from(header, data, o)
        o += 3 * word
        if end == 0:
            return None, o + 1
        name_length = data[o]
        name = data[o + 1 : o + 1 + name_length].decode()
        o += 1 + name_length
        properties, p = [], o
        for _ in range(count):
            value, p = read_property(p)
            properties.append(value)
        o += length
        children = []
        while o < end:
            child, o_next = read_node(o)
            if child is None:
                break
            children.append(child)
            o = o_next
        return (name, properties, children), end

    top, o = {}, 27
    while o < len(data) - 200:
        node, o = read_node(o)
        if node is None:
            break
        top[node[0]] = node
    return top


def child(node, name):
    return next((c for c in node[2] if c[0] == name), None)


def properties70(node):
    block = child(node, "Properties70")
    return {c[1][0]: c[1][4:] for c in block[2]} if block else {}


def euler(angles):
    x, y, z = (math.radians(float(a)) for a in angles)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


# ---------------------------------------------------------------- scene rules

# kind -> (name pattern, colour). First match wins; unmatched objects are split into floors and walls by shape.
KINDS = [
    ("stairs", r"StraightStair|Stair", (0.55, 0.55, 0.58)),
    ("doors", r"Door|PivotDoor|Extradoor|outDoor", (0.45, 0.30, 0.18)),
    ("windows", r"Window|Windowsill", (0.55, 0.72, 0.85)),
    ("railings", r"Handrall|Stoykaper|PerNewLine|Perilla|Tube", (0.25, 0.26, 0.28)),
    ("chairs", r"[Cc]hair|seats|BlueChair", (0.16, 0.32, 0.62)),
    ("tables", r"Table|Doska|StandT|Market|FoodCourt|Foodcourt|FooCourt|CanCube", (0.72, 0.56, 0.36)),
    ("shelves", r"Bookshelf|Monitor|Projector|archmodels|RHMisc", (0.50, 0.36, 0.24)),
]
FLOOR_COLOUR, WALL_COLOUR = (0.42, 0.41, 0.39), (0.70, 0.68, 0.62)


def is_stray(name, lo, hi):
    """Copies of furniture placed far from the building or hanging above its roof."""
    centre = (lo + hi) / 2
    if centre[0] < -200 or centre[1] > 60:
        return True
    if re.search(r"[Cc]hair|Monitor|Table2Lib", name) and (centre[2] > 14.0 or centre[0] < -183.5):
        return True
    return False


def main(source, target):
    top = read_fbx(source)
    geometries, models = {}, {}
    for node in top["Objects"][2]:
        if node[0] == "Geometry" and child(node, "Vertices") and child(node, "PolygonVertexIndex"):
            geometries[node[1][0]] = (
                child(node, "Vertices")[1][0].reshape(-1, 3),
                child(node, "PolygonVertexIndex")[1][0],
            )
        elif node[0] == "Model":
            p = properties70(node)
            local = np.eye(4)
            scale = np.diag([float(s) for s in p.get("Lcl Scaling", [1, 1, 1])])
            local[:3, :3] = euler(p.get("PreRotation", [0, 0, 0])) @ euler(p.get("Lcl Rotation", [0, 0, 0])) @ scale
            local[:3, 3] = [float(t) for t in p.get("Lcl Translation", [0, 0, 0])]
            models[node[1][0]] = (node[1][1].split("\x00")[0], local)
    parent, geometry_of = {}, {}
    for connection in top["Connections"][2]:
        kind, a, b = connection[1][:3]
        if kind != "OO":
            continue
        if a in models and b in models:
            parent[a] = b
        elif a in geometries and b in models:
            geometry_of[b] = a

    sys.setrecursionlimit(10000)
    cache = {}

    def world(i):
        if i not in cache:
            p = parent.get(i)
            cache[i] = world(p) @ models[i][1] if p in models else models[i][1]
        return cache[i]

    groups = collections.defaultdict(lambda: {"points": [], "counts": [], "indices": [], "offset": 0, "objects": 0})
    colours = {name: colour for name, _, colour in KINDS} | {"floors": FLOOR_COLOUR, "walls": WALL_COLOUR}
    dropped = 0
    for model_id, geometry_id in geometry_of.items():
        name = models[model_id][0]
        vertices, polygon_index = geometries[geometry_id]
        matrix = world(model_id)
        v = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1) / 100.0  # Y-up cm -> Z-up m
        lo, hi = v.min(axis=0), v.max(axis=0)
        if is_stray(name, lo, hi):
            dropped += 1
            continue
        kind = next((k for k, pattern, _ in KINDS if re.search(pattern, name)), None)
        if kind is None:
            size = hi - lo
            kind = "floors" if size[2] < 0.6 and size[0] * size[1] > 4.0 else "walls"
        # FBX marks the last vertex of each polygon with a bitwise-negated index
        ends = polygon_index < 0
        indices = np.where(ends, -polygon_index - 1, polygon_index).astype(np.int64)
        counts = np.diff(np.concatenate([[-1], np.flatnonzero(ends)]))
        if np.linalg.det(matrix[:3, :3]) < 0:  # mirrored object: restore the winding
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            order = np.concatenate([np.arange(s + c - 1, s - 1, -1) for s, c in zip(starts, counts)])
            indices = indices[order]
        g = groups[kind]
        g["points"].append(v.astype(np.float32))
        g["counts"].append(counts.astype(np.int32))
        g["indices"].append((indices + g["offset"]).astype(np.int32))
        g["offset"] += len(v)
        g["objects"] += 1

    stage = Usd.Stage.CreateNew(target)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Building")
    stage.SetDefaultPrim(root.GetPrim())
    lo_all, hi_all = np.full(3, np.inf), np.full(3, -np.inf)
    for kind, g in sorted(groups.items()):
        points = np.concatenate(g["points"])
        counts = np.concatenate(g["counts"])
        indices = np.concatenate(g["indices"])
        lo_all, hi_all = np.minimum(lo_all, points.min(axis=0)), np.maximum(hi_all, points.max(axis=0))
        mesh = UsdGeom.Mesh.Define(stage, f"/Building/{kind}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*colours[kind])])
        print(f"  {kind:9s} objects {g['objects']:5d}  polygons {len(counts):8d}  vertices {len(points):8d}")
    light = UsdLux.DomeLight.Define(stage, "/Building/dome_light")
    light.CreateIntensityAttr(1000.0)
    stage.GetRootLayer().customLayerData = {"source": "uni12312.fbx (3ds Max 2023)", "units": "metres, Z up"}
    stage.Save()
    print(f"dropped stray objects: {dropped}")
    print(f"bounds min {np.round(lo_all, 2)} max {np.round(hi_all, 2)} size {np.round(hi_all - lo_all, 1)} m")
    print("saved", target)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
