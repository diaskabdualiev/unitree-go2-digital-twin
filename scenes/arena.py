"""Three obstacle courses of Alem Techfest 2026: two modelled after photos of the real plywood courses,
the third (tiles) taken from the organisers' CAD file as it is.

The layout is read from the photos (references/go2-arena/photos); the organisers' CAD files (assets/arena/src,
see arena_cad.py) are used only for sizes: footprint of a course, wall height, floor height, pallet size.
Where photo and CAD disagree, the photo wins (the real K-rails course is flat, the CAD one has ramps).

  krails   2.55 x 4.88 m. Picket walls, plywood floor, timber rails on the floor: a V in each end section,
           a big X in the middle one, rails along the walls and between the sections. Two half-width
           partitions make the way through an S; on the free end of each, an A4 sheet with a real QR code
           (texture made here, contents in assets/arena/sheets.json).
  pallets  2.72 x 5.28 m. Chequerboard of 2 x 4 cells: slatted pallet decks and plywood pits one pallet
           lower, timber frames between the cells.
  tiles    2.72 x 5.28 m. The CAD model (assets/arena/src/tiles.obj): floor of plywood panels tilted by 14 deg,
           two half-width partitions.

Every course has a way in at the near end and a way out at the far end, each half the width of the course,
at opposite corners: the way in is on the side of the nearest partition, so the robot has to go in an S
(this is how the openings are placed in the CAD files).

Everything is made of boxes (and rotated boxes), so the same list can later be turned into convex colliders
for training; the list is saved to assets/arena/boxes.json (the tiles course is a triangle mesh and is not in it).

The wood and the concrete are textured with CC0 photo textures from polyhaven.com (albedo, normal, roughness),
downloaded once into assets/arena/textures; without them (no network) the scene gets plain colours. Textures
change only the look: points, triangles and colliders are the same with and without them.

    IsaacLab/.venv/bin/python -I scenes/arena.py [--pipes] [--layout row|corridor]

row (default): the three courses side by side -> assets/arena/arena.usdc, places.json.
corridor: one long run pallets -> krails -> tiles, end to end along +y, joined by short fenced gaps; the way
out of each course lines up with the way into the next (right half, then left half) ->
assets/arena/corridor.usdc, corridor.json (start, a checkpoint at every course, goal).
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockout import add_mesh, material  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT, "assets", "arena")
GAP = 2.0  # m between the courses

# --- sizes [m]. "CAD" = measured in the organisers' files, "photo" = estimated from the photos ---
WALL_H = 0.75  # CAD: top of the walls above the concrete
PICKET_W, PICKET_GAP, PICKET_T = 0.26, 0.20, 0.018  # photo: upright plywood boards and the gaps between them
RAIL_H, RAIL_T = 0.10, 0.04  # photo: horizontal timbers that tie the pickets, on the inside
K_SIZE = (2.55, 4.88)  # CAD (k_ramps): footprint
K_FLOOR = 0.10  # photo/CAD: top of the plywood floor above the concrete
K_BOUNDS = (1.22, 3.62)  # CAD: y of the two section boundaries
K_RAIL_H, K_RAIL_W = 0.10, 0.08  # photo: rails on the floor (the CAD has them 0.20 high) -- TO BE MEASURED
P_SIZE = (2.72, 5.28)  # CAD (flat_base_map): footprint
PALLET_H = 0.144  # CAD: height of one pallet
P_PIT = 0.022  # CAD: base sheet = floor of the pits (photo 2: the pits are plywood almost on the concrete)
P_DECK = P_PIT + PALLET_H  # one pallet higher = top of the slats, 0.166
T_SIZE = (2.72, 5.28)  # CAD (realnaya_huinya): footprint of the tiles course
SLATS, SLAT_T = 7, 0.022  # photo: slats per deck
FRAME_T = 0.04  # photo: timbers between the cells
PIPE_D, PIPE_L = 0.11, 1.20  # CAD (pallets&pipes): the black pipes lying next to the course on photo 3

MATERIALS = {
    "plywood": ((0.60, 0.40, 0.20), 0.6),
    "picket": ((0.64, 0.48, 0.26), 0.7),
    "timber": ((0.70, 0.58, 0.36), 0.7),
    "osb": ((0.62, 0.53, 0.31), 0.8),
    "slat": ((0.56, 0.36, 0.18), 0.6),
    "qr": ((0.95, 0.95, 0.95), 0.5),
    "pipe": ((0.05, 0.05, 0.05), 0.3),
    "tiles": ((0.62, 0.44, 0.24), 0.6),
    "concrete": ((0.55, 0.55, 0.53), 0.9),
}

# Photo textures: material -> (Poly Haven texture, length of one repeat [m], image axis of the wood grain,
# tint that brings it to the colour on the photos). Plywood of the real courses is warm yellow-orange,
# the pickets are paler, the pallet slats have a pink-orange stain, the hall floor is grey concrete.
TEX_DIR = os.path.join(OUT_DIR, "textures")
TEX_URL = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{name}/{name}_{map}_2k.jpg"
TEXTURES = {
    "plywood": ("okoume_veneer", 1.25, "v", (1.00, 0.90, 0.66)),
    "picket": ("okoume_veneer", 0.90, "v", (1.06, 0.98, 0.76)),
    "timber": ("hinoki_planks", 1.89, "u", (1.00, 0.95, 0.80)),
    "osb": ("oriented_strand_board", 1.60, "u", (1.00, 0.97, 0.88)),
    "slat": ("okoume_veneer", 1.00, "v", (1.00, 0.82, 0.58)),
    "tiles": ("okoume_veneer", 1.25, "v", (1.00, 0.88, 0.62)),
    "concrete": ("concrete_floor_worn_001", 3.00, "u", (1.25, 1.25, 1.25)),
}
DOME, SUN = 700.0, 900.0  # light intensities (USD units)
# The hall around the courses, only drawn (no colliders; the slab under the courses has one): concrete floor
# this far out, and plain walls this high, so that a frame ends on a wall as on the photos and not on a sky.
HALL, HALL_H = 14.0, 14.0

A4 = (0.210, 0.297)  # m, the paper sheets with QR codes on the partitions (photo 1)
QR_PX_PER_M = 2000  # texture resolution of a sheet, 0.5 mm per pixel
sheets = []  # dicts: name, text, corner points of the printed side (4 x 3), in the order of the texture corners

boxes = []  # dicts: material, centre (x, y, z), size (along, across, height), yaw [deg]
objects = []  # dicts: label, corners: the obstacles a camera detector would name (objects.json), not used for physics
extra = {}  # material -> list of triangle arrays that are not boxes (pipes)


def obox(mat, cx, cy, z0, z1, length, width, yaw=0.0):
    """Box with its long side turned by yaw about z."""
    boxes.append(dict(material=mat, centre=[cx, cy, (z0 + z1) / 2], size=[length, width, z1 - z0], yaw=yaw))


def abox(mat, x0, y0, z0, x1, y1, z1):
    obox(mat, (x0 + x1) / 2, (y0 + y1) / 2, z0, z1, x1 - x0, y1 - y0)


def beam(mat, p, q, z0, z1, width):
    """Timber lying on the floor from p to q (x, y)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    obox(mat, (p[0] + q[0]) / 2, (p[1] + q[1]) / 2, z0, z1, math.hypot(dx, dy), width, math.degrees(math.atan2(dy, dx)))


def box_corners(b):
    l, w, h = (v / 2 for v in b["size"])
    c = np.array([[x, y, z] for x in (-l, l) for y in (-w, w) for z in (-h, h)])
    a = math.radians(b["yaw"])
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return c @ rot.T + np.array(b["centre"])


def mark(label, corners):
    """Remember an obstacle by name: its corner points [m]."""
    objects.append(dict(label=label, corners=[[round(float(v), 4) for v in c] for c in corners]))


def corners_of(x0, y0, z0, x1, y1, z1):
    return [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]


def box_tris(b):
    c = box_corners(b)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([c[[q[0], q[1], q[2]]] for q in quads] + [c[[q[0], q[2], q[3]]] for q in quads])


def box_uv(b, tile, grain, rng):
    """Texture coordinates for the vertices of box_tris(b), in the same order. The wood grain runs along the
    longest side of the box, one repeat of the texture is `tile` metres, and every box starts at its own
    random place of the texture (so neighbouring boards do not look the same)."""
    l, w, h = (v / 2 for v in b["size"])
    loc = np.array([[x, y, z] for x in (-l, l) for y in (-w, w) for z in (-h, h)])
    g = int(np.argmax(b["size"]))
    off = rng.random(2)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = []
    for q, n in zip(quads, (0, 0, 1, 1, 2, 2)):  # n = axis of the face normal
        a, c = (k for k in range(3) if k != n)
        if c == g:
            a, c = c, a  # a = along the grain, when the grain lies in this face
        st = loc[list(q)][:, [a, c]] / tile + off
        faces.append(st if grain == "u" else st[:, ::-1])
    return np.array([f[[0, 1, 2]] for f in faces] + [f[[0, 2, 3]] for f in faces])


def planar_uv(tris, tile, grain):
    """Texture coordinates for a triangle soup: every triangle is projected along the axis nearest to its
    normal; the grain runs along y (along the course), on faces that look along y it runs along x."""
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    axis = np.abs(normal).argmax(1)
    uv = np.empty((len(tris), 3, 2))
    for n, pair in enumerate(((1, 2), (0, 2), (1, 0))):
        uv[axis == n] = tris[axis == n][:, :, pair] / tile
    return uv if grain == "u" else uv[:, :, ::-1]


def fetch_textures():
    """Download the texture maps that are not on disk yet (about 25 MB in all)."""
    import urllib.request

    os.makedirs(TEX_DIR, exist_ok=True)
    for name in sorted({t[0] for t in TEXTURES.values()}):
        for kind in ("diff", "nor_gl", "rough"):
            path = os.path.join(TEX_DIR, f"{name}_{kind}.jpg")
            if os.path.exists(path):
                continue
            request = urllib.request.Request(TEX_URL.format(name=name, map=kind), headers={"User-Agent": "go2-arena"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response, open(path + ".part", "wb") as f:
                    f.write(response.read())
                os.replace(path + ".part", path)
            except OSError as error:
                print(f"texture {name}_{kind}: {error}")


def textured(stage, name, colour, roughness):
    """Material with the photo texture of TEXTURES[name]. Returns (material, tile, grain); tile is None, and
    the material a plain colour, when the texture files are not there."""
    from PIL import Image

    source, tile, grain, tint = TEXTURES.get(name, (None, None, None, None))
    files = {kind: os.path.join(TEX_DIR, f"{source}_{kind}.jpg") for kind in ("diff", "nor_gl", "rough")}
    if source is None or not all(os.path.exists(f) for f in files.values()):
        return material(stage, name, colour, roughness), None, None
    # the tint goes into a copy of the albedo map: one file per material
    albedo = np.asarray(Image.open(files["diff"]).convert("RGB"), dtype=np.float32) * np.array(tint, dtype=np.float32)
    Image.fromarray(albedo.clip(0, 255).astype(np.uint8)).save(os.path.join(TEX_DIR, f"look_{name}.jpg"), quality=92)
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    reader = UsdShade.Shader.Define(stage, f"{path}/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def sampler(tag, file, space):
        tex = UsdShade.Shader.Define(stage, f"{path}/{tag}")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        return tex

    surf = UsdShade.Shader.Define(stage, f"{path}/Shader")
    surf.CreateIdAttr("UsdPreviewSurface")
    tex = sampler("albedo", f"./textures/look_{name}.jpg", "sRGB")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    tex = sampler("rough", f"./textures/{source}_rough.jpg", "raw")
    tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "r")
    tex = sampler("normal", f"./textures/{source}_nor_gl.jpg", "raw")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat, tile, grain


def pipe(p, q, z, d=PIPE_D, n=14):
    """Pipe lying from p to q, resting at height z."""
    p3, q3 = np.array([*p, z + d / 2]), np.array([*q, z + d / 2])
    axis = (q3 - p3) / np.linalg.norm(q3 - p3)
    side = np.cross(axis, [0, 0, 1.0])
    ring = [(d / 2) * (math.cos(t) * side + math.sin(t) * np.array([0, 0, 1.0])) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    tris = []
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        tris += [[p3 + a, q3 + a, q3 + b], [p3 + a, q3 + b, p3 + b], [p3, p3 + b, p3 + a], [q3, q3 + a, q3 + b]]
    extra.setdefault("pipe", []).append(np.array(tris))


def picket_wall(x0, y0, x1, y1, inside, z0=0.0, top=WALL_H, plate=None):
    """Wall of upright boards from (x0, y0) to (x1, y1), axis-aligned. inside = +1/-1: side of the two
    horizontal timbers (towards +/- of the other axis). plate = (pos along the wall [m], side): white QR plate."""
    along_x = abs(x1 - x0) > abs(y1 - y0)
    length = abs(x1 - x0) if along_x else abs(y1 - y0)
    n = max(2, round((length + PICKET_GAP) / (PICKET_W + PICKET_GAP)))
    gap = (length - n * PICKET_W) / (n - 1)

    def put(mat, a0, a1, c0, c1, zz0, zz1):  # a = along the wall, c = across
        if along_x:
            abox(mat, min(x0, x1) + a0, y0 + c0, zz0, min(x0, x1) + a1, y0 + c1, zz1)
        else:
            abox(mat, x0 + c0, min(y0, y1) + a0, zz0, x0 + c1, min(y0, y1) + a1, zz1)

    for i in range(n):
        a = i * (PICKET_W + gap)
        put("picket", a, a + PICKET_W, -PICKET_T / 2, PICKET_T / 2, z0, top)
    c0, c1 = sorted((inside * PICKET_T / 2, inside * (PICKET_T / 2 + RAIL_T)))
    put("timber", 0, length, c0, c1, z0 + 0.02, z0 + 0.02 + RAIL_H)  # bottom timber
    put("timber", 0, length, c0, c1, top - 0.05 - RAIL_H, top - 0.05)  # top timber
    if plate:
        # A4 sheet in portrait on the picket at the free end, 3 cm below the top; plate = (pos, side, name, text)
        pos, side, name, text = plate
        zt, zb = top - 0.03, top - 0.03 - A4[1]
        d = side * (PICKET_T / 2 + 0.0015)  # 1.5 mm off the board: a sheet on a backing
        if along_x:
            u0, u1 = min(x0, x1) + pos - A4[0] / 2, min(x0, x1) + pos + A4[0] / 2
            if side < 0:  # seen from -y: left is low x
                corners = [(u0, y0 + d, zb), (u1, y0 + d, zb), (u1, y0 + d, zt), (u0, y0 + d, zt)]
            else:
                corners = [(u1, y0 + d, zb), (u0, y0 + d, zb), (u0, y0 + d, zt), (u1, y0 + d, zt)]
        else:
            v0, v1 = min(y0, y1) + pos - A4[0] / 2, min(y0, y1) + pos + A4[0] / 2
            if side > 0:  # seen from +x: left is low y
                corners = [(x0 + d, v0, zb), (x0 + d, v1, zb), (x0 + d, v1, zt), (x0 + d, v0, zt)]
            else:
                corners = [(x0 + d, v1, zb), (x0 + d, v0, zb), (x0 + d, v0, zt), (x0 + d, v1, zt)]
        sheets.append(dict(name=name, text=text, corners=corners))


def krails(ox, end_walls=True):
    w, l = K_SIZE
    f, r = K_FLOOR, K_FLOOR + K_RAIL_H
    b1, b2 = K_BOUNDS
    abox("plywood", ox, 0, 0, ox + w, l, f)
    # outer walls, timbers inside
    # end walls close half of the width: way in at the near right, way out at the far left
    if end_walls:  # in the corridor the neighbours' end walls close these halves
        picket_wall(ox, 0, ox + w / 2, 0, +1)
        picket_wall(ox + w / 2, l, ox + w, l, -1)
    picket_wall(ox, 0, ox, l, +1)
    picket_wall(ox + w, 0, ox + w, l, -1)
    m = PICKET_T / 2 + RAIL_T  # the rails on the floor start at the wall timbers
    xl, xr, xm, yn, yf = ox + m, ox + w - m, ox + w / 2, m, l - m
    hw = K_RAIL_W / 2
    # rails along the side walls and between the sections (photo 1: "frame" of every section)
    first_rail = len(boxes)
    beam("osb", (xl + hw, yn), (xl + hw, yf), f, r, K_RAIL_W)
    beam("osb", (xr - hw, yn), (xr - hw, yf), f, r, K_RAIL_W)
    beam("osb", (xl, b1), (xr, b1), f, r, K_RAIL_W)
    beam("osb", (xl, b2), (xr, b2), f, r, K_RAIL_W)
    # end sections: a V, point at the middle of the end wall, legs to the corners at the section boundary
    for apex_y, base_y in ((yn, b1), (yf, b2)):
        beam("osb", (xm, apex_y), (xl, base_y), f, r, K_RAIL_W)
        beam("osb", (xm, apex_y), (xr, base_y), f, r, K_RAIL_W)
    # middle section: one X from corner to corner
    beam("osb", (xl, b1), (xr, b2), f, r, K_RAIL_W)
    beam("osb", (xr, b1), (xl, b2), f, r, K_RAIL_W)
    # and an "I" through the middle of the X, along the course (said by Dias; the CAD has it too)
    beam("osb", (xm, b1), (xm, b2), f, r, K_RAIL_W)
    for b in boxes[first_rail + 2 :]:  # not the two along the side walls: nobody steps over those
        mark("rail", box_corners(b))
    mark("barrier", corners_of(xm, b1 - 0.03, f, ox + w, b1 + 0.03, WALL_H))
    mark("barrier", corners_of(ox, b2 - 0.03, f, xm, b2 + 0.03, WALL_H))
    # partitions on top of the boundary rails: near one closes the right half, far one the left half
    # (photo 1, taken from the near end); QR plate at the free end, facing the near end
    picket_wall(xm, b1, ox + w, b1, +1, z0=f, plate=(0.13, -1, "krails_qr1", "GO2-RESCUE/KRAILS/CHECKPOINT-1"))
    picket_wall(ox, b2, xm, b2, +1, z0=f, plate=(w / 2 - 0.13, -1, "krails_qr2", "GO2-RESCUE/KRAILS/CHECKPOINT-2"))
    return dict(start=[round(ox + 0.75 * w, 3), -0.8, 90.0], goal=[round(ox + 0.25 * w, 3), round(l + 0.8, 3)],
                size_m=[w, l, WALL_H], note="in: near right half, out: far left half; floor 0.10 m above the concrete")


def pallets(ox, pipes):
    w, l = P_SIZE
    cols, rows = 2, 4
    # cells fill the length exactly: a 4 cm slot left at the far end (cells 1.305 m) trapped the feet
    # between the last frame and the next course (2026-12-06)
    cw, cl = (w - 2 * 0.06) / cols, l / rows  # cell 1.30 x 1.32 m
    x0 = ox + 0.06
    abox("plywood", ox, 0, 0, ox + w, l, P_PIT)  # everything stands on the pit level
    # walls: both sides; end walls close half of the width: way in at the near left (onto the first deck,
    # photo 2), way out at the far right
    picket_wall(ox, 0, ox, l, +1)
    picket_wall(ox + w, 0, ox + w, l, -1)
    picket_wall(ox + w / 2, 0, ox + w, 0, +1)
    picket_wall(ox, l, ox + w / 2, l, -1)
    t = FRAME_T
    # timbers around every cell, top level with the decks
    for c in range(cols + 1):
        x = x0 + c * cw
        abox("timber", x - t / 2, 0, P_PIT, x + t / 2, rows * cl, P_DECK)
    for r in range(rows + 1):
        y = r * cl
        abox("timber", x0, max(0, y - t / 2), P_PIT, x0 + cols * cw, min(l, y + t / 2), P_DECK)
    for r in range(rows):
        for c in range(cols):
            cx0, cy0 = x0 + c * cw + t / 2, r * cl + t / 2
            cx1, cy1 = x0 + (c + 1) * cw - t / 2, (r + 1) * cl - t / 2
            if (r + c) % 2:  # pit: the plywood below
                if pipes and r in (1, 2):  # optional: a pipe lying across the pit
                    pipe((cx0 + 0.03, (cy0 + cy1) / 2), (cx0 + 0.03 + min(PIPE_L, cx1 - cx0 - 0.06), (cy0 + cy1) / 2), P_PIT)
                continue
            # deck: three stringers and the slats on them; slats along the course in even rows, across in odd
            mark("pallet", corners_of(cx0, cy0, P_PIT, cx1, cy1, P_DECK))
            z_s = P_DECK - SLAT_T
            along_y = r % 2 == 0
            span0, span1 = (cx0, cx1) if along_y else (cy0, cy1)  # the slats are spread over this
            sw = (span1 - span0 - (SLATS - 1) * 0.035) / SLATS
            for i in range(SLATS):
                s = span0 + i * (sw + 0.035)
                if along_y:
                    abox("slat", s, cy0, z_s, s + sw, cy1, P_DECK)
                else:
                    abox("slat", cx0, s, z_s, cx1, s + sw, P_DECK)
            for k in (0.0, 0.5, 1.0):  # stringers, across the slats
                if along_y:
                    y = cy0 + k * (cy1 - cy0 - 0.10)
                    abox("timber", cx0, y, P_PIT, cx1, y + 0.10, z_s)
                else:
                    x = cx0 + k * (cx1 - cx0 - 0.10)
                    abox("timber", x, cy0, P_PIT, x + 0.10, cy1, z_s)
    return dict(start=[round(ox + 0.25 * w, 3), -0.8, 90.0], goal=[round(ox + 0.75 * w, 3), round(l + 0.8, 3)],
                size_m=[w, l, WALL_H], note="in: near left half (a deck, 0.166 m up), out: far right half; pits 0.022 m, decks 0.166 m")


def sheet_texture(text, path):
    """A4 page in portrait: white, QR code in the middle with a 2 cm margin at the sides, like a printed sheet."""
    import qrcode
    from PIL import Image

    w, h = round(A4[0] * QR_PX_PER_M), round(A4[1] * QR_PX_PER_M)
    page = Image.new("L", (w, h), 255)
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=0)
    qr.add_data(text)
    qr.make(fit=True)
    side = w - 2 * round(0.02 * QR_PX_PER_M)
    code = qr.make_image(fill_color="black", back_color="white").get_image().convert("L").resize((side, side), Image.NEAREST)
    page.paste(code, ((w - side) // 2, (h - side) // 2))
    page.save(path)


def add_sheet(stage, sheet):
    """Textured quad; no collisions (paper)."""
    png = f"{sheet['name']}.png"
    sheet_texture(sheet["text"], os.path.join(OUT_DIR, png))
    mesh = UsdGeom.Mesh.Define(stage, f"/World/sheets/{sheet['name']}")
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, c)) for c in sheet["corners"]])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    path = f"/World/Looks/{sheet['name']}"
    mat = UsdShade.Material.Define(stage, path)
    reader = UsdShade.Shader.Define(stage, f"{path}/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, f"{path}/tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{png}")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surf = UsdShade.Shader.Define(stage, f"{path}/Shader")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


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


def tiles(ox):
    """The CAD model as it is: it already has the way in (near left half) and the way out (far right half)."""
    tris = load_obj(os.path.join(OUT_DIR, "src", "tiles.obj"))
    lo = tris.reshape(-1, 3).min(0)
    extra.setdefault("tiles", []).append(tris - np.array([lo[0] - ox, lo[1], lo[2]]))
    w, l = T_SIZE
    # openings in CAD x: -5..115 cm at the near end, 115..235 cm at the far end; the model starts at x = -21 cm
    return dict(start=[round(ox + 0.76, 3), -0.8, 90.0], goal=[round(ox + 1.96, 3), round(l + 0.8, 3)],
                size_m=[w, l, WALL_H], note="in: near left half, out: far right half; floor 0.12 m, panels tilted 14 deg")


# The courses touch end to end. A 0.40 m strip of concrete between them (first version) made a trench
# shorter than the robot, between a 16.6 cm pallet deck and the 10 cm K-rails floor: the robot got stuck in it
# (2026-12-06, model_5400 of the corridor fine-tuning: 8 of 10 stuck there).
CORRIDOR_GAP = 0.0
CORRIDOR_ORDER = ("pallets", "krails", "tiles")
# Waypoints through every course, in its own frame: (side, y) with side -1 = middle of the left half,
# +1 = middle of the right half, y from the near end [m]. They go round the half-width partitions in an S.
ROUTE = {
    "pallets": [(-1, 0.6), (+1, 4.6), (+1.03, 4.95)],
    # K-rails: one smooth left arc from the pallet deck across the right V rail, crossing it at a right angle
    # (copied from the two robots that got through). Turning on the spot there fails: across the deck edge
    # the policy does not turn, and crossing the rail at a shallow angle it gets stuck on it (2026-12-06).
    "krails": [(+1.18, 0.32), (+0.55, 0.77), (-0.39, 0.97), (-1, 1.15), (-1, 1.6), (+1, 3.25), (+1, 4.0), (-1, 4.55), (-1, 4.88)],
    # tiles: the partitions of this course are the other way round (first one closes the LEFT half at
    # y 1.4, second one the right half at y 3.9); points in the middle of plates, not on the seams
    "tiles": [(-1, 0.3), (-1.35, 0.49), (+0.49, 1.04), (+0.49, 1.74), (-1.35, 2.84), (-1.35, 4.24), (+0.49, 4.74), (+1, 5.28)],
}


def shifted(build, ox, oy, *a):
    """Build a course at (ox, 0) and move everything it added by oy along y."""
    nb, ns, no, ne = len(boxes), len(sheets), len(objects), {k: len(v) for k, v in extra.items()}
    place = build(ox, *a)
    for b in boxes[nb:]:
        b["centre"][1] += oy
    for o in objects[no:]:
        o["corners"] = [[c[0], round(c[1] + oy, 4), c[2]] for c in o["corners"]]
    for sh in sheets[ns:]:
        sh["corners"] = [(c[0], c[1] + oy, c[2]) for c in sh["corners"]]
    for k, v in extra.items():
        for i in range(ne.get(k, 0), len(v)):
            v[i] = v[i] + np.array([0.0, oy, 0.0])
    place["start"][1] = round(place["start"][1] + oy, 3)
    place["goal"][1] = round(place["goal"][1] + oy, 3)
    return place


def corridor(pipes):
    """pallets -> krails -> tiles along +y, centred on x = 0. Returns the route and the far end y."""
    size = {"pallets": P_SIZE, "krails": K_SIZE, "tiles": T_SIZE}
    build = {"pallets": lambda ox: pallets(ox, pipes), "krails": lambda ox: krails(ox, end_walls=CORRIDOR_GAP > 0), "tiles": tiles}
    half = max(v[0] for v in size.values()) / 2
    y, route = 0.0, {}
    for i, name in enumerate(CORRIDOR_ORDER):
        w, l = size[name]
        route[name] = shifted(build[name], -w / 2, y)
        route[name]["waypoints"] = [[round(side * w / 4, 3), round(y + yy, 3)] for side, yy in ROUTE[name]]
        y += l
        if i < len(CORRIDOR_ORDER) - 1 and CORRIDOR_GAP > 0:  # fenced gap to the next course
            picket_wall(-half, y, -half, y + CORRIDOR_GAP, +1)
            picket_wall(half, y, half, y + CORRIDOR_GAP, -1)
            y += CORRIDOR_GAP
    first, last = route[CORRIDOR_ORDER[0]], route[CORRIDOR_ORDER[-1]]
    places = {
        "start": first["start"],
        "checkpoints": [{"course": n, "way_in": [route[n]["start"][0], round(route[n]["start"][1] + 0.8, 3)],
                         "way_out": [route[n]["goal"][0], round(route[n]["goal"][1] - 0.8, 3)]} for n in CORRIDOR_ORDER],
        "goal": last["goal"],
        "route": [wp for n in CORRIDOR_ORDER for wp in route[n]["waypoints"]] + [last["goal"][:2]],
        "course_ends": {n: route[n]["waypoints"][-1][1] for n in CORRIDOR_ORDER},
        "length_m": round(y, 3),
    }
    return places, half, y


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pipes", action="store_true", help="Put a pipe across the two middle pits of the pallet course.")
    parser.add_argument("--layout", choices=["row", "corridor"], default="row")
    parser.add_argument("--plain", action="store_true", help="Plain colours instead of the photo textures.")
    parser.add_argument("--pallet-h", type=float, help="Other height of a pallet [m] (CAD: 0.144), to find what a policy can climb.")
    parser.add_argument("--suffix", default="", help="Added to the names of the output files, e.g. _h10: a variant next to the real scene.")
    args = parser.parse_args()
    if args.pallet_h:
        global PALLET_H, P_DECK
        PALLET_H, P_DECK = args.pallet_h, P_PIT + args.pallet_h

    if args.layout == "corridor":
        places, half, y_end = corridor(args.pipes)
        abox("concrete", -half - 3, -3, -0.2, half + 3, y_end + 3, 0.0)
        hall = (-half - HALL, -HALL, half + HALL, y_end + HALL)
        out_name, places_name = f"corridor{args.suffix}.usdc", f"corridor{args.suffix}.json"
    else:
        places = {"krails": krails(0.0)}
        x_p = K_SIZE[0] + GAP
        x_t = x_p + P_SIZE[0] + GAP
        places["pallets"] = pallets(x_p, args.pipes)
        places["tiles"] = tiles(x_t)
        x_end, y_end = x_t + T_SIZE[0], max(K_SIZE[1], P_SIZE[1], T_SIZE[1])
        abox("concrete", -3, -3, -0.2, x_end + 3, y_end + 3, 0.0)
        hall = (-HALL, -HALL, x_end + HALL, y_end + HALL)
        out_name, places_name = f"arena{args.suffix}.usdc", f"places{args.suffix}.json"

    stage = Usd.Stage.CreateNew(os.path.join(OUT_DIR, out_name))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    total = 0
    if not args.plain:
        fetch_textures()
    rng = np.random.default_rng(7)  # places of the boards on the textures: the same in every build
    for name, (colour, rough) in MATERIALS.items():
        mine = [b for b in boxes if b["material"] == name]
        parts = [box_tris(b) for b in mine] + extra.get(name, [])
        if not parts:
            continue
        tris = np.concatenate(parts)
        total += len(tris)
        mat, tile, grain = (material(stage, name, colour, rough), None, None) if args.plain else textured(stage, name, colour, rough)
        uv = None
        if tile:
            uv = np.concatenate([box_uv(b, tile, grain, rng) for b in mine] + [planar_uv(t, tile, grain) for t in extra.get(name, [])])
        add_mesh(stage, f"/World/{name}", tris, mat, collide=name != "qr", uv=uv)
        if name == "concrete" and tile:
            # the hall floor around the slab: only drawn (2 mm lower, no collider), so that the slab does not
            # look like a platform; the slab itself stays the same collider as before
            x0, y0, x1, y1 = hall
            floor = np.array([[[x0, y0, -0.002], [x1, y0, -0.002], [x1, y1, -0.002]], [[x0, y0, -0.002], [x1, y1, -0.002], [x0, y1, -0.002]]])
            add_mesh(stage, "/World/hall_floor", floor, mat, collide=False, uv=planar_uv(floor, tile, grain))
            ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            walls = np.array([t for a, b in zip(ring, ring[1:]) for t in (
                [[*a, 0.0], [*b, 0.0], [*b, HALL_H]], [[*a, 0.0], [*b, HALL_H], [*a, HALL_H]])])
            mesh = add_mesh(stage, "/World/hall_walls", walls, material(stage, "hall_wall", (0.78, 0.78, 0.76), 0.9), collide=False)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    for sheet in sheets:
        add_sheet(stage, sheet)
    dome = UsdLux.DomeLight.Define(stage, "/World/sky")
    dome.CreateIntensityAttr(DOME)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(SUN)
    sun.CreateAngleAttr(3.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 20.0, 0.0))
    stage.GetRootLayer().Save()

    tag = ("" if args.layout == "row" else "_corridor") + args.suffix
    with open(os.path.join(OUT_DIR, places_name), "w") as f:
        json.dump({"frame": "scene", "note": "start = x, y, heading [m, deg] on the concrete in front of the way in; goal = x, y behind the way out; made by scenes/arena.py", "places": places}, f, indent=1)
    with open(os.path.join(OUT_DIR, f"sheets{tag}.json"), "w") as f:
        json.dump({"note": "A4 sheets with QR codes: text and corners of the printed side [m]", "sheets": sheets}, f, indent=1)
    for sheet in sheets:
        mark("QR code", sheet["corners"])
    with open(os.path.join(OUT_DIR, f"objects{tag}.json"), "w") as f:
        json.dump({"note": "obstacles by name, corner points [m]: what a camera detector would report; made by scenes/arena.py", "objects": objects}, f)
    with open(os.path.join(OUT_DIR, f"boxes{tag}.json"), "w") as f:
        json.dump({"note": "every box of the scene: centre [m], size (along, across, height) [m], yaw [deg]", "boxes": boxes}, f)
    print(f"{OUT_DIR}/{out_name}: {len(boxes)} boxes, {total} triangles")
    print(json.dumps(places))


if __name__ == "__main__":
    main()
