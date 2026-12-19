"""Delivery scene "hub": a small one-floor building made of plain shapes, for the delivery demo.

    IsaacLab/.venv/bin/python -I scenes/hub.py            # writes assets/hub/hub.usdc and assets/hub/places.json
    IsaacLab/.venv/bin/python -I scenes/hub.py --plain    # the same building with plain shapes only

Furniture and plants are models from the public NVIDIA Omniverse asset library (benches, chairs, tables,
cabinets, recycling bins, palm, yucca); they are downloaded into assets/Assets/ on the first run (about
400 MB). Each of them gets a plain invisible shape for collisions. Walls, glass, doors, the shop shelves and
the counter are always plain shapes. With --plain nothing is downloaded and the furniture is plain shapes too.

Plan (metres, x to the east, y to the north, the building is 32 x 24):

    y 24 +----------------------+--------------+---------------------+
         |  SHOP                |   LOUNGE     |   201 lab           |
         |  shelves   counter   |  (open to    |                     |
         |        till | robot  |   the hall)  |                     |
    y 16 +--glass front--[door]-+              +[door]==glass========+
         |                                                           |
         |  home >    benches   bins  (palm)   benches     HALL 10 m |
         |                                                           |
    y  6 +[door]==glass=======+[door]==glass=======+[door]==glass====+
         |   101 office       |   102 meeting      |   103 classroom |
    y  0 +--------------------+--------------------+-----------------+
         x 0                                                      x 32

The shop has three rows of shelves, wall shelves and a counter. People queue at the till (white frame on
the floor); the robot has its own pickup bay at the far end of the counter, behind a rail: a marked place
under a green gate where it waits while the order is put on its back.
Rooms have a wooden door at the edge, swung wide open, and a glass partition with frosted bands to the hall.
Every room has a coloured pad behind its door: the place where the robot drops the order.
Everything has collisions; there is no ceiling (light comes from the sky), so the plan is visible from above.
"""

import json
import math
import os
import random
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockout import add_mesh, box, material  # noqa: E402

USE_LIB = "--plain" not in sys.argv
_A, _W = "Assets/ArchVis/", "Assets/DigitalTwin/Assets/Warehouse/Facilities/Recycling/SquareRecyclingContainer_A/"
# Library models: file, the direction its front faces in its own frame [deg] (the library is in cm, z up).
LIB = {
    "palm": ("Assets/Vegetation/Plant_Tropical/Golden_Malay_Palm.usd", 0),  # 3.2 m tall
    "yucca": (_A + "Residential/Plants/YuccaCane.usd", 0),  # potted
    "bench": (_A + "Commercial/Seating/WillowBench.usd", -90),  # backless, 1.40 x 0.46
    "bench_back": (_A + "Commercial/Seating/WaitingBench.usd", -90),  # 1.77 x 0.66
    "sofa": (_A + "Commercial/Seating/Kettle_Seat.usd", -90),  # high back, 1.50 x 0.62
    "coffee_table": (_A + "Commercial/Tables/Kettle.usd", -90),  # 1.70 x 0.52
    "chair_office": (_A + "Residential/Furniture/Chairs/Chair_Desk.usd", 90),
    "chair_class": (_A + "Commercial/Seating/Stackable.usd", -90),
    "chair_meeting": (_A + "Commercial/Seating/Waiting.usd", -90),
    "desk": (_A + "Commercial/Tables/Willow.usd", -90),  # 1.40 x 0.76, 0.76 high
    "meeting_table": (_A + "Commercial/Conference/Boat.usd", -90),  # 2.41 x 1.10
    "high_table": (_A + "Commercial/Tables/OakTableLarge.usd", -90),  # 3.00 x 0.90, 1.01 high
    "cabinet": (_A + "Commercial/Storage/WhiteHome03.usd", -90),  # 1.00 x 0.45, 1.80 high
    "bin_1": (_W + "SquareRecyclingContainer_A01_01.usd", -90),
    "bin_2": (_W + "SquareRecyclingContainer_A02_01.usd", -90),
    "bin_3": (_W + "SquareRecyclingContainer_A03_01.usd", -90),
}
PROXY = False  # while True, everything that is put becomes an invisible collision shape
lib_items: list[tuple] = []


def lib(name, x, y, face=None, yaw=None, fit=(1.0, 1.0, 1.0), z=0.0):
    """Place a library model: its front looks along `face` [deg] (or give the yaw directly);
    fit = scale along the model's own width, depth and height."""
    yaw = face - LIB[name][1] if yaw is None else yaw
    lib_items.append((name, x, y + OY, z, yaw, fit))


class proxy:
    """with proxy(): ... -- the plain shapes put inside stand in for a library model (collisions only)."""

    def __enter__(self):
        global PROXY
        self.before, PROXY = PROXY, USE_LIB

    def __exit__(self, *exc):
        global PROXY
        PROXY = self.before

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT, "assets", "hub")

SIZE_X, SIZE_Y = 32.0, 24.0
CORRIDOR = (6.0, 16.0)  # y range of the hall (the wide corridor)
WALL_T = 0.15  # wall thickness
WALL_H = 3.0
DOOR_H = 2.1
SILL, WINDOW_TOP = 0.9, 2.4
SOUTH_ROOMS = ["101", "102", "103"]
ROOM_W = SIZE_X / len(SOUTH_ROOMS)  # width of the rooms on the south side
DOOR_W = 1.2  # room doors
DOOR_EDGE = 0.35  # from the side wall of a room to its door
GLAZE_TOP = 2.6  # top of the glass partitions
FROST_BANDS = ((0.75, 1.2), (1.3, 1.36), (1.46, 1.52))  # frosted stripes on the glass, z ranges
OY = 0.0  # y offset added to everything that is put or placed (to write a zone in its own coordinates)

groups: dict[str, list[np.ndarray]] = {}


def put(group, tris):
    tris = np.asarray(tris, dtype=float)
    if PROXY:
        group = "collider"
    if OY:
        tris = tris + np.array([0.0, OY, 0.0])
    groups.setdefault(group, []).append(tris)


def cylinder(x, y, z0, z1, r0, r1=None, n=20):
    """Triangles of a (tapered) cylinder with caps."""
    r1 = r0 if r1 is None else r1
    a = np.linspace(0, 2 * math.pi, n + 1)
    lo = np.stack([x + r0 * np.cos(a), y + r0 * np.sin(a), np.full(n + 1, z0)], axis=1)
    hi = np.stack([x + r1 * np.cos(a), y + r1 * np.sin(a), np.full(n + 1, z1)], axis=1)
    c0, c1 = np.array([x, y, z0]), np.array([x, y, z1])
    tris = []
    for i in range(n):
        tris += [[lo[i], lo[i + 1], hi[i + 1]], [lo[i], hi[i + 1], hi[i]], [c0, lo[i + 1], lo[i]], [c1, hi[i], hi[i + 1]]]
    return np.array(tris)


def wall(axis, fixed, a, b, openings=()):
    """Wall along `axis` ('x' or 'y') at the other coordinate = fixed, from a to b.
    openings: (start, end, kind), kind = door (open up to DOOR_H) | window (glass above a sill) | glazed (office glass partition) | open."""

    def piece(group, s, e, z0, z1, t=WALL_T):
        if e - s < 1e-6:
            return
        if axis == "x":
            put(group, box(s, fixed - t / 2, z0, e, fixed + t / 2, z1))
        else:
            put(group, box(fixed - t / 2, s, z0, fixed + t / 2, e, z1))

    pos = a
    for s, e, kind in sorted(openings):
        piece("wall", pos, s, 0.0, WALL_H)
        if kind == "door":
            piece("wall", s, e, DOOR_H, WALL_H)
        elif kind == "window":
            piece("wall", s, e, 0.0, SILL)
            piece("glass", s, e, SILL, WINDOW_TOP, 0.03)
            piece("wall", s, e, WINDOW_TOP, WALL_H)
        elif kind == "glazed":
            glazed(axis, fixed, s, e)
        pos = e
    piece("wall", pos, b, 0.0, WALL_H)


def desk(x, y, along="x", w=1.4, d=0.7):
    """Desk with a monitor. Plain version: solid sides (thin legs are invisible to a lidar)."""
    sx, sy = (w, d) if along == "x" else (d, w)
    put("dark", box(x - 0.25, y - 0.02, 0.76, x + 0.25, y + 0.02, 1.1) if along == "x" else box(x - 0.02, y - 0.25, 0.76, x + 0.02, y + 0.25, 1.1))
    if USE_LIB:
        lib("desk", x, y, yaw=0 if along == "x" else 90, fit=(w / 1.4, d / 0.76, 1.0))
    with proxy():
        put("wood", box(x - sx / 2, y - sy / 2, 0.72, x + sx / 2, y + sy / 2, 0.76))
        if along == "x":
            put("white", box(x - sx / 2, y - sy / 2, 0, x - sx / 2 + 0.04, y + sy / 2, 0.72))
            put("white", box(x + sx / 2 - 0.04, y - sy / 2, 0, x + sx / 2, y + sy / 2, 0.72))
            put("white", box(x - sx / 2, y - 0.02, 0.2, x + sx / 2, y + 0.02, 0.72))
        else:
            put("white", box(x - sx / 2, y - sy / 2, 0, x + sx / 2, y - sy / 2 + 0.04, 0.72))
            put("white", box(x - sx / 2, y + sy / 2 - 0.04, 0, x + sx / 2, y + sy / 2, 0.72))
            put("white", box(x - 0.02, y - sy / 2, 0.2, x + 0.02, y + sy / 2, 0.72))


def table(name, x0, y0, x1, y1, size, h, n=1):
    """n library tables in a row filling the footprint (size = the model's own length, depth, height);
    plain version: a white block with a wooden top."""
    along_x = (x1 - x0) >= (y1 - y0)
    length, depth = ((x1 - x0), (y1 - y0)) if along_x else ((y1 - y0), (x1 - x0))
    for i in range(n if USE_LIB else 0):
        c = (i + 0.5) * length / n
        fit = (length / n / size[0], depth / size[1], h / size[2])
        lib(name, x0 + c if along_x else (x0 + x1) / 2, (y0 + y1) / 2 if along_x else y0 + c, yaw=0 if along_x else 90, fit=fit)
    with proxy():
        put("white", box(x0 + 0.05, y0 + 0.05, 0, x1 - 0.05, y1 - 0.05, h - 0.04)), put("wood", box(x0, y0, h - 0.04, x1, y1, h))


def chair(x, y, back="n", kind="office"):
    if USE_LIB:
        lib(f"chair_{kind}", x, y, face={"n": -90, "s": 90, "e": 180, "w": 0}[back])
    with proxy():
        put("dark", box(x - 0.18, y - 0.18, 0.0, x + 0.18, y + 0.18, 0.42))
        put("fabric", box(x - 0.23, y - 0.23, 0.42, x + 0.23, y + 0.23, 0.48))
        dx, dy = {"n": (0, 0.2), "s": (0, -0.2), "e": (0.2, 0), "w": (-0.2, 0)}[back]
        if dx:
            put("fabric", box(x + dx - 0.03, y - 0.23, 0.48, x + dx + 0.03, y + 0.23, 0.95))
        else:
            put("fabric", box(x - 0.23, y + dy - 0.03, 0.48, x + 0.23, y + dy + 0.03, 0.95))


def cabinet(x0, y0, x1, y1, h=1.8, face=None):
    """Cabinets side by side filling the footprint; they open towards `face` [deg]
    (default: west when the row runs along y, north when it runs along x)."""
    along_x = (x1 - x0) >= (y1 - y0)
    length, depth = ((x1 - x0), (y1 - y0)) if along_x else ((y1 - y0), (x1 - x0))
    face = (90 if along_x else 180) if face is None else face
    n = max(1, round(length))
    for i in range(n if USE_LIB else 0):
        c = (i + 0.5) * length / n
        lib("cabinet", x0 + c if along_x else (x0 + x1) / 2, (y0 + y1) / 2 if along_x else y0 + c, face=face,
            fit=(length / n / 1.0, depth / 0.45, h / 1.8))
    with proxy():
        put("white", box(x0, y0, 0, x1, y1, h))


def plant(x, y):
    if USE_LIB:
        lib("yucca", x, y, yaw=(x * 37 + y * 91) % 360)
    with proxy():
        put("pot", cylinder(x, y, 0.0, 0.45, 0.2, 0.26))
        put("leaf", cylinder(x, y, 0.45, 0.9, 0.2, 0.42 if not USE_LIB else 0.2, 12))
        if not USE_LIB:
            put("leaf", cylinder(x, y, 0.9, 1.45, 0.42, 0.08, 12))


def bench(x0, y0, x1, y1, face=None):
    """Benches in a row filling the footprint. With `face` [deg]: benches with a back, looking that way."""
    along_x = (x1 - x0) >= (y1 - y0)
    length = (x1 - x0) if along_x else (y1 - y0)
    name, size = ("bench", 1.4) if face is None else ("bench_back", 1.77)
    n = max(1, int((length + 0.3) / (size + 0.15)))
    for i in range(n if USE_LIB else 0):
        c = (i + 0.5) * length / n
        bx, by = (x0 + c, (y0 + y1) / 2) if along_x else ((x0 + x1) / 2, y0 + c)
        lib(name, bx, by, face=face) if face is not None else lib(name, bx, by, yaw=0 if along_x else 90)
    with proxy():
        put("wood", box(x0, y0, 0.0, x1, y1, 0.45))


PRODUCTS = ["prod_red", "prod_yellow", "prod_blue", "prod_green", "prod_white"]


def stock(rng, x0, x1, y0, y1, z, along="x"):
    """A row of product boxes standing on a shelf board whose top is at z; (x0..x1, y0..y1) is the board."""
    pos, end = (x0, x1) if along == "x" else (y0, y1)
    pos += 0.03
    while True:
        w = rng.uniform(0.12, 0.3)
        if pos + w > end - 0.03:
            break
        h = rng.uniform(0.15, 0.3)
        if rng.random() > 0.12:  # sometimes a gap
            b = box(pos, y0 + 0.04, z, pos + w, y1 - 0.04, z + h) if along == "x" else box(x0 + 0.04, pos, z, x1 - 0.04, pos + w, z + h)
            put(rng.choice(PRODUCTS), b)
        pos += w + 0.02


SHELF_LEVELS = (0.12, 0.52, 0.92, 1.32)


def gondola(rng, x0, x1, y, depth=0.7, h=1.7):
    """Two-sided shop shelf along x, centred on y."""
    put("shelf", box(x0, y - 0.02, 0, x1, y + 0.02, h))  # back panel
    put("shelf", box(x0, y - depth / 2, 0, x0 + 0.04, y + depth / 2, h))
    put("shelf", box(x1 - 0.04, y - depth / 2, 0, x1, y + depth / 2, h))
    put("shelf", box(x0, y - depth / 2, 0, x1, y + depth / 2, 0.1))  # plinth
    for z in SHELF_LEVELS:
        put("shelf", box(x0, y - depth / 2, z - 0.03, x1, y + depth / 2, z))
        stock(rng, x0 + 0.04, x1 - 0.04, y - depth / 2, y - 0.02, z)
        stock(rng, x0 + 0.04, x1 - 0.04, y + 0.02, y + depth / 2, z)


def wall_shelf(rng, x0, y0, x1, y1, along, h=2.0):
    """One-sided shelf standing against a wall; `along` is the direction it runs in."""
    put("shelf", box(x0, y0, 0, x1, y1, 0.1))
    for z in SHELF_LEVELS + (1.72,):
        put("shelf", box(x0, y0, z - 0.03, x1, y1, z))
        stock(rng, x0, x1, y0, y1, z, along)
    if along == "x":
        put("shelf", box(x0, y0, 0, x0 + 0.04, y1, h)), put("shelf", box(x1 - 0.04, y0, 0, x1, y1, h))
    else:
        put("shelf", box(x0, y0, 0, x1, y0 + 0.04, h)), put("shelf", box(x0, y1 - 0.04, 0, x1, y1, h))


places: dict[str, dict] = {}


def place(name, x, y, yaw_deg, title, colour=None, pad=0.9):
    """A named pose for navigation; with a colour also a pad painted on the floor."""
    places[name] = {"title": title, "x": round(x, 2), "y": round(y + OY, 2), "yaw_deg": yaw_deg}
    if colour:
        put(f"pad_{name}", box(x - pad / 2, y - pad / 2, 0.0, x + pad / 2, y + pad / 2, 0.004))
        PAD_COLOURS[f"pad_{name}"] = colour


PAD_COLOURS: dict[str, tuple] = {}
ROOM_COLOURS = {"101": (0.20, 0.45, 0.90), "102": (0.95, 0.75, 0.15), "103": (0.85, 0.30, 0.30), "201": (0.60, 0.35, 0.80)}


def glazed(axis, fixed, s, e):
    """Office glass partition: full-height glass with frosted bands, dark frame and posts."""
    def piece(group, a, b, z0, z1, t):
        put(group, box(a, fixed - t / 2, z0, b, fixed + t / 2, z1) if axis == "x" else box(fixed - t / 2, a, z0, fixed + t / 2, b, z1))

    piece("frame", s, e, 0.0, 0.1, 0.08), piece("frame", s, e, GLAZE_TOP - 0.06, GLAZE_TOP, 0.08)
    piece("glass", s, e, 0.1, GLAZE_TOP - 0.06, 0.02)
    for z0, z1 in FROST_BANDS:
        piece("frost", s, e, z0, z1, 0.03)
    n = max(1, round((e - s) / 1.6))
    for i in range(n + 1):
        x = s + (e - s) * i / n
        piece("frame", x - 0.03, x + 0.03, 0.0, GLAZE_TOP, 0.08)
    piece("wall", s, e, GLAZE_TOP, WALL_H, WALL_T)


def room_door(x_hinge, y_wall, into):
    """Wooden frame of a room door in a wall along x and its leaf swung wide open into the room:
    the leaf stands at 90 deg next to the side wall. The opening is x_hinge .. x_hinge + DOOR_W.
    into = +1: the room is to the north of the wall, -1: to the south."""
    x0, x1, t = x_hinge, x_hinge + DOOR_W, WALL_T
    put("door_wood", box(x0 - 0.05, y_wall - t / 2 - 0.01, 0, x0, y_wall + t / 2 + 0.01, DOOR_H))
    put("door_wood", box(x1, y_wall - t / 2 - 0.01, 0, x1 + 0.05, y_wall + t / 2 + 0.01, DOOR_H))
    put("door_wood", box(x0 - 0.05, y_wall - t / 2 - 0.01, DOOR_H, x1 + 0.05, y_wall + t / 2 + 0.01, DOOR_H + 0.05))
    ya, yb = sorted((y_wall + into * t / 2, y_wall + into * (t / 2 + DOOR_W - 0.05)))
    put("door_wood", box(x0 - 0.045, ya, 0.01, x0 - 0.005, yb, DOOR_H - 0.02))
    yh = y_wall + into * (t / 2 + DOOR_W - 0.18)  # handle
    put("dark", box(x0 - 0.005, yh - 0.06, 1.0, x0 + 0.04, yh + 0.06, 1.03))


def palm(x, y, height=3.4):
    """Palm in a round planter."""
    put("planter", cylinder(x, y, 0.0, 0.55, 0.7, 0.8, 24)), put("soil", cylinder(x, y, 0.55, 0.57, 0.68, 0.68, 24))
    if USE_LIB:
        lib("palm", x, y, yaw=20, z=0.5)
        with proxy():
            put("trunk", cylinder(x, y, 0.57, 2.2, 0.12, 0.1, 10))
        return
    put("trunk", cylinder(x, y, 0.57, height, 0.14, 0.08, 10))
    tris = []
    for k in range(11):
        a = 2 * math.pi * k / 11 + (0.3 if k % 2 else 0.0)
        length, droop = (1.9, 1.3) if k % 2 else (1.6, 0.6)
        d, side = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        prev = None
        for j in range(7):
            u = j / 6
            c = np.array([x, y, height]) + d * length * u + np.array([0, 0, 0.5 * math.sin(math.pi * u * 0.6) - droop * u * u])
            w = 0.26 * math.sin(math.pi * min(1.0, u + 0.12)) + 0.02
            cur = (c - side * w, c + side * w)
            if prev:
                tris += [[prev[0], prev[1], cur[1]], [prev[0], cur[1], cur[0]]]
            prev = cur
    put("leaf", np.array(tris))


def recycling(x, y):
    """Three bins in a row along x (paper, glass, plastic), their fronts to the south."""
    for i, name in enumerate(("bin_paper", "bin_glass", "bin_plastic")):
        bx = x + (i - 1) * 0.6
        if USE_LIB:
            lib(f"bin_{i + 1}", bx, y, face=-90)
        with proxy():
            put(name, box(bx - 0.22, y - 0.22, 0, bx + 0.22, y + 0.22, 0.85))
            put("dark", box(bx - 0.23, y - 0.23, 0.85, bx + 0.23, y + 0.23, 0.9))
            put("white", box(bx - 0.12, y - 0.235, 0.45, bx + 0.12, y - 0.225, 0.7))  # label plate, front side


def build():
    global OY
    rng = random.Random(7)
    c0, c1 = CORRIDOR
    t = WALL_T
    n_depth = SIZE_Y - c1  # depth of the north zones (shop, lounge, room 201)

    # ---- floors: one slab per zone, so every zone has its own colour
    put("floor_corridor", box(0, c0, -0.2, SIZE_X, c1, 0))
    put("floor_shop", box(0, c1, -0.2, 12, SIZE_Y, 0))
    put("floor_lounge", box(12, c1, -0.2, 20, SIZE_Y, 0))
    put("floor_room", box(20, c1, -0.2, SIZE_X, SIZE_Y, 0))
    put("floor_room", box(0, 0, -0.2, SIZE_X, c0, 0))
    put("floor_corridor", box(-1, -1, -0.2, SIZE_X + 1, 0, 0)), put("floor_corridor", box(-1, SIZE_Y, -0.2, SIZE_X + 1, SIZE_Y + 1, 0))
    put("floor_corridor", box(-1, 0, -0.2, 0, SIZE_Y, 0)), put("floor_corridor", box(SIZE_X, 0, -0.2, SIZE_X + 1, SIZE_Y, 0))
    # a darker band of tiles down the middle of the hall, where the benches stand
    put("line_band", box(3.0, (c0 + c1) / 2 - 1.2, 0.0, SIZE_X - 3.0, (c0 + c1) / 2 + 1.2, 0.003))

    # ---- outer walls, with windows
    wall("x", -t / 2, -t, SIZE_X + t, [(ROOM_W * i + 2.5, ROOM_W * (i + 1) - 2.0, "window") for i in range(len(SOUTH_ROOMS))])
    wall("x", SIZE_Y + t / 2, -t, SIZE_X + t, [(13.5, 18.5, "window"), (21.5, 30.5, "window")])
    wall("y", -t / 2, 0, SIZE_Y, [(c0 + 1.0, c1 - 1.0, "window")])
    wall("y", SIZE_X + t / 2, 0, SIZE_Y, [(c0 + 1.0, c1 - 1.0, "window")])

    # ---- hall walls: every room has its door at the edge and a glass partition along the rest
    south = []
    for i in range(len(SOUTH_ROOMS)):
        x0 = ROOM_W * i
        south += [(x0 + DOOR_EDGE, x0 + DOOR_EDGE + DOOR_W, "door"), (x0 + DOOR_EDGE + DOOR_W + 0.25, x0 + ROOM_W - 0.3, "glazed")]
        room_door(x0 + DOOR_EDGE, c0, -1)
    wall("x", c0, 0, SIZE_X, south)
    for i in range(1, len(SOUTH_ROOMS)):
        wall("y", ROOM_W * i, 0, c0 - t / 2)
    wall("x", c1, 0, SIZE_X, [
        (0.8, 8.6, "window"), (9.2, 10.8, "door"),  # shop: glass front and a wide doorway
        (12, 20, "open"),  # lounge
        (20 + DOOR_EDGE, 20 + DOOR_EDGE + DOOR_W, "door"), (20 + DOOR_EDGE + DOOR_W + 0.25, SIZE_X - 0.3, "glazed"),
    ])  # fmt: skip
    room_door(20 + DOOR_EDGE, c1, +1)
    wall("y", 12, c1 + t / 2, SIZE_Y, [(c1 + 4.0, c1 + 7.0, "window")])
    wall("y", 20, c1 + t / 2, SIZE_Y)
    for x in (12.0, 20.0):  # square columns where the lounge opens to the hall
        put("column", box(x - 0.25, c1 - 0.25, 0, x + 0.25, c1 + 0.25, WALL_H))

    # ---- the hall (y c0..c1): benches and a palm down the middle, recycling bins, plants, the robot's home
    mid = (c0 + c1) / 2
    palm(16.0, mid)
    for bx in (6.0, 10.2, 19.4, 23.6):
        bench(bx, mid - 0.25, bx + 2.4, mid + 0.25)
    bench(15.0, mid + 1.6, 17.0, mid + 2.05), bench(15.0, mid - 2.05, 17.0, mid - 1.6)
    recycling(13.4, mid)
    plant(28.5, mid)
    plant(31.3, c0 + 0.6), plant(31.3, c1 - 0.6), plant(0.7, c0 + 0.6), plant(0.7, c1 - 0.6)
    place("home", 1.8, mid, 0, "Home (robot parking)", (0.95, 0.55, 0.1), pad=1.2)
    place("hall", 16.0, c0 + 1.8, 180, "Hall, by the palm")

    # ---- everything north of the hall is written with y counted from the hall's north wall
    OY = c1

    # ---- shop (x 0..12, depth 8)
    for y in (2.2, 4.3, 6.4):
        gondola(rng, 1.3, 6.3, y)
    wall_shelf(rng, 0.08, 1.2, 0.5, 7.6, "y")
    wall_shelf(rng, 1.0, 7.5, 7.6, 7.92, "x")
    wall_shelf(rng, 8.4, 7.5, 11.8, 7.92, "x")  # behind the counter
    put("fridge", box(11.3, 4.6, 0, 11.92, 6.8, 2.0)), put("glow_blue", box(11.27, 4.7, 0.3, 11.3, 6.7, 1.9))
    plant(0.55, 0.55)
    # counter, L-shaped; its long side faces the door. West part: people (till). East end: the robot.
    put("counter", box(7.4, 3.3, 0, 11.6, 3.95, 0.95)), put("wood", box(7.35, 3.25, 0.95, 11.65, 4.0, 1.0))
    put("counter", box(7.4, 3.95, 0, 8.0, 5.6, 0.95)), put("wood", box(7.35, 3.95, 0.95, 8.05, 5.65, 1.0))
    put("dark", box(8.55, 3.45, 1.0, 9.0, 3.8, 1.3))  # till
    chair(8.8, 4.6, "n")
    # people queue here: a white frame on the floor in front of the till
    for qx0, qy0, qx1, qy1 in ((8.2, 1.9, 9.4, 1.94), (8.2, 3.0, 9.4, 3.04), (8.2, 1.9, 8.24, 3.04), (9.36, 1.9, 9.4, 3.04)):
        put("line_white", box(qx0, qy0, 0.004, qx1, qy1, 0.006))
    # robot pickup bay at the east end of the counter, fenced off from the queue by a rail
    px = 10.95
    put("gate", box(px - 0.7, 3.12, 0, px - 0.6, 3.3, 2.2)), put("gate", box(px + 0.6, 3.12, 0, px + 0.7, 3.3, 2.2))
    put("glow_green", box(px - 0.7, 3.1, 2.2, px + 0.7, 3.3, 2.5))
    put("gate", box(px - 0.45, 3.0, 0.9, px + 0.45, 3.3, 0.95))  # hand-over shelf sticking out of the counter
    put("gate", box(px - 0.86, 1.7, 0, px - 0.8, 3.3, 1.0))  # rail between the queue and the robot lane
    place("shop_pickup", px, 2.35, 90, "Shop, robot pickup bay", (0.15, 0.75, 0.3), pad=1.0)
    for sx in (-0.54, 0.5):  # yellow side lines of the bay
        put("line", box(px + sx, 1.8, 0.004, px + sx + 0.04, 2.9, 0.006))

    # ---- lounge (x 12..20, depth 8)
    bench(12.2, 1.6, 12.86, 5.4, face=0), bench(13.6, 7.2, 18.4, 7.86, face=-90), bench(19.14, 1.6, 19.8, 5.4, face=180)
    if USE_LIB:  # a coffee table between two high-backed sofas
        lib("coffee_table", 16.0, 4.6, yaw=0), lib("sofa", 16.0, 5.75, face=-90), lib("sofa", 16.0, 3.45, face=90)
        with proxy():
            put("wood", box(15.15, 4.34, 0, 16.85, 4.86, 0.4))
            put("fabric", box(15.25, 5.44, 0, 16.75, 6.06, 1.3)), put("fabric", box(15.25, 3.14, 0, 16.75, 3.76, 1.3))
    else:
        put("wood", cylinder(16.0, 5.0, 0.70, 0.74, 0.55)), put("white", cylinder(16.0, 5.0, 0.0, 0.70, 0.12))
        for a in (30, 150, 270):
            put("fabric", cylinder(16.0 + 0.9 * math.cos(math.radians(a)), 5.0 + 0.9 * math.sin(math.radians(a)), 0, 0.45, 0.19))
    put("fridge", box(19.2, 6.0, 0, 19.9, 7.0, 1.9)), put("glow_blue", box(19.17, 6.08, 0.5, 19.2, 6.92, 1.8))  # vending machine
    plant(12.5, 7.4), plant(19.5, 7.5)
    place("lounge", 16.0, 2.0, 90, "Lounge", (0.55, 0.55, 0.6))

    # ---- room 201, lab (x 20..32, depth 8)
    place("room_201", 20 + DOOR_EDGE + DOOR_W / 2, 1.7, 90, "Room 201, lab", ROOM_COLOURS["201"])
    table("high_table", 21.5, 7.05, 31.0, 7.9, (3.0, 0.9, 1.01), 0.94, n=3)  # bench along the wall
    for ix in (23.0, 27.4):  # two islands
        table("high_table", ix, 3.4, ix + 2.6, 4.6, (3.0, 0.9, 1.01), 0.94)
        chair(ix + 0.7, 5.1, "n", "class"), chair(ix + 1.9, 2.9, "s", "class")
    desk(30.6, 1.6, "y"), chair(29.9, 1.6, "w")
    cabinet(31.45, 3.0, 31.9, 6.0), plant(31.4, 0.6)
    OY = 0.0

    # ---- rooms on the south side: the pad is straight behind the door
    for i, name in enumerate(SOUTH_ROOMS):
        x0 = ROOM_W * i
        place(f"room_{name}", x0 + DOOR_EDGE + DOOR_W / 2, c0 - 1.7, -90, f"Room {name}", ROOM_COLOURS[name])
        cabinet(x0 + ROOM_W - 0.6, 3.0, x0 + ROOM_W - 0.15, 5.4), plant(x0 + ROOM_W - 0.6, 0.6)
        if name == "102":  # meeting room
            table("meeting_table", x0 + 3.2, 2.4, x0 + 7.6, 3.6, (2.41, 1.1, 0.84), 0.76, n=2)
            for cx in np.linspace(x0 + 3.8, x0 + 7.0, 4):
                chair(cx, 1.8, "s", "meeting"), chair(cx, 4.2, "n", "meeting")
        elif name == "103":  # classroom: rows of desks facing the teacher's desk at the east wall
            for dx in (2.6, 4.4, 6.2):
                for dy in (1.3, 3.0, 4.6):
                    desk(x0 + dx, dy, "y", 1.2, 0.6), chair(x0 + dx - 0.6, dy, "w", "class")
            desk(x0 + 8.6, 3.0, "y"), chair(x0 + 9.3, 3.0, "e")
        else:  # office
            desk(x0 + 3.4, 1.3), chair(x0 + 3.4, 2.0, "n"), desk(x0 + 6.4, 1.3), chair(x0 + 6.4, 2.0, "n")
            desk(x0 + 8.4, 4.2, "y"), chair(x0 + 7.7, 4.2, "w")
            cabinet(x0 + 0.2, 0.2, x0 + 1.8, 0.65)

    # ---- coloured plates over the doors, on the hall side
    for i, name in enumerate(SOUTH_ROOMS):
        s = ROOM_W * i + DOOR_EDGE
        put(f"sign_{name}", box(s, c0 + t / 2, DOOR_H + 0.15, s + DOOR_W, c0 + t / 2 + 0.03, DOOR_H + 0.5))
    put("sign_201", box(20 + DOOR_EDGE, c1 - t / 2 - 0.03, DOOR_H + 0.15, 20 + DOOR_EDGE + DOOR_W, c1 - t / 2, DOOR_H + 0.5))
    put("glow_green", box(9.2, c1 - t / 2 - 0.03, DOOR_H + 0.1, 10.8, c1 - t / 2, DOOR_H + 0.5))


MATERIALS = {
    # name: (colour, roughness, opacity, emissive)
    "wall": ((0.90, 0.89, 0.86), 0.9, 1, None), "column": ((0.55, 0.57, 0.6), 0.7, 1, None),
    "glass": ((0.75, 0.88, 0.92), 0.1, 0.25, None),
    "floor_corridor": ((0.62, 0.63, 0.65), 0.5, 1, None), "floor_shop": ((0.80, 0.74, 0.62), 0.5, 1, None),
    "floor_lounge": ((0.58, 0.44, 0.30), 0.6, 1, None), "floor_room": ((0.36, 0.42, 0.50), 0.9, 1, None),
    "wood": ((0.70, 0.52, 0.33), 0.5, 1, None), "white": ((0.92, 0.92, 0.92), 0.6, 1, None),
    "dark": ((0.12, 0.12, 0.14), 0.5, 1, None), "fabric": ((0.20, 0.30, 0.45), 0.9, 1, None),
    "pot": ((0.72, 0.40, 0.28), 0.8, 1, None), "leaf": ((0.18, 0.50, 0.22), 0.8, 1, None),
    "shelf": ((0.83, 0.84, 0.86), 0.4, 1, None), "counter": ((0.16, 0.32, 0.30), 0.5, 1, None),
    "fridge": ((0.85, 0.87, 0.90), 0.3, 1, None), "gate": ((0.15, 0.55, 0.28), 0.5, 1, None),
    "line": ((0.95, 0.80, 0.10), 0.5, 1, None), "line_white": ((0.97, 0.97, 0.97), 0.5, 1, None),
    "line_band": ((0.50, 0.51, 0.54), 0.5, 1, None),
    "frame": ((0.15, 0.16, 0.18), 0.4, 1, None), "frost": ((0.95, 0.97, 0.98), 0.9, 0.8, None),
    "door_wood": ((0.55, 0.36, 0.20), 0.5, 1, None), "planter": ((0.80, 0.80, 0.78), 0.7, 1, None),
    "soil": ((0.25, 0.18, 0.12), 0.9, 1, None), "trunk": ((0.45, 0.33, 0.20), 0.9, 1, None),
    "bin_paper": ((0.15, 0.40, 0.80), 0.5, 1, None), "bin_glass": ((0.20, 0.60, 0.30), 0.5, 1, None),
    "bin_plastic": ((0.95, 0.78, 0.10), 0.5, 1, None), "collider": ((1.0, 0.0, 1.0), 0.5, 1, None),
    "glow_green": ((0.1, 0.9, 0.3), 0.5, 1, (0.1, 0.9, 0.3)), "glow_blue": ((0.5, 0.8, 1.0), 0.3, 1, (0.4, 0.7, 1.0)),
    "prod_red": ((0.85, 0.20, 0.18), 0.5, 1, None), "prod_yellow": ((0.95, 0.80, 0.20), 0.5, 1, None),
    "prod_blue": ((0.20, 0.40, 0.80), 0.5, 1, None), "prod_green": ((0.25, 0.65, 0.35), 0.5, 1, None),
    "prod_white": ((0.93, 0.93, 0.90), 0.5, 1, None),
}  # fmt: skip


def main():
    build()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "hub.usdc")
    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    for name, colour in ROOM_COLOURS.items():
        MATERIALS[f"sign_{name}"] = (colour, 0.5, 1, colour)
    for name, colour in PAD_COLOURS.items():
        MATERIALS[name] = (colour, 0.4, 1, None)
    total = 0
    for name, parts in groups.items():
        colour, roughness, opacity, emissive = MATERIALS[name]
        mat = material(stage, name, colour, roughness, opacity)
        if emissive:
            UsdShade.Shader(stage.GetPrimAtPath(f"/World/Looks/{name}/Shader")).CreateInput(
                "emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))  # fmt: skip
        tris = np.concatenate(parts)
        total += len(tris)
        # pads, lines and signs are paint: nothing to bump into
        mesh = add_mesh(stage, f"/World/{name}", tris, mat, collide=not name.startswith(("pad_", "line", "sign_", "glow_")))
        if name == "collider":
            UsdGeom.Imageable(mesh).MakeInvisible()

    if lib_items:
        import fetch_asset

        seen: set[str] = set()
        for key, _ in LIB.values():
            fetch_asset.fetch(key, seen)
        print(f"library models: {len(lib_items)} placed, {fetch_asset.download.bytes / 1e6:.0f} MB downloaded now")
    for i, (name, x, y, z, yaw, fit) in enumerate(lib_items):
        holder = UsdGeom.Xform.Define(stage, f"/World/lib/{name}_{i:03d}")
        holder.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        holder.AddRotateZOp().Set(float(yaw))
        holder.AddScaleOp().Set(Gf.Vec3f(0.01 * fit[0], 0.01 * fit[1], 0.01 * fit[2]))  # the library is in cm
        ref = stage.DefinePrim(f"/World/lib/{name}_{i:03d}/model")
        ref.GetReferences().AddReference(os.path.relpath(os.path.join(PROJECT, "assets", LIB[name][0]), OUT_DIR))

    dome = UsdLux.DomeLight.Define(stage, "/World/sky")
    dome.CreateIntensityAttr(600.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(900.0)
    sun.CreateAngleAttr(3.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 25.0, 0.0))
    stage.GetRootLayer().Save()

    with open(os.path.join(OUT_DIR, "places.json"), "w") as f:
        json.dump({"frame": "scene", "note": "poses in scene coordinates [m, deg]; made by scenes/hub.py", "places": places}, f, indent=1)
    print(f"{out}: {SIZE_X:g} x {SIZE_Y:g} m, {total} triangles in {len(groups)} meshes, {os.path.getsize(out) / 1e6:.1f} MB")
    print("places:", ", ".join(places))


if __name__ == "__main__":
    main()
