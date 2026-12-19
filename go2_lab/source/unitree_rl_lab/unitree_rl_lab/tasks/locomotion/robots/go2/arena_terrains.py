"""Sub-terrains that look like the Physical AI Championship courses (scenes/arena.py), for training.

Each one is random within its kind, so the policy learns the kind of obstacle and not one course:
  pallet_grid   chequerboard of slatted pallet decks and pits (the "pallets" course)
  rails         timbers lying on the floor at random angles, raised plywood floors (the "krails" course)
  tilted_tiles  a grid of plates tilted in random directions at random heights (the "tiles" course)
Heights grow with the difficulty (terrain curriculum). Every sub-terrain is an 8 x 8 m square with a flat
platform in the middle, where the robots spawn. Functions follow the Isaac Lab sub-terrain interface:
f(difficulty, cfg) -> (list of trimesh meshes, origin).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass

GROUND_T = 0.5  # thickness of the ground slab under every sub-terrain [m]


def _box(size, centre, yaw=0.0, roll=0.0, pitch=0.0):
    t = trimesh.transformations.euler_matrix(roll, pitch, yaw, "sxyz")
    t[:3, 3] = centre
    return trimesh.creation.box(size, t)


def _ground(cfg):
    return _box((cfg.size[0], cfg.size[1], GROUND_T), (cfg.size[0] / 2, cfg.size[1] / 2, -GROUND_T / 2))


def _lerp(r, d):
    return r[0] + d * (r[1] - r[0])


def _rng(cfg):
    return np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))


# ---------------------------------------------------------------- pallets
def pallet_grid_terrain(difficulty: float, cfg: PalletGridTerrainCfg):
    rng = _rng(cfg)
    h = _lerp(cfg.deck_height_range, difficulty)  # top of a deck above the pits
    c = cfg.cell + rng.uniform(-0.15, 0.15)
    meshes = [_ground(cfg)]
    n = int(np.ceil(cfg.size[0] / c)) + 1
    off = rng.uniform(0, c, 2)
    mid = np.array(cfg.size) / 2
    parity = rng.integers(0, 2)
    slat_t, frame_t = 0.022, 0.04
    for i in range(-1, n):
        for j in range(-1, n):
            x0, y0 = off[0] + i * c - c, off[1] + j * c - c
            x1, y1 = x0 + c, y0 + c
            x0c, y0c, x1c, y1c = max(x0, 0), max(y0, 0), min(x1, cfg.size[0]), min(y1, cfg.size[1])
            if x1c - x0c < 0.05 or y1c - y0c < 0.05:
                continue
            # frame timbers along two edges of every cell (together they make the grid), top level with decks
            for (fx0, fy0, fx1, fy1) in ((x0c, y0c, x1c, min(y0c + frame_t, y1c)), (x0c, y0c, min(x0c + frame_t, x1c), y1c)):
                if _near(mid, (fx0 + fx1) / 2, (fy0 + fy1) / 2, cfg.platform_width):
                    continue
                meshes.append(_box((fx1 - fx0, fy1 - fy0, h), ((fx0 + fx1) / 2, (fy0 + fy1) / 2, h / 2)))
            if (i + j + parity) % 2:
                continue  # pit
            if _near(mid, (x0c + x1c) / 2, (y0c + y1c) / 2, cfg.platform_width + c / 2):
                continue
            # deck: solid block up to the slats, then slats with gaps (a foot can slip into a gap)
            meshes.append(_box((x1c - x0c, y1c - y0c, h - slat_t), ((x0c + x1c) / 2, (y0c + y1c) / 2, (h - slat_t) / 2)))
            along_y = rng.random() < 0.5
            span0, span1 = (x0c, x1c) if along_y else (y0c, y1c)
            k = 7
            gap = rng.uniform(0.02, 0.05)
            sw = (span1 - span0 - (k - 1) * gap) / k
            if sw <= 0.02:
                continue
            for s in range(k):
                a = span0 + s * (sw + gap)
                if along_y:
                    meshes.append(_box((sw, y1c - y0c, slat_t), (a + sw / 2, (y0c + y1c) / 2, h - slat_t / 2)))
                else:
                    meshes.append(_box((x1c - x0c, sw, slat_t), ((x0c + x1c) / 2, a + sw / 2, h - slat_t / 2)))
    return meshes, np.array([mid[0], mid[1], 0.0])


def _near(mid, x, y, w):
    return abs(x - mid[0]) < w / 2 and abs(y - mid[1]) < w / 2


@configclass
class PalletGridTerrainCfg(SubTerrainBaseCfg):
    function: Callable = pallet_grid_terrain
    deck_height_range: tuple[float, float] = MISSING
    cell: float = 1.3
    platform_width: float = 1.6


# ---------------------------------------------------------------- rails
def rails_terrain(difficulty: float, cfg: RailsTerrainCfg):
    rng = _rng(cfg)
    rh = _lerp(cfg.rail_height_range, difficulty)
    fh = _lerp(cfg.floor_height_range, difficulty)
    meshes = [_ground(cfg)]
    mid = np.array(cfg.size) / 2
    # raised plywood floors: rectangles the robot steps up onto and down from
    for _ in range(rng.integers(2, 5)):
        w, l = rng.uniform(1.5, 3.0, 2)
        cx, cy = rng.uniform(0, cfg.size[0]), rng.uniform(0, cfg.size[1])
        if _near(mid, cx, cy, cfg.platform_width + max(w, l)):
            continue
        meshes.append(_box((w, l, fh), (cx, cy, fh / 2)))
    # timbers: straight lines at random angles, many crossing (V and X patterns of the course)
    for _ in range(int(_lerp((6, 16), difficulty))):
        length = rng.uniform(1.2, 4.0)
        yaw = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(0, cfg.size[0]), rng.uniform(0, cfg.size[1])
        if _near(mid, cx, cy, cfg.platform_width):
            continue
        width = rng.uniform(0.06, 0.10)
        top = rh
        meshes.append(_box((length, width, top), (cx, cy, top / 2), yaw=yaw))
    return meshes, np.array([mid[0], mid[1], 0.0])


@configclass
class RailsTerrainCfg(SubTerrainBaseCfg):
    function: Callable = rails_terrain
    rail_height_range: tuple[float, float] = MISSING
    floor_height_range: tuple[float, float] = (0.03, 0.12)
    platform_width: float = 1.6


# ---------------------------------------------------------------- tilted tiles
def tilted_tiles_terrain(difficulty: float, cfg: TiltedTilesTerrainCfg):
    rng = _rng(cfg)
    ang = np.radians(_lerp(cfg.angle_range_deg, difficulty))
    lift = _lerp(cfg.lift_range, difficulty)
    t = cfg.tile
    meshes = [_ground(cfg)]
    mid = np.array(cfg.size) / 2
    n = int(cfg.size[0] / t)
    for i in range(n):
        for j in range(n):
            cx, cy = (i + 0.5) * t, (j + 0.5) * t
            if _near(mid, cx, cy, cfg.platform_width):
                continue
            a = rng.uniform(0.3, 1.0) * ang
            axis = rng.integers(0, 4)  # which edge stays low
            roll, pitch = [(a, 0), (-a, 0), (0, a), (0, -a)][axis]
            base = rng.uniform(0, lift)
            # thick plate, tilted about its centre; its top surface at the centre is at base + rise/2
            rise = t * np.tan(a)
            thick = 0.6
            zc = base + rise / 2 - thick / 2 / np.cos(a)
            meshes.append(_box((t - 0.02, t - 0.02, thick), (cx, cy, zc), roll=roll, pitch=pitch))
    return meshes, np.array([mid[0], mid[1], 0.0])


@configclass
class TiltedTilesTerrainCfg(SubTerrainBaseCfg):
    function: Callable = tilted_tiles_terrain
    angle_range_deg: tuple[float, float] = MISSING
    lift_range: tuple[float, float] = (0.0, 0.06)
    tile: float = 0.6
    platform_width: float = 1.6
