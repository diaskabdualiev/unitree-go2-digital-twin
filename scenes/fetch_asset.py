"""Download USD assets from the public NVIDIA Omniverse asset library together with everything they need
(referenced layers, MDL materials, textures) into assets/, keeping the folder layout of the library.

    IsaacLab/.venv/bin/python -I scenes/fetch_asset.py Assets/ArchVis/Commercial/Seating/WaitingBench.usd [more ...]

Prints size, units, up axis and bounding box of every asset. Files already on disk are not downloaded again.
"""

import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

from pxr import Usd, UsdGeom, UsdUtils

BUCKET = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJECT, "assets")
MDL_TEXTURE = re.compile(r'texture_2d\(\s*"([^"]+)"')


def download(key):
    """Returns the local path, or None when the library has no such file."""
    path = os.path.join(ROOT, key)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        urllib.request.urlretrieve(BUCKET + urllib.parse.quote(key), path + ".part")
    except urllib.error.HTTPError:
        return None
    os.replace(path + ".part", path)
    download.bytes += os.path.getsize(path)
    return path


download.bytes = 0


def fetch(key, seen):
    if key in seen:
        return
    seen.add(key)
    path = download(key)
    if path is None:
        print(f"  missing in the library: {key}")
        return
    ext = os.path.splitext(key)[1].lower()
    deps = []
    if ext in (".usd", ".usda", ".usdc"):
        deps = [d for group in UsdUtils.ExtractExternalReferences(path) for d in group]
    elif ext == ".mdl":
        with open(path, errors="replace") as f:
            deps = MDL_TEXTURE.findall(f.read())
    for dep in deps:
        if "://" in dep or dep.startswith("/") or not dep or "<UDIM>" in dep:
            continue
        fetch(os.path.normpath(os.path.join(os.path.dirname(key), dep)), seen)


def main():
    for key in sys.argv[1:]:
        before, seen = download.bytes, set()
        fetch(key, seen)
        stage = Usd.Stage.Open(os.path.join(ROOT, key))
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
        lo, hi = box.GetMin(), box.GetMax()
        print(f"{key}: {len(seen)} files, +{(download.bytes - before) / 1e6:.1f} MB, up={UsdGeom.GetStageUpAxis(stage)} "
              f"unit={UsdGeom.GetStageMetersPerUnit(stage):g} m, default={stage.GetDefaultPrim().GetPath()}, "
              f"box=({lo[0]:.2f},{lo[1]:.2f},{lo[2]:.2f})..({hi[0]:.2f},{hi[1]:.2f},{hi[2]:.2f})", flush=True)


if __name__ == "__main__":
    main()
