#!/usr/bin/env python
"""Surface-normal PNGs from MVTec 3D-AD organized xyz clouds.

Grid central-difference normals (the fast default). Requires: tifffile, numpy,
Pillow, tqdm. Operating on a dataset copy: pass --in-place only on folders you
own a backup of.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import tifffile
except ImportError as err:  # pragma: no cover
    raise SystemExit("tifffile is required: pip install tifffile") from err


def normals_from_cloud(cloud: np.ndarray) -> np.ndarray:
    """[H, W, 3] organized cloud -> unit-normal map [H, W, 3] (RGB-encoded)."""
    h, w, _ = cloud.shape
    dx = np.zeros((h, w, 3), dtype=np.float32)
    dy = np.zeros((h, w, 3), dtype=np.float32)
    dx[:, 1:-1] = cloud[:, 2:] - cloud[:, :-2]
    dy[1:-1, :] = cloud[2:, :] - cloud[:-2, :]
    n = np.cross(dx, dy, axis=-1)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.clip(norm, 1e-8, None)
    n = np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return n


def process(root: Path, in_place: bool) -> int:
    tiffs = sorted(root.rglob("xyz/*.tiff"))
    if not tiffs:
        raise SystemExit(f"no xyz/*.tiff under {root}")
    for tiff in tqdm(tiffs, desc="normals"):
        cloud = tifffile.imread(tiff).astype(np.float32)
        n = normals_from_cloud(cloud)
        out_path = (tiff.parent.parent / "normals" /
                    (tiff.stem + ".png")) if in_place else (tiff.parent / "normals" / (tiff.stem + ".png"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(n).save(out_path)
    return len(tiffs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="dataset root with <cls>/<split>/xyz")
    ap.add_argument("--in-place", action="store_true",
                    help="write normals into the existing structure (sibling of xyz)")
    args = ap.parse_args()
    n = process(Path(args.root), args.in_place)
    print(f"processed {n} clouds")


if __name__ == "__main__":
    main()
