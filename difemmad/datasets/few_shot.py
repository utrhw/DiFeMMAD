"""Few-shot sampling: build the <target>/<class>/train/good/ subset folders.

Re-running against the same target APPENDS (start index = existing files);
use a fresh target dir for independent draws.
"""

import random
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

ALLOWED_EXTS = (".png", ".jpg", ".jpeg")


def sample_images_mvtec3d(source_root: Path, target_root: Path, num_samples: int,
                          deterministic: bool = False) -> None:
    """train/good/{rgb, xyz} pairs (+ normals, + z when the source has them)."""
    target_root.mkdir(parents=True, exist_ok=True)

    for category_dir in filter(Path.is_dir, source_root.iterdir()):
        cat_name = category_dir.name
        candidate = category_dir / "train" / "good"
        rgb_c, xyz_c = candidate / "rgb", candidate / "xyz"
        normals_c = candidate / "normals"
        z_c = candidate / "z"
        if not (rgb_c.is_dir() and xyz_c.is_dir()):
            print(f"[skip] {cat_name}: no rgb/xyz dirs under {candidate}")
            continue
        normals_dir = normals_c if normals_c.is_dir() else None
        z_dir = z_c if z_c.is_dir() else None

        rgb_files = sorted(p for p in rgb_c.iterdir()
                           if p.is_file() and p.suffix.lower() in ALLOWED_EXTS)
        pairs: List[Tuple[Path, Path, Optional[Path], Optional[Path]]] = []
        for rgb_p in rgb_files:
            xyz_p = xyz_c / (rgb_p.stem + ".tiff")
            if not xyz_p.is_file():
                continue
            normals_p = (normals_dir / (rgb_p.stem + rgb_p.suffix.lower())) if normals_dir else None
            if normals_dir is not None and (normals_p is None or not normals_p.is_file()):
                continue
            z_p = (z_dir / (rgb_p.stem + ".tiff")) if z_dir else None
            if z_dir is not None and (z_p is None or not z_p.is_file()):
                print(f"[warn] {cat_name}/{rgb_p.stem}: z/ present but no matching tiff, skipping")
                continue
            pairs.append((rgb_p, xyz_p, normals_p, z_p))
        if not pairs:
            print(f"[skip] {cat_name}: no matching xyz files found")
            continue

        k = len(pairs) if num_samples == -1 else min(num_samples, len(pairs))
        if deterministic:
            selected = pairs[:k]
        else:
            random.shuffle(pairs)
            selected = pairs[:k]

        good_dir = target_root / cat_name / "train" / "good"
        dest_rgb, dest_xyz = good_dir / "rgb", good_dir / "xyz"
        dest_normals = good_dir / "normals" if normals_dir else None
        dest_z = good_dir / "z" if z_dir else None
        dest_rgb.mkdir(parents=True, exist_ok=True)
        dest_xyz.mkdir(parents=True, exist_ok=True)
        if dest_normals:
            dest_normals.mkdir(parents=True, exist_ok=True)
        if dest_z:
            dest_z.mkdir(parents=True, exist_ok=True)

        start_idx = len([p for p in dest_rgb.iterdir()
                         if p.is_file() and p.suffix.lower() in ALLOWED_EXTS])
        for i, (rgb_src, xyz_src, normals_src, z_src) in enumerate(selected):
            new_base = f"{start_idx + i:03d}"
            shutil.copy2(rgb_src, dest_rgb / (new_base + rgb_src.suffix.lower()))
            shutil.copy2(xyz_src, dest_xyz / (new_base + xyz_src.suffix.lower()))
            if dest_normals:
                shutil.copy2(normals_src, dest_normals / (new_base + normals_src.suffix.lower()))
            if dest_z:
                shutil.copy2(z_src, dest_z / (new_base + z_src.suffix.lower()))

        print(f"[ok] {cat_name}: copied {k}/{len(pairs)} shots (rgb+xyz"
              + ("+normals" if dest_normals else "") + ("+z" if dest_z else "") + ")")


def sample_images_eyecandies(source_root: Path, target_root: Path, num_samples: int,
                             split: str = "train", deterministic: bool = False) -> None:
    """Few-shot subsets per numeric prefix (rgb_0..5 / depth / normals)."""
    num_lights = 6

    for category_dir in filter(Path.is_dir, source_root.iterdir()):
        cat_name = category_dir.name
        data_dir = category_dir / split / "data"
        if not data_dir.is_dir():
            print(f"[skip] {cat_name}: not a dir '{data_dir}'")
            continue

        prefixes: List[str] = sorted({
            p.name.split("_image_0")[0]
            for p in data_dir.iterdir()
            if p.suffix.lower() in ALLOWED_EXTS
            and p.name.endswith("_image_0" + p.suffix.lower())
        })
        if not prefixes:
            print(f"[skip] {cat_name}: no *_image_0 files under '{data_dir}'")
            continue

        k = len(prefixes) if num_samples == -1 else min(num_samples, len(prefixes))
        if deterministic:
            selected = prefixes[:k]
        else:
            random.shuffle(prefixes)
            selected = prefixes[:k]

        good_dir = target_root / cat_name / "train" / "good"
        dest_lights = [good_dir / f"rgb_{i}" for i in range(num_lights)]
        dest_depth, dest_normals = good_dir / "depth", good_dir / "normals"
        for d in dest_lights + [dest_depth, dest_normals]:
            d.mkdir(parents=True, exist_ok=True)

        start_idx = len([p for p in dest_lights[0].iterdir()
                         if p.is_file() and p.suffix.lower() in ALLOWED_EXTS])
        for i, prefix in enumerate(selected):
            new_base = f"{start_idx + i:03d}"
            depth_src = data_dir / f"{prefix}_depth.png"
            normals_src = data_dir / f"{prefix}_normals.png"
            if not depth_src.is_file() or not normals_src.is_file():
                print(f"[warn] {cat_name}/{prefix}: missing depth or normals, skipping")
                continue
            shutil.copy2(depth_src, dest_depth / f"{new_base}_depth.png")
            shutil.copy2(normals_src, dest_normals / f"{new_base}_normals.png")
            for light_idx in range(num_lights):
                img_src = data_dir / f"{prefix}_image_{light_idx}.png"
                if img_src.is_file():
                    shutil.copy2(img_src,
                                 dest_lights[light_idx] / f"{new_base}_image_{light_idx}.png")

        print(f"[ok] {cat_name}: copied {k}/{len(prefixes)} shots")
