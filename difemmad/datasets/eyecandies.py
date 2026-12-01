"""EyeCandies layout plugin.

Train:  root/<cls>/train/good/{rgb_<idx>/*.png, depth/*.png, normals/<sub>/*,
        fg/<prefix>.png}
Test:   source/<cls>/test_public/data/  (flat; labels from *_metadata.yaml)

Files sharing a numeric prefix belong to one sample:  <prefix>_image_<idx>.png,
<prefix>_depth.png, <prefix>_normals.png, <prefix>_mask.png. `rgb_index` picks
the lighting view used as the RGB input.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

import yaml

CLASSNAMES = [
    "CandyCane", "ChocolateCookie", "ChocolatePraline", "Confetto", "GummyBear",
    "HazelnutTruffle", "LicoriceSandwich", "Lollipop", "Marshmallow",
    "PeppermintCandy",
]

DEFECT_KEYS = ("bumps", "dents", "colors", "normals")


def metadata_label(metadata_path: str) -> str:
    """Label from a *_metadata.yaml: "good", defect keys joined by "_",
    or "good" when the file is missing/unparseable."""
    try:
        with open(metadata_path) as f:
            meta = yaml.safe_load(f) or {}
    except Exception:
        return "good"
    if not meta.get("anomalous", 0):
        return "good"
    kinds = [k for k in DEFECT_KEYS if meta.get(f"anomalous_{k}", 0)]
    return "_".join(kinds) if kinds else "anomaly"


class Eyecandies:
    name = "eyecandies"
    classnames = CLASSNAMES

    @staticmethod
    def collect_train(root, *, classnames: Optional[Sequence[str]] = None,
                      rgb_index: int = 4, normals_subdir: str = "normals",
                      use_fg_mask: bool = False, fg_dir: str = "fg",
                      require_normals: bool = False) -> List[tuple]:
        del require_normals
        filter_set = set(classnames) if classnames else None
        entries: List[tuple] = []
        for cls_dir in sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root, p))):
            if filter_set is not None and cls_dir not in filter_set:
                continue
            good_dir = os.path.join(root, cls_dir, "train", "good")
            rgb_dir = os.path.join(good_dir, f"rgb_{rgb_index}")
            depth_dir = os.path.join(good_dir, "depth")
            normals_dir = os.path.join(good_dir, normals_subdir)
            fg_base = os.path.join(good_dir, fg_dir) if use_fg_mask else None
            if not (os.path.isdir(rgb_dir) and os.path.isdir(depth_dir)):
                continue
            has_normals = os.path.isdir(normals_dir)
            rgbsuffix = f"_image_{rgb_index}"
            for rgb_p in sorted(os.listdir(rgb_dir)):
                rgb_path = os.path.join(rgb_dir, rgb_p)
                if not os.path.isfile(rgb_path) or rgbsuffix not in rgb_p:
                    continue
                prefix = rgb_p.split(rgbsuffix)[0]
                if not prefix:
                    continue
                ext = os.path.splitext(rgb_p)[1].lower()
                if not os.path.isfile(os.path.join(depth_dir, prefix + "_depth" + ext)):
                    continue
                normals_path = os.path.join(normals_dir, prefix + "_normals" + ext) if has_normals else None
                if has_normals and not os.path.isfile(normals_path):
                    continue
                fg_path = os.path.join(fg_base, prefix + ".png") if fg_base else None
                entries.append((rgb_path, normals_path, cls_dir, fg_path))
        return entries

    @staticmethod
    def collect_test(source, classname: str, *, rgb_index: int = 4,
                     normals_subdir: str = "normals") -> List[tuple]:
        del normals_subdir  # test-public flat dirs have no normals_<sub> variants
        test_root = os.path.join(source, classname, "test_public", "data")
        if not os.path.isdir(test_root):
            raise FileNotFoundError(f"No Eyecandies test dir: {test_root}")
        data_dir = Path(test_root)

        rgbsuffix = f"_image_{rgb_index}"
        prefixes = sorted({
            p.name.split(rgbsuffix)[0]
            for p in data_dir.iterdir()
            if p.name.endswith(f"{rgbsuffix}{p.suffix.lower()}")
        })

        groups: dict = {}
        for prefix in prefixes:
            img_path = os.path.join(test_root, f"{prefix}_image_{rgb_index}.png")
            depth_path = os.path.join(test_root, f"{prefix}_depth.png")
            normals_path = os.path.join(test_root, f"{prefix}_normals.png")
            mask_path = os.path.join(test_root, f"{prefix}_mask.png")
            if not all(os.path.isfile(p) for p in (img_path, depth_path, normals_path, mask_path)):
                continue
            anomaly_name = metadata_label(os.path.join(test_root, f"{prefix}_metadata.yaml"))
            key = anomaly_name if anomaly_name else "good"
            groups.setdefault(key, []).append((img_path, mask_path, normals_path))

        rows: List[tuple] = []
        for anomaly in sorted(groups.keys()):
            for img_path, mask_path, normals_path in groups[anomaly]:
                rows.append((classname, anomaly, img_path, mask_path, normals_path))
        return rows
