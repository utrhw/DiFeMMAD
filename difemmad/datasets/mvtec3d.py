"""MVTec 3D-AD layout plugin.

Train:  root/<cls>/train/good/{rgb/*, xyz/*.tiff, normals/<sub>/*, fg/<stem>.png}
Test:   source/<cls>/test/<defect>/{rgb/*, xyz/*.tiff, gt/*, normals/<sub>/*}

The .tiff point clouds are part of the SAMPLE SELECTION (one rgb entry per
existing rgb/tiff pair) but are not read; all consumers are 2D pipelines.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

CLASSNAMES = [
    "bagel", "cable_gland", "carrot", "cookie", "dowel",
    "foam", "peach", "potato", "rope", "tire",
]


class MVTec3D:
    name = "mvtec3d"
    classnames = CLASSNAMES

    @staticmethod
    def collect_train(root, *, classnames: Optional[Sequence[str]] = None,
                      rgb_index: int = 0, normals_subdir: str = "normals",
                      use_fg_mask: bool = False, fg_dir: str = "fg",
                      require_normals: bool = False) -> List[tuple]:
        del rgb_index, require_normals  # single rgb view; normals guard is in TrainDataset
        filter_set = set(classnames) if classnames else None
        entries: List[tuple] = []
        for cls_dir in sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root, p))):
            if filter_set is not None and cls_dir not in filter_set:
                continue
            good_dir = os.path.join(root, cls_dir, "train", "good")
            rgb_dir = os.path.join(good_dir, "rgb")
            xyz_dir = os.path.join(good_dir, "xyz")
            normals_dir = os.path.join(good_dir, normals_subdir)
            fg_base = os.path.join(good_dir, fg_dir) if use_fg_mask else None
            if not (os.path.isdir(rgb_dir) and os.path.isdir(xyz_dir)):
                continue
            has_normals = os.path.isdir(normals_dir)
            for rgb_p in sorted(os.listdir(rgb_dir)):
                rgb_path = os.path.join(rgb_dir, rgb_p)
                if not os.path.isfile(rgb_path):
                    continue
                stem, ext = os.path.splitext(rgb_p)
                if not os.path.isfile(os.path.join(xyz_dir, stem + ".tiff")):
                    continue
                normals_path = os.path.join(normals_dir, stem + ext.lower()) if has_normals else None
                if has_normals and not os.path.isfile(normals_path):
                    continue
                fg_path = os.path.join(fg_base, stem + ".png") if fg_base else None
                entries.append((rgb_path, normals_path, cls_dir, fg_path))
        return entries

    @staticmethod
    def collect_test(source, classname: str, *, rgb_index: int = 0,
                     normals_subdir: str = "normals") -> List[tuple]:
        del rgb_index
        classpath = os.path.join(source, classname, "test")
        if not os.path.isdir(classpath):
            raise FileNotFoundError(f"No test dir: {classpath}")

        imgpaths, maskpaths, normalspaths = {}, {}, {}
        for anomaly in os.listdir(classpath):
            anomaly_path = os.path.join(classpath, anomaly)
            rgb_dir = os.path.join(anomaly_path, "rgb")
            xyz_dir = os.path.join(anomaly_path, "xyz")
            gt_dir = os.path.join(anomaly_path, "gt")
            normals_dir = os.path.join(anomaly_path, normals_subdir)
            has_normals = os.path.isdir(normals_dir)
            if not os.path.isdir(rgb_dir):
                continue
            rgb_files = sorted(
                f for f in os.listdir(rgb_dir)
                if os.path.isfile(os.path.join(rgb_dir, f))
                and os.path.isfile(os.path.join(xyz_dir, os.path.splitext(f)[0] + ".tiff"))
            )
            imgpaths[anomaly] = [os.path.join(rgb_dir, f) for f in rgb_files]
            if has_normals:
                normalspaths[anomaly] = [
                    os.path.join(normals_dir, os.path.splitext(f)[0] + os.path.splitext(f)[1].lower())
                    for f in rgb_files
                ]
            else:
                normalspaths[anomaly] = [None] * len(rgb_files)
            maskpaths[anomaly] = [
                os.path.join(gt_dir, f) for f in sorted(os.listdir(gt_dir))
            ] if os.path.isdir(gt_dir) else []

        rows: List[tuple] = []
        for anomaly in sorted(imgpaths.keys()):
            img_list, mask_list, normals_list = imgpaths[anomaly], maskpaths[anomaly], normalspaths[anomaly]
            for i, image_path in enumerate(img_list):
                mask_path = mask_list[i] if mask_list else None
                rows.append((classname, anomaly, image_path, mask_path, normals_list[i]))
        return rows
