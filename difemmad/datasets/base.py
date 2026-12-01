"""Datasets and collates shared by all dataset plugins.

A plugin owns ONLY the on-disk layout: it enumerates entries (train) and
resolves (image, mask, normals, anomaly) tuples per test index. Everything
RNG-related (transforms) and the load/collate logic lives here, so all
datasets share one pipeline and a new dataset cannot diverge in augmentation
behavior.

Train path returns batchable dataclasses (`collate_train`), evaluation path
dict-style samples with all metadata the evaluators need (`collate_test`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL
import torch
from torch.utils.data import DataLoader, Dataset

from difemmad.config import resolve_repo_relative
from difemmad.datasets.samplers import EpochShuffleSampler, PadToBatchSampler
from difemmad.datasets.transforms import (
    JointGeometricTransform,
    build_base_transform,
    build_rgb_transform,
    resize_nearest,
)

TrainEntry = Tuple[str, Optional[str], str, Optional[str]]  # (rgb, normals, classname, fg)


@dataclass
class TrainSample:
    image: torch.Tensor
    normals: torch.Tensor
    classname: str
    path: str
    fg_mask: Optional[torch.Tensor] = None


@dataclass
class TrainBatch:
    image: torch.Tensor                       # [B, 3, H, W]
    normals: torch.Tensor                     # [B, 3, H, W]
    classname: List[str]
    path: List[str]
    fg_mask: Optional[torch.Tensor] = None    # [B, 1, H, W]


@dataclass
class TestSample:
    image: torch.Tensor                       # [3, H, W]
    normals: torch.Tensor
    mask: torch.Tensor                        # [1, H, W]
    classname: str
    anomaly: str
    is_anomaly: int
    image_name: str
    image_path: str
    mask_native: Optional[torch.Tensor] = None
    mask_size: Optional[Tuple[int, int]] = None


def _stack_or_none(values, dim=0):
    return torch.stack(values, dim=dim) if values and values[0] is not None else None


def collate_train(batch: List[TrainSample]) -> TrainBatch:
    return TrainBatch(
        image=torch.stack([s.image for s in batch]),
        normals=torch.stack([s.normals for s in batch]),
        classname=[s.classname for s in batch],
        path=[s.path for s in batch],
        fg_mask=_stack_or_none([s.fg_mask for s in batch]),
    )


def collate_test(batch: List[TestSample]) -> List[TestSample]:
    """Evaluation batches are lists of samples; the per-class evaluation loops
    iterate samples and only batch images for backbone/predictor forwards."""
    return list(batch)


class TrainDataset(Dataset):
    """Few-shot training dataset over a plugin's layout.

    Geometric augs run coherently on RGB + normals (+ fg mask) using the
    global RNG transcript; missing fg mask files map to all-foreground.
    """

    def __init__(self, entries: Sequence[TrainEntry], resize: int = 518,
                 require_normals: bool = False, use_fg_mask: bool = False,
                 fg_dir: str = "fg", **aug_kwargs):
        if require_normals and any(e[1] is None for e in entries):
            raise ValueError(
                "modality_mode=rgb_normals requires a normals file per sample "
                "(require_normals=true); found a sample without one.")
        self.entries: List[TrainEntry] = list(entries)
        self.resize = int(resize)
        self.require_normals = bool(require_normals)
        self.use_fg_mask = bool(use_fg_mask)
        self.fg_dir = fg_dir

        self.geometric = JointGeometricTransform(
            p_orient=aug_kwargs.get("p_orient", 0.3),
            use_hflip=aug_kwargs.get("use_hflip", False),
            use_vflip=aug_kwargs.get("use_vflip", False),
            use_rotate90=aug_kwargs.get("use_rotate90", False),
        )
        self.transform = build_rgb_transform(
            self.resize,
            use_color_jitter=aug_kwargs.get("use_color_jitter", False),
            use_gray=aug_kwargs.get("use_gray", False),
            use_blur=aug_kwargs.get("use_blur", False),
            p_appear=aug_kwargs.get("p_appear", 0.3),
        )

    @classmethod
    def from_plugin(cls, plugin, root, classnames: Optional[Sequence[str]] = None, **options) -> "TrainDataset":
        entries = plugin.collect_train(resolve_repo_relative(root), classnames=classnames, **options)
        return cls(entries, **{k: v for k, v in options.items()
                               if k in ("resize", "require_normals", "use_fg_mask", "fg_dir")},
                   **{k: v for k, v in options.items()
                      if k not in ("resize", "require_normals", "use_fg_mask", "fg_dir")})

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index) -> TrainSample:
        rgb_path, normals_path, classname, fg_path = self.entries[index]

        image = PIL.Image.open(rgb_path).convert("RGB")
        normals = None
        if normals_path is not None:
            normals = PIL.Image.open(normals_path).convert("RGB")

        fg_mask = None
        if self.use_fg_mask:
            if fg_path is not None and os.path.isfile(fg_path):
                fg_mask = np.asarray(PIL.Image.open(fg_path).convert("L"), dtype=np.uint8) > 0
            else:
                fg_mask = np.ones((image.size[1], image.size[0]), dtype=bool)

        if normals is not None:
            out = self.geometric(image, normals, mask=fg_mask)
        else:
            out = self.geometric(image, mask=fg_mask)

        if self.use_fg_mask:
            image, fg_mask = out[0], out[-1]
            normals = out[1] if normals is not None else None
        else:
            image = out[0]
            normals = out[1] if normals is not None else None

        image = self.transform(image)
        if normals is not None:
            normals = self.transform(normals)
        else:
            # Placeholder so batches collate; never consumed in rgb mode.
            normals = torch.zeros_like(image)

        fg_mask_out = None
        if self.use_fg_mask:
            fg_np = fg_mask.astype(np.float32)[:, :, None]
            fg_r = resize_nearest(fg_np, target_height=self.resize, target_width=self.resize)
            fg_mask_out = (fg_r > 0.5).float()

        return TrainSample(image=image, normals=normals, classname=classname,
                           path=rgb_path, fg_mask=fg_mask_out)


class TestDataset(Dataset):
    """Evaluation dataset: RGB + normals + GT mask (+ optional native mask)."""

    def __init__(self, rows, resize: int = 518, mask_native: bool = False):
        # rows: list of (classname, anomaly, image_path, mask_path, normals_path)
        self.rows: List[tuple] = [tuple(r) for r in rows]
        self.resize = int(resize)
        self.mask_native = bool(mask_native)

        from torchvision import transforms as tv_transforms
        self.transform_img = tv_transforms.Compose(build_base_transform(resize))
        self.transform_mask = tv_transforms.Compose([
            tv_transforms.Resize((resize, resize)),
            tv_transforms.ToTensor(),
        ])
        self.transform_mask_native = tv_transforms.Compose([tv_transforms.ToTensor()])

    @property
    def imagesize(self):
        return (3, self.resize, self.resize)

    @classmethod
    def from_plugin(cls, plugin, source, classname: str, rgb_index: int = 0,
                    normals_subdir: str = "normals", resize: int = 518,
                    mask_native: bool = False) -> "TestDataset":
        rows = plugin.collect_test(resolve_repo_relative(source), classname,
                                   rgb_index=rgb_index, normals_subdir=normals_subdir)
        return cls(rows, resize=resize, mask_native=mask_native)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx) -> TestSample:
        classname, anomaly, image_path, mask_path, normals_path = self.rows[idx]

        image = PIL.Image.open(image_path).convert("RGB")
        image = self.transform_img(image)

        if normals_path is not None:
            normals = self.transform_img(PIL.Image.open(normals_path).convert("RGB"))
        else:
            normals = torch.zeros([3, self.resize, self.resize])

        if mask_path is not None:
            mask = self.transform_mask(PIL.Image.open(mask_path).convert("L"))
        else:
            mask = torch.zeros([1, self.resize, self.resize])

        sample = TestSample(
            image=image,
            normals=normals,
            mask=mask,
            classname=classname,
            anomaly=anomaly,
            is_anomaly=int(anomaly not in ("good", "ok")),
            image_name="/".join(image_path.split("/")[-4:]),
            image_path=image_path,
        )

        if self.mask_native:
            if mask_path is not None:
                mask_native = self.transform_mask_native(PIL.Image.open(mask_path).convert("L"))
                h, w = mask_native.shape[-2:]
            else:
                with PIL.Image.open(image_path) as im:
                    ow, oh = im.size
                h, w = oh, ow
                mask_native = torch.zeros([1, h, w])
            sample.mask_native = mask_native
            sample.mask_size = (int(h), int(w))

        return sample


def build_dataloader(dataset: Dataset, batch_size: int, shuffle_seed: int = 0,
                     num_workers: int = 0, pin_mem: bool = True,
                     test: bool = False) -> DataLoader:
    """Train loaders pad short few-shot sets to one full batch and otherwise
    follow the deterministic per-epoch shuffle; test loaders keep insertion
    order. num_workers > 0 reseeds worker RNG state (faster, different aug
    transcript); the published runs use 0."""
    if test:
        return DataLoader(dataset, batch_size=1, shuffle=False, pin_memory=pin_mem,
                          drop_last=False, num_workers=num_workers,
                          collate_fn=collate_test)

    if len(dataset) < batch_size:
        sampler: torch.utils.data.Sampler = PadToBatchSampler(dataset, batch_size=batch_size)
    else:
        sampler = EpochShuffleSampler(dataset, seed=shuffle_seed)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, pin_memory=pin_mem,
                      drop_last=False, num_workers=num_workers,
                      persistent_workers=(num_workers > 0),
                      collate_fn=collate_train)
