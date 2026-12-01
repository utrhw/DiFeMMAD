"""Dataset transforms: joint geometric augmentation, radiometric RGB pipeline,
and nearest-neighbor resizing of per-pixel arrays such as foreground masks.

Partially derived from FoundAD's dataset transforms (MIT License;
Copyright (c) 2026 FoundAD authors, https://github.com/ymxlzgy/FoundAD).

The joint transform draws from the GLOBAL python `random` module: augmentation,
synthesis and sampler draws share one RNG transcript per process, and the
published runs depend on that exact sequence. Keep draw counts and order
stable when editing.
"""

import random

import numpy as np
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class JointGeometricTransform:
    """One coherent geometric op on RGB, normals and the GT/fg mask."""

    def __init__(self, p_orient: float = 0.3, use_hflip: bool = True,
                 use_vflip: bool = True, use_rotate90: bool = True):
        self.p_orient = p_orient
        candidates = []
        if use_hflip:
            candidates.append("hflip")
        if use_vflip:
            candidates.append("vflip")
        if use_rotate90:
            candidates.append("rot90")
            candidates.append("rot270")
        self.candidates = candidates

    @staticmethod
    def _apply_pil(img, op):
        if op == "hflip":
            return TF.hflip(img)
        if op == "vflip":
            return TF.vflip(img)
        if op == "rot90":
            return TF.rotate(img, 90)
        if op == "rot270":
            return TF.rotate(img, 270)
        return img

    @staticmethod
    def _apply_mask(mask, op):
        if op == "hflip":
            return mask[:, ::-1]
        if op == "vflip":
            return mask[::-1, :]
        if op == "rot90":
            return np.rot90(mask, k=1, axes=(0, 1))
        if op == "rot270":
            return np.rot90(mask, k=-1, axes=(0, 1))
        return mask

    def __call__(self, rgb_img, normals=None, mask=None):
        if not self.candidates or random.random() >= self.p_orient:
            op = "identity"
            rgb_img_out = rgb_img
            normals_out = normals
        else:
            op = random.choice(self.candidates)
            rgb_img_out = self._apply_pil(rgb_img, op)
            normals_out = self._apply_pil(normals, op) if normals is not None else None

        out = (rgb_img_out,) if normals is None else (rgb_img_out, normals_out)
        if mask is not None:
            out = out + (self._apply_mask(mask, op),)
        return out


def build_rgb_transform(
    resize: int = 518,
    use_color_jitter: bool = False,
    use_gray: bool = False,
    use_blur: bool = False,
    p_appear: float = 0.3,
):
    """Radiometric augs (optional) followed by resize / ToTensor / normalize."""
    ops = []

    appear_candidates = []
    if use_color_jitter:
        appear_candidates.append(transforms.ColorJitter(0.3, 0.3, 0.3, 0.05))
    if use_gray:
        appear_candidates.append(transforms.RandomGrayscale(p=1.0))
    if use_blur:
        ksz = 23 if resize >= 384 else 11
        appear_candidates.append(transforms.GaussianBlur(kernel_size=ksz, sigma=(0.1, 2.0)))

    if appear_candidates:
        ops.append(
            transforms.RandomApply([transforms.RandomChoice(appear_candidates)], p=p_appear)
        )

    ops.extend(build_base_transform(resize))
    return transforms.Compose(ops)


def build_base_transform(resize: int = 518):
    return [
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]


def resize_nearest(array, target_height: int, target_width: int, tensor_out: bool = True):
    """Nearest-neighbor resize of an [H, W, C] array (fg masks)."""
    array = np.ascontiguousarray(array)
    t = torch.tensor(array).permute(2, 0, 1).unsqueeze(dim=0).contiguous()
    resized = torch.nn.functional.interpolate(
        t, size=(target_height, target_width), mode='nearest')
    if tensor_out:
        return resized.squeeze(dim=0).contiguous()
    return resized.squeeze().permute(1, 2, 0).contiguous().numpy()
