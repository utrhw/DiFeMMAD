"""Multi-modal CutPaste synthesis (rgb + normals).

Per sample a shared/independent coin decides between ONE shared cut region
(sampled from RGB, 50/50 normal/scar subtype, applied to every present
modality with per-modality pixel values) or FULLY independent cuts per
modality. RNG order per sample (python `random`, frozen):
  1. shared coin: `random.random() >= p_diff`
  2. subtype coin: `random.random() < 0.5` -> scar, else normal
  3. region draws of the selected CutPaste variant (uniforms, randint, jitter)
The independent branch repeats (2)+(3) per modality in dict order.
Only RGB receives the color-jitter radiometric op; normals keep the unrotated
pixel tile under the rotated scar bounding box (geometric consistency).
"""

import math
import random

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from difemmad import registry
from difemmad.synthesis.base import Synthesizer


def _fg_overlap(region, fg_mask) -> float:
    """Fraction of a cut destination window inside the foreground mask."""
    _, _, cut_w, cut_h, to_x, to_y, _ = region
    h, w = fg_mask.shape[-2:]
    d_x0, d_y0 = max(0, to_x), max(0, to_y)
    d_x1, d_y1 = min(w, to_x + cut_w), min(h, to_y + cut_h)
    if d_x1 <= d_x0 or d_y1 <= d_y0:
        return 0.0
    win = fg_mask[d_y0:d_y1, d_x0:d_x1]
    total = float(win.shape[-2] * win.shape[-1])
    return float(win.sum()) / total if total > 0 else 0.0


def _sample_region_fg(cp, img, subclass, fg_mask, min_fg_overlap, max_attempts):
    """Sample until the destination overlaps the fg mask (best-of fallback)."""
    region = cp.sample_region(img, subclass)
    if region is None or min_fg_overlap is None or min_fg_overlap <= 0.0 or fg_mask is None:
        return region
    if _fg_overlap(region, fg_mask) >= min_fg_overlap:
        return region
    best = region
    for _ in range(int(max_attempts)):
        cand = cp.sample_region(img, subclass)
        if cand is None:
            continue
        if _fg_overlap(cand, fg_mask) >= min_fg_overlap:
            return cand
        if _fg_overlap(cand, fg_mask) > _fg_overlap(best, fg_mask):
            best = cand
    return best


def _per_sample_fg_masks(fg, B):
    if fg is None:
        return [None] * B
    masks = []
    for i in range(B):
        m = fg[i] if fg[i].dim() >= 2 else None
        if m is None:
            masks.append(None)
            continue
        m = m.reshape(-1, m.shape[-2], m.shape[-1])[0]
        masks.append(m > 0.5)
    return masks


class _CutPasteBase:
    def __init__(self, colorJitter=0.1):
        self.colorJitter = None if colorJitter is None else transforms.ColorJitter(
            brightness=colorJitter, contrast=colorJitter,
            saturation=colorJitter, hue=colorJitter)


class CutPasteNormal(_CutPasteBase):
    """Square-ish cutout relocated within the image."""

    def __init__(self, area_ratio=(0.02, 0.25), aspect_ratio=0.3, **kwargs):
        super().__init__(**kwargs)
        self.area_ratio = list(area_ratio)
        self.aspect_ratio = aspect_ratio

    def __call__(self, imgs, subclass):
        out = imgs.clone()
        for i in range(imgs.shape[0]):
            out[i] = self.paste(imgs[i], self.sample_region(imgs[i], subclass))
        return imgs, out

    def paste(self, img, region):
        if region is None:
            return img.clone()
        _, _, _, _, to_x, to_y, patch = region
        out = img.clone()
        out[:, to_y:to_y + patch.shape[-2], to_x:to_x + patch.shape[-1]] = patch
        return out

    def sample_region(self, img, subclass):
        _, h, w = img.shape
        area = h * w
        target_area = random.uniform(self.area_ratio[0], self.area_ratio[1]) * area
        aspect = random.uniform(self.aspect_ratio, 1 / self.aspect_ratio)
        cut_w = int(round(math.sqrt(target_area * aspect)))
        cut_h = int(round(math.sqrt(target_area / aspect)))
        if cut_w <= 0 or cut_h <= 0:
            return None
        from_x = random.randint(0, w - cut_w)
        from_y = random.randint(0, h - cut_h)
        patch = img[:, from_y:from_y + cut_h, from_x:from_x + cut_w]
        if self.colorJitter is not None:
            patch = self.colorJitter(patch)
        to_x = random.randint(0, w - cut_w)
        to_y = random.randint(0, h - cut_h)
        return from_x, from_y, cut_w, cut_h, to_x, to_y, patch


class CutPasteScar(_CutPasteBase):
    """Thin rotated strip pasted at a random location."""

    def __init__(self, width=(2, 16), height=(10, 25), rotation=(-45, 45), **kwargs):
        super().__init__(**kwargs)
        self.width = list(width)
        self.height = list(height)
        self.rotation = list(rotation)

    def __call__(self, imgs, subclass):
        out = imgs.clone()
        for i in range(imgs.shape[0]):
            out[i] = self.paste(imgs[i], self.sample_region(imgs[i], subclass))
        return imgs, out

    def paste(self, img, region):
        if region is None:
            return img.clone()
        _, _, _, _, to_x, to_y, patch = region
        out = img.clone()
        _, ph, pw = patch.shape
        region_img = out[:, to_y:to_y + ph, to_x:to_x + pw]
        out[:, to_y:to_y + ph, to_x:to_x + pw] = patch.to(region_img.device)
        return out

    def sample_region(self, img, subclass):
        _, h, w = img.shape
        cut_w = int(random.uniform(*self.width))
        cut_h = int(random.uniform(*self.height))
        if cut_w <= 0 or cut_h <= 0:
            return None
        from_x = random.randint(0, w - cut_w)
        from_y = random.randint(0, h - cut_h)
        patch = img[:, from_y:from_y + cut_h, from_x:from_x + cut_w]
        if self.colorJitter is not None:
            patch = self.colorJitter(patch)
        rot = random.uniform(*self.rotation)
        patch = TF.rotate(patch, angle=rot,
                          interpolation=TF.InterpolationMode.BILINEAR, expand=True)
        _, ph, pw = patch.shape
        if ph > h or pw > w:
            return None
        to_y = random.randint(0, h - ph)
        to_x = random.randint(0, w - pw)
        return from_x, from_y, cut_w, cut_h, to_x, to_y, patch


@registry.register("synthesis", "cutpaste")
class CutPasteMultiModal(Synthesizer):
    """RGB-led multi-modal CutPaste (see module docstring for RNG order)."""

    def __init__(
        self,
        colorJitter: float = 0.1,
        p_diff: float = 0.2,
        area_ratio=(0.02, 0.25),
        aspect_ratio=0.3,
        width=(2, 16),
        height=(10, 25),
        rotation=(-45, 45),
        min_fg_overlap=None,
        max_fg_attempts: int = 20,
    ):
        self.p_diff = p_diff
        self.min_fg_overlap = min_fg_overlap
        self.max_fg_attempts = int(max_fg_attempts)
        self.cutpaste_normal = CutPasteNormal(
            colorJitter=colorJitter, area_ratio=area_ratio, aspect_ratio=aspect_ratio)
        self.cutpaste_scar = CutPasteScar(
            colorJitter=colorJitter, width=width, height=height, rotation=rotation)
        self._color_jitter = _CutPasteBase(colorJitter=colorJitter).colorJitter

    @staticmethod
    def _paste_region(tensor, from_x, from_y, cut_w, cut_h, to_x, to_y, jitter=None):
        """Clamped destination-window paste of the source tile."""
        _, h, w = tensor.shape
        out = tensor.clone()
        d_x0, d_y0 = max(0, to_x), max(0, to_y)
        d_x1, d_y1 = min(w, to_x + cut_w), min(h, to_y + cut_h)
        dst_w, dst_h = d_x1 - d_x0, d_y1 - d_y0
        if dst_w <= 0 or dst_h <= 0:
            return out
        s_x0 = from_x + (d_x0 - to_x)
        s_y0 = from_y + (d_y0 - to_y)
        if s_x0 + dst_w > w or s_y0 + dst_h > h:
            return out
        src = tensor[:, s_y0:s_y0 + dst_h, s_x0:s_x0 + dst_w]
        if jitter is not None:
            src = jitter(src)
        out[:, d_y0:d_y1, d_x0:d_x1] = src
        return out

    def _cp_instance(self):
        return self.cutpaste_scar if random.random() < 0.5 else self.cutpaste_normal

    def __call__(self, modalities, subclasses, fg=None) -> dict:
        names = [n for n, m in modalities.items() if m is not None]
        if not names:
            raise ValueError("CutPasteMultiModal requires one present modality")
        B = modalities[names[0]].shape[0]
        out = {n: (m.clone() if m is not None else None) for n, m in modalities.items()}
        fg_masks = (_per_sample_fg_masks(fg, B)
                    if fg is not None and self.min_fg_overlap else None)
        for i in range(B):
            subclass = subclasses[i]
            fg_i = fg_masks[i] if fg_masks is not None else None
            if random.random() >= self.p_diff:  # shared branch
                cp = self._cp_instance()
                region = _sample_region_fg(
                    cp, modalities["rgb"][i], subclass, fg_i,
                    self.min_fg_overlap, self.max_fg_attempts)
                if region is not None:
                    f_x, f_y, cw, ch, t_x, t_y, _ = region
                    for n in names:
                        out[n][i] = self._paste_region(
                            modalities[n][i], f_x, f_y, cw, ch, t_x, t_y,
                            jitter=self._color_jitter if n == "rgb" else None)
            else:  # independent per modality
                for n in names:
                    cp = self._cp_instance()
                    region = _sample_region_fg(
                        cp, modalities[n][i], subclass, fg_i,
                        self.min_fg_overlap, self.max_fg_attempts)
                    if region is None:
                        continue
                    f_x, f_y, cw, ch, t_x, t_y, _ = region
                    out[n][i] = self._paste_region(
                        modalities[n][i], f_x, f_y, cw, ch, t_x, t_y,
                        jitter=self._color_jitter if n == "rgb" else None)
        return out
