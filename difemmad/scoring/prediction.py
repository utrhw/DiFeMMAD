"""Anomaly-map computation from a trained System.

The scoring path: backbone features -> predictor -> token-wise MSE ->
per-token map -> (optional smoothing) -> upsample. Every evaluator (standard,
detailed, native) consumes these helpers so the map semantics differ in
RESOLUTION only, not in math.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Smoothing:
    """CFM-style box-filter smoothing (params mirror the reference)."""

    low_size: int = 5
    low_repeats: int = 5
    upper_size: int = 7
    upper_repeats: int = 3

    @staticmethod
    def build(cfg_testing) -> Optional["Smoothing"]:
        sm = getattr(cfg_testing, "anomaly_map_smoothing", None) or {}
        if not (sm.get("enabled", False) if isinstance(sm, dict) else getattr(sm, "enabled", False)):
            return None
        return Smoothing(
            low_size=int(sm.get("box_low_size", 5) if isinstance(sm, dict) else 5),
            upper_size=int(sm.get("box_upper_size", 7) if isinstance(sm, dict) else 7),
            low_repeats=int(sm.get("box_low_repeats", 5) if isinstance(sm, dict) else 5),
            upper_repeats=int(sm.get("box_upper_repeats", 3) if isinstance(sm, dict) else 3),
        )


def smooth_map(x: torch.Tensor, smoothing: Optional[Smoothing]) -> torch.Tensor:
    """Box-filter smoothing of a full-res map [N, 1, H, W]."""
    if smoothing is None:
        return x
    w_l, w_u = smoothing.low_size, smoothing.upper_size
    low_k = torch.ones(1, 1, w_l, w_l) / (w_l ** 2)
    up_k = torch.ones(1, 1, w_u, w_u) / (w_u ** 2)
    dev = x.device
    for _ in range(smoothing.low_repeats):
        x = F.conv2d(x, low_k.to(dev), padding=w_l // 2)
    for _ in range(smoothing.upper_repeats):
        x = F.conv2d(x, up_k.to(dev), padding=w_u // 2)
    return x


def token_scores(system, image, normals) -> torch.Tensor:
    """Token-level anomaly scores [B, P]: per-token MSE of predicted vs
    backbone features (mean over the feature dim)."""
    enc = system.encode(image, normals)
    pred = system.predict(enc)
    return F.mse_loss(enc, pred, reduction="none").mean(dim=2)


def feature_slice_scores(system, image, normals, sl) -> torch.Tensor:
    """Token scores over ONE feature slice (detailed per-modality eval)."""
    enc = system.encode(image, normals)
    pred = system.predict(enc)
    return F.mse_loss(enc[..., sl], pred[..., sl], reduction="none").mean(dim=2)


def upsample(tokens: torch.Tensor, size) -> torch.Tensor:
    """Token map [B, P] -> image map [B, 1, H, W] (bilinear)."""
    h = w = int(tokens.size(1) ** 0.5)
    assert h * w == tokens.size(1), f"token count {tokens.size(1)} is not a square"
    return F.interpolate(tokens.view(-1, 1, h, w), size=size,
                         mode="bilinear", align_corners=False)


def k_top_score(tokens: torch.Tensor, k: int) -> torch.Tensor:
    """Image score: mean of the K largest token scores [B]."""
    return torch.topk(tokens, k, dim=1).values.mean(dim=1)


def cfm_score(pix: torch.Tensor) -> torch.Tensor:
    """CFM image score: max of the smoothed map normalized by sqrt(mean)."""
    return (pix / torch.sqrt(pix.mean())).max().reshape(1)


def normalize_minmax_numpy(values):
    """Per-class min-max normalization with the reference epsilon (input dtype
    preserved: float32 in, float32 out — matches the reference arithmetic)."""
    import numpy as np
    v = np.asarray(values)
    vmin, vmax = v.min(), v.max()
    return (v - vmin) / (vmax - vmin + 1e-8)
