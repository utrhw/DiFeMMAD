"""sample pipeline: few-shot subset creation."""

from __future__ import annotations

import random
from pathlib import Path

from difemmad.datasets.few_shot import sample_images_eyecandies, sample_images_mvtec3d


def sample(source: Path, target: Path, mode: str = "mvtec3d", num_samples: int = 1,
           split: str = "train", deterministic: bool = False, seed: int | None = None) -> None:
    if seed is not None:
        random.seed(seed)
    if mode == "eyecandies":
        sample_images_eyecandies(source, target, num_samples,
                                 split=split, deterministic=deterministic)
    else:
        sample_images_mvtec3d(source, target, num_samples, deterministic=deterministic)
