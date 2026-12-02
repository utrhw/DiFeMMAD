"""Inference benchmark: per-batch wall time and peak memory of token scoring."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from difemmad.config import load_run_config
from difemmad.datasets.base import TestDataset
from difemmad.metrics.protocol import _load_system, _class_list, _test_plugin_for_class, _test_root
from difemmad.scoring import prediction as P
from difemmad.utils.logging import CSVLogger


def run_benchmark(ckpt: Path, overrides: Dict, run_dir: Path | None = None,
                  max_classes: int = 3) -> Path:
    """Benchmark token scoring + prediction on the first few test classes."""
    device = torch.device(overrides.get("device", "cuda:0"))
    cfg, out_dir = load_run_config(ckpt, overrides, run_dir)
    system = _load_system(ckpt, cfg, device)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_logger = CSVLogger(
        out_dir / "benchmark.csv",
        ("%s", "checkpoint"), ("%s", "class"), ("%d", "n_images"),
        ("%.3f", "time_ms_mean"), ("%.3f", "time_ms_max"), ("%.1f", "img_per_s"),
        ("%.1f", "peak_mem_mb"), ("%.1f", "reserved_mb"))

    for cls in _class_list(cfg)[:max_classes]:
        plugin = _test_plugin_for_class(cfg, cls)
        dataset = TestDataset.from_plugin(
            plugin, _test_root(cfg, cls), cls,
            rgb_index=cfg.meta.rgb_index,
            normals_subdir=cfg.meta.normals_subdir,
            resize=cfg.meta.crop_size)
        walls, peaks = [], []
        for i in range(len(dataset)):
            sample = dataset[i]
            img = sample.image.unsqueeze(0).to(device, non_blocking=True)
            normals = (sample.normals.to(device, non_blocking=True)
                       if sample.normals is not None else None)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                enc = system.encode(img, normals)
                pred = system.predict(enc)
                F_mse = torch.nn.functional.mse_loss(enc, pred, reduction="none").mean(dim=2)
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t0) * 1e3)
            peaks.append(torch.cuda.max_memory_allocated(device) / 1024 ** 2)
        csv_logger.log(ckpt.name, cls, len(dataset),
                       float(np.mean(walls)), float(np.max(walls)),
                       len(dataset) / (sum(walls) / 1e3),
                       float(np.mean(peaks)), torch.cuda.memory_reserved(device) / 1024 ** 2)
    return csv_logger.fname
