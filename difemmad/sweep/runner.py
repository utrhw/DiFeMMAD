"""Sweep runner: grid points -> in-process train + eval, then aggregate.

Runs never spawn subprocesses; each grid point is a fresh Config built from
the spec overrides. Aggregation writes one CSV per spec into the run root.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from difemmad.config import load_config, save_params
from difemmad.metrics.protocol import evaluate_standard
from difemmad.training.trainer import Trainer
from difemmad.utils.logging import CSVLogger
from difemmad.sweep.spec import SweepSpec

logger = logging.getLogger("difemmad.sweep")


def run_training(cfg, run_dir: Path) -> Path:
    """Train one grid point; returns the run dir."""
    trainer = Trainer(cfg, run_dir=run_dir)
    trainer.train()
    return run_dir


def run_eval(cfg, run_dir: Path, ckpt: Path) -> Path:
    return evaluate_standard(ckpt, cfg, run_dir=run_dir)


def run_sweep(spec: SweepSpec, device: str = "cuda:0", epochs: Optional[int] = None,
              eval_only: bool = False, dry_run: bool = False,
              root: str | Path = "logs") -> Path:
    """Execute the grid; aggregate CSV lands at <root>/ablate_<name>.csv."""
    from difemmad.config import Config
    import dataclasses

    root = Path(root)
    eval_csvs: Dict[str, Path] = {}
    for value in spec.values:
        overrides = spec.overrides(value)
        overrides.setdefault("device", device)
        tag = spec.tag(value)
        overrides.setdefault("tag", tag)
        if epochs is not None:
            overrides.setdefault("optimization", {})["epochs"] = epochs
        cfg = load_config(None, overrides)
        run_dir = cfg.logging.run_dir
        if dry_run:
            logger.info("[dry-run] %s -> %s", tag, run_dir)
            continue
        if not eval_only:
            cfg.logging.folder = str(run_dir)  # pin before save
            save_params(cfg, run_dir / "params.yaml")
            run_training(cfg, run_dir)
        ckpt = run_dir / f"{cfg.logging.write_tag}-last.pth.tar"
        eval_csvs[tag] = run_eval(cfg, run_dir, ckpt)

    return aggregate(spec, eval_csvs, root)


def aggregate(spec: SweepSpec, eval_csvs: Dict[str, Path], root: Path) -> Path:
    """Collapse per-run eval CSVs into ablate_<name>.csv (mean row per run)."""
    import csv

    agg_path = root / f"ablate_{spec.name}.csv"
    rows: List[list] = []
    header: Optional[List[str]] = None
    for tag, csv_path in eval_csvs.items():
        with open(csv_path) as f:
            content = [r for r in csv.reader(f) if any(c.strip() for c in r)]
        if header is None:
            header = [c.strip() for c in content.pop(0)]
        else:
            content.pop(0)  # per-file header
        for row in content:
            if row and row[1].strip() == "Mean":  # keep the mean row, tag it
                rows.append([tag] + [c.strip() for c in row[2:]])
                break
    if header is not None:
        with open(agg_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_tag"] + header[2:])
            writer.writerows(rows)
    logger.info("aggregated %d runs -> %s", len(rows), agg_path)
    return agg_path
