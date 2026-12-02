"""evaluate pipeline: standard / native / detailed evaluation of one ckpt."""

from __future__ import annotations

from pathlib import Path

from difemmad.config import load_run_config


def evaluate(overrides: dict, ckpt: Path, protocol: str = "standard",
             run_dir=None) -> Path:
    cfg, out = load_run_config(ckpt, overrides, run_dir)
    from difemmad.metrics import protocol as protocols
    fn = {"standard": protocols.evaluate_standard,
          "native": protocols.evaluate_native,
          "detailed": protocols.evaluate_detailed}[protocol]
    return fn(ckpt, cfg, run_dir=out)
