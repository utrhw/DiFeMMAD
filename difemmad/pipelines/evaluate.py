"""evaluate pipeline: standard / native / detailed evaluation of one ckpt."""

from __future__ import annotations

from pathlib import Path

from difemmad.config import Config, load_config


def evaluate(overrides: dict, ckpt: Path, protocol: str = "standard",
             run_dir=None) -> Path:
    cfg = load_config(None, overrides)
    out = run_dir or cfg.logging.run_dir
    from difemmad.metrics import protocol as protocols
    fn = {"standard": protocols.evaluate_standard,
          "native": protocols.evaluate_native,
          "detailed": protocols.evaluate_detailed}[protocol]
    return fn(ckpt, cfg, run_dir=out)
