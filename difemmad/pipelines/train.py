"""train pipeline: build config, train, save params."""

from __future__ import annotations

from difemmad.config import Config, load_config, save_params


def train(overrides: dict, run_dir=None) -> Config:
    cfg = load_config(None, overrides)
    out = run_dir or cfg.logging.run_dir
    out.mkdir(parents=True, exist_ok=True)
    save_params(cfg, out / "params.yaml")
    from difemmad.training.trainer import Trainer
    Trainer(cfg, run_dir=out).train()
    return cfg
