"""Training loop for DiFeMMAD systems.

Reproducibility contract (frozen, see also synthesis/base.py):
  * seeds 42 (python `random`) / 0 (numpy) / 0 (torch) applied before any
    model construction or dataloading;
  * per step: CutPaste synthesis (python `random`) runs FIRST, then the
    numpy clean/synth coin, then forward/loss/backward;
  * the train loader follows the deterministic per-epoch shuffle
    (`seed + epoch`), short few-shot sets are padded to one batch;
  * `num_workers > 0` reseeds worker RNG state (faster, different aug
    transcript) — the reference runs used 0.
"""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from difemmad import registry
from difemmad.config import Config
from difemmad.datasets import build_dataloader
from difemmad.datasets.base import TrainDataset, collate_train
from difemmad.datasets.mixture import MixedDataset
from difemmad.objectives import build as build_objective
from difemmad.predictor import vit_predictor  # noqa: F401  (predictor registration)
from difemmad.synthesis import CutPasteMultiModal  # noqa: F401  (synthesis registration)
from difemmad.training.system import System, SystemSpec
from difemmad.utils.logging import AverageMeter, CSVLogger, grad_logger

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)


def seed_everything(seed_random: int = 42, seed_np: int = 0, seed_torch: int = 0) -> None:
    random.seed(seed_random)
    np.random.seed(seed_np)
    torch.manual_seed(seed_torch)


def _synt_modalities(imgs, normals):
    """Modality dict consumed by synthesis: rgb always, normals or zeros."""
    return {
        "rgb": imgs,
        "normals": normals if normals is not None else torch.zeros_like(imgs),
    }


class Trainer:
    def __init__(self, cfg: Config, run_dir: str | Path | None = None):
        cfg = cfg
        seed_everything()
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device)
        torch.backends.cudnn.benchmark = bool(cfg.meta.cudnn_benchmark)

        # ---------- model (backbone loads BEFORE predictor init draws) ----------
        spec = SystemSpec.from_config(cfg)
        self.system = System(spec).to_device(self.device)
        self.system.predictor.requires_grad_(True)
        self.n_layer = spec.n_layer
        self.loss_mode = cfg.meta.loss_mode
        self.objective = build_objective(cfg.meta.loss_mode)
        logger.info("Loss mode %s", self.loss_mode)

        # ---------- data ----------
        self.loader = self._build_loader(cfg)
        self.sampler = getattr(self.loader, "sampler", None)
        self.use_fg = bool(cfg.meta.use_fg_mask)
        self.min_fg_overlap = (float(getattr(cfg.meta, "sam3_fg_min_overlap", 0.05))
                               if self.use_fg else None)

        # ---------- synthesis ----------
        self.synth_prob = float(cfg.meta.synth_prob)
        self.cutpaste = registry.build(
            "synthesis", cfg.meta.anomaly_method,
            colorJitter=0.5,
            p_diff=float(cfg.meta.anomaly_diff_prob),
            min_fg_overlap=self.min_fg_overlap,
        )
        logger.info("anomaly_method=%s (synth_prob=%s, diff_prob=%s)",
                    cfg.meta.anomaly_method, self.synth_prob,
                    cfg.meta.anomaly_diff_prob)

        # ---------- optimization ----------
        opt = cfg.optimization
        params = [{"params": list(self.system.predictor.parameters()),
                   "lr": opt.lr, "weight_decay": opt.weight_decay}]
        self.optimizer = torch.optim.AdamW(params, lr=opt.lr,
                                           weight_decay=opt.weight_decay)
        self.scheduler = self._build_scheduler(self.optimizer, opt)
        self.scaler = torch.cuda.amp.GradScaler() if cfg.meta.use_bfloat16 else None
        self.use_bf16 = bool(cfg.meta.use_bfloat16)
        self.epochs = opt.epochs
        self.save_last_every = max(1, int(opt.save_last_every))

        # ---------- logging ----------
        self.run_dir = Path(run_dir) if run_dir else cfg.logging.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tag = cfg.logging.write_tag
        self.log_interval = 100
        self.csv_logger = CSVLogger(
            str(self.run_dir / f"{self.tag}.csv"),
            ("%d", "epoch"), ("%d", "itr"), ("%.5f", "loss"), ("%d", "time (ms)"))
        self.best_loss = float("inf")

    @staticmethod
    def _build_scheduler(optimizer, opt):
        if opt.lr_config == "const":
            return None
        if opt.lr_config == "step":
            return torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=opt.step_size, gamma=opt.gamma)
        if opt.lr_config == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=opt.epochs, eta_min=opt.min_lr)
        if opt.lr_config == "cosine_warmup":
            import math

            def lr_lambda(epoch):
                if epoch < opt.warmup_epoch:
                    return float(epoch + 1) / float(opt.warmup_epoch)
                progress = (epoch - opt.warmup_epoch) / float(max(1, opt.epochs - opt.warmup_epoch))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return (opt.min_lr / opt.lr) + (1 - opt.min_lr / opt.lr) * cosine
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        raise ValueError(f"Unknown lr_config: {opt.lr_config}")

    def _build_loader(self, cfg: Config):
        if cfg.data.dataset == "combined":
            plugin = MixedDataset([
                registry.get("datasets", "mvtec3d"),
                registry.get("datasets", "eyecandies"),
            ])
        else:
            plugin = registry.get("datasets", cfg.data.dataset)
        options = dict(
            rgb_index=cfg.meta.rgb_index,
            normals_subdir=cfg.meta.normals_subdir,
            use_fg_mask=cfg.meta.use_fg_mask,
            fg_dir=cfg.meta.fg_dir,
        )
        entries = plugin.collect_train(cfg.data.train_root_path,
                                       classnames=cfg.data.classnames, **options)
        aug = dict(use_hflip=cfg.data.use_hflip, use_vflip=cfg.data.use_vflip,
                   use_rotate90=cfg.data.use_rotate90,
                   use_color_jitter=cfg.data.use_color_jitter,
                   use_gray=cfg.data.use_gray, use_blur=cfg.data.use_blur,
                   p_appear=0.3, p_orient=0.3)
        dataset = TrainDataset(entries, resize=cfg.meta.crop_size,
                               require_normals=(cfg.meta.modality_mode in ("normals", "rgb_normals")
                                                and cfg.meta.require_normals),
                               **aug)
        logger.info("train samples: %d (plugin=%s)", len(dataset), plugin.name)
        return build_dataloader(dataset, batch_size=cfg.data.batch_size,
                                num_workers=cfg.data.num_workers,
                                pin_mem=cfg.data.pin_mem)

    # ------------------------------------------------------------------ loop
    def _ablate_rgb_normals(self, abn, imgs):
        """CutPaste'd rgb (falls back to the clean rgb) and normals kwargs."""
        ctx_rgb = abn.get("rgb", imgs)
        kwargs = {}
        for key in ("normals",):
            a = abn.get(key)
            if a is not None:
                kwargs[key] = a
        return ctx_rgb, kwargs

    def train(self) -> None:
        autocast = torch.autocast
        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        gstep = 0
        for ep in range(self.epochs):
            logger.info("Epoch %d", ep + 1)
            if hasattr(self.sampler, "set_epoch"):
                self.sampler.set_epoch(ep)
            loss_m = AverageMeter()
            for itr, batch in enumerate(self.loader):
                imgs = batch.image.to(self.device, non_blocking=True)
                normals = (batch.normals.to(self.device, non_blocking=True)
                           if batch.normals is not None else None)
                labels = batch.classname
                fg_masks = (batch.fg_mask.to(self.device, non_blocking=True)
                            if batch.fg_mask is not None and self.use_fg else None)

                # CutPaste synthesis FIRST: its python-RNG stream precedes the
                # clean/synth coin below.
                abn = self.cutpaste(_synt_modalities(imgs, normals), labels,
                                    fg=fg_masks)
                ctx_rgb, ctx_kwargs = self._ablate_rgb_normals(abn, imgs)

                def _step():
                    with autocast(device_type=device_type,
                                  dtype=torch.bfloat16, enabled=self.use_bf16):
                        if np.random.rand() >= self.synth_prob:
                            # clean context -> clean target (identity branch)
                            h = self.system.target_features(imgs, normals)
                            _, p = self.system.context_features(imgs, normals)
                            return self.objective(h, p)
                        # CutPaste: clean target, ablated context.
                        h = self.system.target_features(imgs, normals)
                        _, p = self.system.context_features(ctx_rgb,
                                                            normals=ctx_kwargs.get("normals", normals))
                        return self.objective(h, p)

                loss = _step()
                if self.use_bf16:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()

                grad_stats = (grad_logger(self.system.predictor.named_parameters())
                              if (gstep + 1) % self.log_interval == 0 else None)
                self.optimizer.zero_grad()

                loss_val = loss.item()  # single sync point per step
                loss_m.update(loss_val)
                gstep += 1
                self.csv_logger.log_buffered(ep + 1, itr, loss_val, 0)
                if grad_stats is not None:
                    self.csv_logger.flush()
                    logger.info("loss %.6f (avg %.6f) mem %.2fMB",
                                loss_val, loss_m.avg,
                                torch.cuda.max_memory_allocated() / 1024 ** 2)
                    logger.info("    grad: [%.2e %.2e] (%.2e %.2e)",
                                grad_stats.first_layer, grad_stats.last_layer,
                                grad_stats.min, grad_stats.max)
            self.csv_logger.flush()
            logger.info("Epoch %d complete. Avg loss %.6f, lr %.6f",
                        ep + 1, loss_m.avg, self.optimizer.param_groups[0]["lr"])
            self._save_last(ep)
            if self.scheduler is not None:
                self.scheduler.step()
        self.csv_logger.flush()

    # -------------------------------------------------------------- ckpt
    def _save_last(self, ep, name="last") -> None:
        path = self.run_dir / f"{self.tag}-{name}.pth.tar"
        torch.save({"predictor": self.system.predictor.state_dict(),
                    "projector": None,
                    "epoch": ep,
                    "lr": self.optimizer.param_groups[0]["lr"]}, path)

