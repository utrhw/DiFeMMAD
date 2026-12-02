"""Protocol evaluators: Standard / Detailed / Native views of one pipeline.

All three share the per-class test loop through `scoring.prediction` helpers
and differ in map resolution (crop vs native GT) and report granularity
(per class vs per defect type x modality). CSVs use the reference formats so
results remain comparable to archived runs.
"""

import math
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import torch

from difemmad import registry
from difemmad.config import Config, resolve_repo_relative
from difemmad.datasets import MixedDataset
from difemmad.datasets.base import TestDataset
from difemmad.scoring import prediction as P
from difemmad.utils.logging import CSVLogger
from difemmad.metrics.classic import (
    compute_imagewise_retrieval_metrics,
    compute_pixelwise_retrieval_metrics,
)
from difemmad.metrics.pro import compute_pro_auc, pro_column_names
import logging

logger = logging.getLogger("difemmad.evaluate")

_UINT32_MAX = np.iinfo(np.uint32).max


def _class_list(cfg: Config) -> List[str]:
    if cfg.data.dataset == "combined":
        mix = MixedDataset([
            registry.get("datasets", "mvtec3d"),
            registry.get("datasets", "eyecandies"),
        ])
        return cfg.data.classnames or mix.classnames
    plugin = registry.get("datasets", cfg.data.dataset)
    return cfg.data.classnames or plugin.classnames


def _test_plugin_for_class(cfg: Config, classname: str):
    if cfg.data.dataset == "combined":
        mix = MixedDataset([
            registry.get("datasets", "mvtec3d"),
            registry.get("datasets", "eyecandies"),
        ])
        owner = {c: p for p in mix.plugins for c in p.classnames}[classname]
        return owner
    return registry.get("datasets", cfg.data.dataset)


def _test_root(cfg: Config, classname: str) -> str:
    root = resolve_repo_relative(cfg.data.test_root)
    if cfg.data.dataset != "combined":
        assert cfg.data.dataset in str(root), \
            "eval must run on the same dataset the checkpoint was trained on"
    return str(root)


def _pro_limits(cfg: Config):
    """FPR integration limits from testing config."""
    return list(getattr(cfg.testing, "pro_integration_limit", [0.01, 0.05, 0.1, 0.3]))


def _load_system(ckpt: Path, cfg: Config, device: torch.device):
    from difemmad.training.system import System, SystemSpec
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    system = System(SystemSpec.from_config(cfg)).to_device(str(device)).eval()
    state = torch.load(ckpt, map_location="cpu")
    predictor_state = state["predictor"]
    ref = predictor_state.get("predictor_embed.weight")
    built = system.predictor.predictor_embed.weight
    if ref is not None and tuple(ref.shape) != tuple(built.shape):
        raise RuntimeError(
            f"predictor shape mismatch: checkpoint embed dim {tuple(ref.shape)[0]} "
            f"vs config-built {tuple(built.shape)[0]} (ckpt={ckpt}). The config "
            "does not match the run that produced this checkpoint; check that "
            "the run's params.yaml was applied.")
    system.predictor.load_state_dict(predictor_state)
    system.eval()
    return system


def _per_class_pro(mask_np, pix_all, pro_limits, cfg: Config):
    return compute_pro_auc(
        mask_np, pix_all, integration_limits=pro_limits,
        approximate=bool(getattr(cfg.testing, "pro_approximate", False)),
        approximate_scale=int(getattr(cfg.testing, "pro_approximate_scale", 4)))


@torch.inference_mode()
def evaluate_standard(ckpt: Path, cfg: Config, run_dir: Path | None = None) -> Path:
    """Mode `AD`: per-class image/pixel metrics + PRO at crop resolution."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    system = _load_system(ckpt, cfg, device)
    smoothing = P.Smoothing.build(cfg.testing)
    K = int(_resolve_k(cfg, cfg.data.dataset))
    pro_limits = _pro_limits(cfg)
    fmt_pro = [("%.8f", n) for n in pro_column_names(pro_limits)]

    run_dir = Path(run_dir or cfg.logging.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    csv_logger = CSVLogger(
        run_dir / f"{cfg.logging.write_tag}_eval.csv",
        ("%s", "checkpoint"), ("%s", "class"),
        ("%.8f", "inst_auroc"), ("%.8f", "inst_aupr"),
        ("%.8f", "pix_auroc"), *fmt_pro)

    inst_auc, inst_aupr, pix_auc = [], [], []
    pro_aucs = [[] for _ in pro_limits]

    for cls in _class_list(cfg):
        plugin = _test_plugin_for_class(cfg, cls)
        dataset = TestDataset.from_plugin(
            plugin, _test_root(cfg, cls), cls,
            rgb_index=cfg.meta.rgb_index,
            normals_subdir=cfg.meta.normals_subdir,
            resize=cfg.meta.crop_size)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,
                                             num_workers=cfg.data.num_workers,
                                             collate_fn=lambda b: b)
        logger.info("Evaluating %s...", cls)

        img_scores, labels = [], []
        pix_buf, mask_buf = [], []
        for batch in loader:
            sample = batch[0]
            img = sample.image.unsqueeze(0).to(device, non_blocking=True)
            mask = sample.mask.unsqueeze(0).to(device, non_blocking=True)
            normals = (sample.normals.unsqueeze(0).to(device, non_blocking=True)
                       if sample.normals is not None else None)
            labels.append(sample.is_anomaly)

            toks = P.token_scores(system, img, normals)
            pix = P.upsample(toks, img.shape[2:])
            pix = P.smooth_map(pix, smoothing)
            pix_buf.append(pix.squeeze(0).cpu())
            mask_buf.append(mask.cpu())
            if smoothing is None:
                img_scores.append(P.k_top_score(toks, K).cpu())
            else:
                img_scores.append(P.cfm_score(pix).cpu())

        p_np = P.normalize_minmax_numpy(torch.tensor(img_scores).numpy())
        pix_all = torch.cat(pix_buf)
        pix_norm = P.normalize_minmax_numpy(pix_all.numpy())
        mask_np = torch.cat(mask_buf).squeeze(1).numpy()

        inst = compute_imagewise_retrieval_metrics(p_np, np.array(labels))
        pixm = compute_pixelwise_retrieval_metrics(pix_norm, mask_np)
        pros = _per_class_pro(mask_np, pix_all.numpy(), pro_limits, cfg)
        logger.info("%s | AUROC_i %.4f | AUPR_i %.4f | AUROC_p %.4f | PRO %s",
                    cls, inst["auroc"], inst["aupr"], pixm["auroc"],
                    ["%.4f" % p for p in pros])
        csv_logger.log(ckpt.name, cls, inst["auroc"], inst["aupr"],
                       pixm["auroc"], *pros)
        inst_auc.append(inst["auroc"]); inst_aupr.append(inst["aupr"])
        pix_auc.append(pixm["auroc"])
        for i, p in enumerate(pros):
            pro_aucs[i].append(p)

    pro_means = [np.mean(ps) for ps in pro_aucs]
    csv_logger.log(ckpt.name, "Mean", np.mean(inst_auc), np.mean(inst_aupr),
                   np.mean(pix_auc), *pro_means)
    return csv_logger.fname


def _resolve_k(cfg: Config, dataset_name: str) -> int:
    return int(getattr(cfg.testing, f"K_top_{dataset_name}", 1))


@torch.inference_mode()
def evaluate_native(ckpt: Path, cfg: Config, run_dir: Path | None = None) -> Path:
    """Mode `AD_native`: per-class metrics at the ORIGINAL GT resolution."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    system = _load_system(ckpt, cfg, device)
    smoothing = P.Smoothing.build(cfg.testing)
    K = int(_resolve_k(cfg, cfg.data.dataset))
    pro_limits = _pro_limits(cfg)
    fmt_pro = [("%.8f", n) for n in pro_column_names(pro_limits)]

    run_dir = Path(run_dir or cfg.logging.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    csv_logger = CSVLogger(
        run_dir / f"{cfg.logging.write_tag}_native_eval.csv",
        ("%s", "checkpoint"), ("%s", "class"),
        ("%.8f", "inst_auroc"), ("%.8f", "inst_aupr"),
        ("%.8f", "pix_auroc"), *fmt_pro, ("%s", "res"))

    resolutions: Set[str] = set()
    inst_auc, inst_aupr, pix_auc = [], [], []
    pro_aucs = [[] for _ in pro_limits]
    for cls in _class_list(cfg):
        plugin = _test_plugin_for_class(cfg, cls)
        dataset = TestDataset.from_plugin(
            plugin, _test_root(cfg, cls), cls,
            rgb_index=cfg.meta.rgb_index,
            normals_subdir=cfg.meta.normals_subdir,
            resize=cfg.meta.crop_size, mask_native=True)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,
                                             num_workers=cfg.data.num_workers,
                                             collate_fn=lambda b: b)
        logger.info("Evaluating %s at native resolution...", cls)

        img_scores, labels = [], []
        pix_buf, mask_buf = [], []
        res_this = None
        for batch in loader:
            sample = batch[0]
            img = sample.image.unsqueeze(0).to(device, non_blocking=True)
            normals = (sample.normals.unsqueeze(0).to(device, non_blocking=True)
                       if sample.normals is not None else None)
            labels.append(sample.is_anomaly)

            h_nat, w_nat = sample.mask_size
            h_nat, w_nat = int(h_nat), int(w_nat)
            res_this = f"{w_nat}x{h_nat}"
            resolutions.add(res_this)

            toks = P.token_scores(system, img, normals)
            pix = P.upsample(toks, (h_nat, w_nat))
            pix = P.smooth_map(pix, smoothing)
            pix_buf.append(pix.squeeze(0).cpu())
            mask_buf.append(sample.mask_native.cpu())
            if smoothing is None:
                img_scores.append(P.k_top_score(toks, K).cpu())
            else:
                img_scores.append(P.cfm_score(pix).cpu())

        p_np = P.normalize_minmax_numpy(torch.tensor(img_scores).numpy())
        pix_all = torch.cat(pix_buf)
        pix_norm = P.normalize_minmax_numpy(pix_all.numpy())
        mask_bin = (torch.cat(mask_buf).squeeze(1).numpy() > 0).astype(np.uint8)

        inst = compute_imagewise_retrieval_metrics(p_np, np.array(labels))
        pixm = compute_pixelwise_retrieval_metrics(pix_norm, mask_bin)
        n_pix = mask_bin.size
        use_approx = (bool(getattr(cfg.testing, "pro_approximate", False))
                      or n_pix >= _UINT32_MAX)
        if n_pix >= _UINT32_MAX:
            logger.warning(
                "Native PRO for %s would need %d pixels (> uint32); "
                "falling back to approximate PRO.", res_this, n_pix)
        pros = compute_pro_auc(
            mask_bin, pix_all.numpy(), integration_limits=pro_limits,
            approximate=use_approx,
            approximate_scale=int(getattr(cfg.testing, "pro_approximate_scale", 4)))
        logger.info("%s@%s | AUROC_i %.4f | AUPR_i %.4f | AUROC_p %.4f",
                    cls, res_this, inst["auroc"], inst["aupr"], pixm["auroc"])
        csv_logger.log(ckpt.name, cls, inst["auroc"], inst["aupr"],
                       pixm["auroc"], *pros, res_this)
        inst_auc.append(inst["auroc"]); inst_aupr.append(inst["aupr"])
        pix_auc.append(pixm["auroc"])
        for i, p in enumerate(pros):
            pro_aucs[i].append(p)
        del pix_buf, mask_buf
        pix_buf, mask_buf = [], []

    pro_means = [np.mean(ps) for ps in pro_aucs]
    res_mean = "|".join(sorted(resolutions)) or ""
    csv_logger.log(ckpt.name, "Mean", np.mean(inst_auc), np.mean(inst_aupr),
                   np.mean(pix_auc), *pro_means, res_mean)
    return csv_logger.fname


@torch.inference_mode()
def evaluate_detailed(ckpt: Path, cfg: Config, run_dir: Path | None = None) -> Path:
    """Mode `AD_detailed`: per-defect-type metrics per modality slice."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    system = _load_system(ckpt, cfg, device)
    smoothing = P.Smoothing.build(cfg.testing)
    K = int(_resolve_k(cfg, cfg.data.dataset))
    pro_limits = _pro_limits(cfg)
    fmt_pro = [("%.8f", n) for n in pro_column_names(pro_limits)]

    mods = _modality_split(system)

    run_dir = Path(run_dir or cfg.logging.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    csv_logger = CSVLogger(
        run_dir / f"{cfg.logging.write_tag}_detailed.csv",
        ("%s", "checkpoint"), ("%s", "class"), ("%s", "defect"), ("%s", "modality"),
        ("%.8f", "inst_auroc"), ("%.8f", "inst_aupr"),
        ("%.8f", "pix_auroc"), *fmt_pro)

    for cls in _class_list(cfg):
        plugin = _test_plugin_for_class(cfg, cls)
        dataset = TestDataset.from_plugin(
            plugin, _test_root(cfg, cls), cls,
            rgb_index=cfg.meta.rgb_index,
            normals_subdir=cfg.meta.normals_subdir,
            resize=cfg.meta.crop_size)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,
                                             num_workers=cfg.data.num_workers,
                                             collate_fn=lambda b: b)
        logger.info("[detailed] Evaluating %s...", cls)

        mod_bufs: Dict[str, Dict[str, list]] = {
            m["name"]: {"img_scores": [], "pix": [], "mask": []} for m in mods}
        labels, defects = [], []
        for batch in loader:
            sample = batch[0]
            img = sample.image.unsqueeze(0).to(device, non_blocking=True)
            mask = sample.mask.unsqueeze(0).to(device, non_blocking=True)
            normals = (sample.normals.unsqueeze(0).to(device, non_blocking=True)
                       if sample.normals is not None else None)
            labels.append(sample.is_anomaly)
            defects.append(sample.anomaly)

            for m in mods:
                sl = m["slice"]
                toks = P.feature_slice_scores(system, img, normals, sl)
                pix = P.upsample(toks, img.shape[2:])
                pix = P.smooth_map(pix, smoothing)
                buf = mod_bufs[m["name"]]
                buf["pix"].append(pix.squeeze(0).cpu())
                buf["mask"].append(mask.cpu())
                if smoothing is None:
                    buf["img_scores"].append(P.k_top_score(toks, K).cpu())
                else:
                    buf["img_scores"].append(P.cfm_score(pix).cpu())

        defects_np = np.array(defects)
        good_idx = np.array([d in ("good", "ok") for d in defects_np])
        defect_types = sorted({d for d in defects_np if d not in ("good", "ok")})
        logger.info("  [%s] defect-type counts: %s", cls, dict(Counter(defects)))

        mask_np = (torch.cat(mod_bufs[mods[0]["name"]]["mask"]).squeeze(1).numpy() > 0)

        for mod in mods:
            buf = mod_bufs[mod["name"]]
            p_np = P.normalize_minmax_numpy(torch.tensor(buf["img_scores"]).numpy())
            pix_all = torch.cat(buf["pix"])
            pix_norm = P.normalize_minmax_numpy(pix_all.numpy())

            for d in defect_types:
                pos = np.where(defects_np == d)[0]
                neg = np.where(good_idx)[0]
                if neg.size == 0:
                    logger.info("  [%s] no 'good' samples; skipping %s:%s",
                                cls, d, mod["name"])
                    continue
                sel = np.concatenate([pos, neg])
                lab = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])

                inst = compute_imagewise_retrieval_metrics(p_np[sel], lab)
                pixm = compute_pixelwise_retrieval_metrics(pix_norm[sel], mask_np[sel])
                pros = _per_class_pro(mask_np[sel], pix_all.numpy()[sel],
                                      pro_limits, cfg)
                logger.info("  [%s:%s] %s | AUROC_i %.4f | AUPR_i %.4f | AUROC_p %.4f",
                            cls, d, mod["name"], inst["auroc"], inst["aupr"],
                            pixm["auroc"])
                csv_logger.log(ckpt.name, cls, d, mod["name"],
                               inst["auroc"], inst["aupr"], pixm["auroc"], *pros)

    logger.info("Finished detailed per-modality evaluation.")
    return csv_logger.fname


def _modality_split(system) -> List[Dict[str, any]]:
    """Per-modality feature slices of the fused token features."""
    fused = system.embed_dim
    if not system.use_multimodal:
        name = "normals" if system.modality_mode == "normals" else "rgb"
        return [{"name": name, "slice": slice(0, fused)}]
    branch = system.backbone_dim
    return [
        {"name": "rgb", "slice": slice(0, branch)},
        {"name": "normals", "slice": slice(branch, fused)},
        {"name": "rgb+normals", "slice": slice(0, fused)},
    ]
