"""System: the component assembly a run trains and evaluates.

System = backbone adapter + predictor + objective + (synthesizer at train
time), all selected by registry name in the config. The trainer and the
evaluators only see `encode()` / `predict()`, so swapping any component is a
config change.

Construction order (RNG-visible, do not reorder): backbone module build +
weights first, then predictor construction (module init draws global torch
RNG), then the predictor's plain-Linear/LayerNorm re-init pass, then dropout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn

from difemmad import registry
from difemmad.config import Config
from difemmad.predictor import vit_predictor
from difemmad.utils.tensors import trunc_normal_


@dataclass
class SystemSpec:
    backbone: str = "dino"
    predictor: str = "vit_predictor"
    modality_mode: str = "rgb_normals"     # rgb | rgb_normals
    crop_size: int = 512
    n_layer: Any = 3
    feat_normed: bool = False
    if_pe: bool = False
    pred_depth: int = 6
    pred_emb_dim: Optional[int] = None
    dropout: float = 0.2
    ckpt: Dict[str, str] = None            # per-backbone checkpoint overrides
    device: str = "cuda:0"

    @classmethod
    def from_config(cls, cfg: Config) -> "SystemSpec":
        meta = cfg.meta
        return cls(
            backbone=meta.model,
            modality_mode=meta.modality_mode,
            crop_size=meta.crop_size,
            n_layer=meta.n_layer,
            feat_normed=meta.feat_normed,
            if_pe=meta.if_pred_pe,
            pred_depth=meta.pred_depth,
            pred_emb_dim=meta.pred_emb_dim,
            dropout=meta.dropout,
            ckpt={"dino": meta.dino_ckpt, "dinov3": meta.dinov3_ckpt,
                  "dinov2": meta.dinov2_ckpt},
            device=cfg.device,
        )


class System(nn.Module):
    def __init__(self, spec: SystemSpec):
        super().__init__()
        if spec.modality_mode not in ("rgb", "normals", "rgb_normals"):
            raise ValueError(f"unknown modality_mode: {spec.modality_mode}")

        self.spec = spec
        self.modality_mode = spec.modality_mode
        self.crop_size = spec.crop_size
        self.n_layer = spec.n_layer
        self.device = spec.device

        # Backbone (frozen). Selection of patch size / embedding handled by the
        # adapter; the adapter itself is a plain object, so the underlying
        # encoder is registered explicitly for .to()/.eval()/state_dict to see it.
        backbone_cls = registry.get("backbones", spec.backbone)
        self.backbone = backbone_cls(ckpt=(spec.ckpt or {}).get(spec.backbone, ""),
                                     feat_normed=spec.feat_normed)
        self.encoder = self.backbone.module
        self.patch_size = self.backbone.patch_size
        self.num_patches = (self.crop_size // self.patch_size) ** 2
        self.model_name = spec.backbone
        self.backbone_dim = self.backbone.embed_dim

        # Feature dimension: one branch is backbone_dim * k_layers, rgb_normals
        # concatenates a second branch encoded by the same backbone.
        k_layers = 1 if isinstance(spec.n_layer, int) else len(spec.n_layer)
        fused = self.backbone_dim * (2 if spec.modality_mode == "rgb_normals" else 1)
        self.embed_dim = fused * k_layers
        self.use_multimodal = spec.modality_mode == "rgb_normals"

        # Predictor (trained). Keep registry indirection on the constructor.
        predictor_factory = registry.get("predictors", spec.predictor)
        pred_embed_dim = self.embed_dim // 2 if spec.pred_emb_dim is None else int(spec.pred_emb_dim)
        self.predictor = predictor_factory(
            num_patches=self.num_patches, embed_dim=self.embed_dim,
            predictor_embed_dim=pred_embed_dim, depth=spec.pred_depth,
            if_pe=spec.if_pe, feat_normed=spec.feat_normed)
        self._init_predictor(self.predictor)
        self.dropout = nn.Dropout(spec.dropout)
        self.feat_normed = self.predictor.feat_normed

    def to_device(self, device: Optional[str] = None) -> "System":
        self.to(device or self.device)
        return self

    @staticmethod
    def _init_predictor(module: nn.Module) -> None:
        """Plain re-init pass over the predictor (draws global torch RNG)."""
        for m in module.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)

    # ---------------------------------------------------------------- feature path
    def _branch_tokens(self, image: torch.Tensor, n_layer) -> torch.Tensor:
        return self.backbone.extract(image, n_layer)

    def encode(self, image: torch.Tensor,
               normals: Optional[torch.Tensor] = None,
               n_layer=None) -> torch.Tensor:
        """Backbone features [B, N, D]; rgb_normals concatenates both branches.
        Require a batched image (the loaders guarantee [B, 3, H, W])."""
        if image.dim() != 4:
            raise ValueError(
                f"encode expects a batched image [B, 3, H, W], got {tuple(image.shape)}")
        layers = self.n_layer if n_layer is None else n_layer

        if self.modality_mode == "rgb":
            return self._branch_tokens(image, layers)
        if self.modality_mode == "normals":
            if normals is None:
                raise ValueError("modality_mode=normals requires normals input")
            return self._branch_tokens(normals, layers)

        h = self._branch_tokens(image, layers)
        if normals is None:
            raise ValueError("modality_mode=rgb_normals requires normals input")
        if h.size(1) != self.num_patches:
            raise ValueError(
                f"token count {h.size(1)} != grid^2 {self.num_patches} "
                f"(model={self.model_name}, patch={self.patch_size}, "
                f"crop={self.crop_size}); choose a divisible crop_size")
        return torch.cat([h, self._branch_tokens(normals, layers)], dim=-1)

    def target_features(self, image, normals=None) -> torch.Tensor:
        with torch.no_grad():
            return self.encode(image, normals)

    def context_features(self, image, normals=None) -> tuple:
        z = self.encode(image, normals)
        p = self.predictor(self.dropout(z))
        return z, p

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        return self.predictor(z)
