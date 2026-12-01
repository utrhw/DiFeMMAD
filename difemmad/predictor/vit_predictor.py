"""The trained ViT predictor.

Derived from Meta's DINOv2 implementation (Apache-2.0; see
https://github.com/facebookresearch/dinov2). The module tree (names, shapes,
init order) must stay stable: checkpoints trained with earlier revisions load
into this class.

Draw order note: `torch.linspace` (drop_path schedule) and the module init
(apply) consume global torch RNG at construction time; keep construction
ordered after backbone loading.
"""

from functools import partial
import math

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_

from difemmad.utils.tensors import trunc_normal_ as _trunc_normal_
from .layers.block import Block


class VisionTransformerPredictor(nn.Module):
    def __init__(
        self,
        num_patches,
        embed_dim=768,
        predictor_embed_dim=384,
        depth=6,
        num_heads=12,
        mlp_ratio=4.0,
        if_pe=True,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        **kwargs,
    ):
        super().__init__()
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.init_std = init_std
        self.if_pe = if_pe
        self.if_rope = kwargs.get("if_rope", False)
        if self.if_pe:
            if self.if_rope:
                raise NotImplementedError("RoPE predictor positionals are not implemented")
            self.predictor_pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, predictor_embed_dim), requires_grad=False)
            _trunc_normal_(self.predictor_pos_embed, std=self.init_std)
        else:
            self.predictor_pos_embed = None

        self.predictor_blocks = nn.ModuleList([
            Block(
                dim=predictor_embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.predictor_norm = norm_layer(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim, bias=True)

        self.apply(self._init_weights)
        self.fix_init_weight()

        # Optional L2 normalization of the predicted tokens (parameter-free).
        self.feat_normed = kwargs.get("feat_normed", False)

    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.predictor_blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        B = x.size(0)

        x = self.predictor_embed(x)

        if self.if_pe:
            x = x + self.predictor_pos_embed.repeat(B, 1, 1)

        residuals = x.clone()
        for blk in self.predictor_blocks:
            x = blk(x) + residuals
        x = self.predictor_norm(x)
        x = self.predictor_proj(x)

        if self.feat_normed:
            x = torch.nn.functional.normalize(x, dim=-1)
        return x


def vit_predictor(**kwargs):
    return VisionTransformerPredictor(
        mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
