"""Backbone adapters: DINO (ViT-B/8), DINOv3 (ViT-B/16), DINOv2 (ViT-B/14 reg4)."""

import sys
import types
from pathlib import Path

import torch

from difemmad.backbones.base import _concat_layers, _walk_blocks, freeze, load_weights


def _load_dinov2_hub_repo():
    """Build DINOv2 from the Hub's model code with the same construction as the
    reference (patch 14, img 518, init_values 1e-5, 4 register tokens), then
    load the pretrained weights locally. `dinov2.*` must resolve to the HUB
    copy; any other installed `dinov2` package (e.g. a vendored copy in some
    other repo on sys.path) shadows it and breaks the imports, so conflicting
    bindings are purged and the hub repo dir is pinned to sys.path front."""
    cache_dir = Path(torch.hub.get_dir())
    repo_dir = cache_dir / "facebookresearch_dinov2_main"
    if not repo_dir.is_dir():
        import urllib.request
        zipball = cache_dir / "main.zip"
        if not zipball.is_file():
            urllib.request.urlretrieve(
                "https://github.com/facebookresearch/dinov2/zipball/main", zipball)
        import zipfile
        with zipfile.ZipFile(zipball) as zf:
            zf.extractall(cache_dir)
    for name in [m for m in sys.modules if m == "dinov2" or m.startswith("dinov2.")]:
        del sys.modules[name]
    resolved = str(repo_dir.resolve())
    if resolved in sys.path:
        sys.path.remove(resolved)
    sys.path.insert(0, resolved)

    import importlib
    vits = importlib.import_module("dinov2.models.vision_transformer")
    module = vits.vit_base(patch_size=14, img_size=518, block_chunks=0,
                           init_values=1e-5, num_register_tokens=4).eval()
    _restore_legacy_attention(module)
    return module


def _restore_legacy_attention(module: torch.nn.Module) -> None:
    """The hub's Attention now uses fused SDPA, whose kernel rounding differs
    from the reference-era explicit-matmul attention (~1e-5 fp32 drift over 12
    blocks). Binding the legacy forward restores the reference backbone
    numerics; weight layout is unchanged (qkv/proj)."""
    from dinov2.layers.attention import Attention as HubAttention

    def legacy_forward(self, x):
        B, N, C = x.shape
        qkv = (self.qkv(x)
               .reshape(B, N, 3, self.num_heads, C // self.num_heads)
               .permute(2, 0, 3, 1, 4))
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    for m in module.modules():
        if isinstance(m, HubAttention):
            m.forward = types.MethodType(legacy_forward, m)


class DinoBackbone:
    name = "dino"
    hub_repo = "facebookresearch/dino:main"
    hub_model = "dino_vitb8"
    patch_size = 8
    default_ckpt = "dino_vitbase8_pretrain.pth"
    weight_url = ("https://dl.fbaipublicfiles.com/dino/"
                  "dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth")

    def __init__(self, ckpt: str = "", feat_normed: bool = False):
        self.feat_normed = feat_normed
        self.module = torch.hub.load(self.hub_repo, self.hub_model, pretrained=False).eval()
        load_weights(self.module, ckpt or self.default_ckpt, self.name,
                     url=self.weight_url)
        freeze(self.module)
        self.embed_dim = self.module.embed_dim

    def extract(self, x: torch.Tensor, layers) -> torch.Tensor:
        # hub's get_intermediate_layers takes only an int here; walk the blocks
        # ourselves: per-selected-layer final norm, [CLS] stripped.
        tokens = self.module.prepare_tokens(x)
        return _walk_blocks(self.module, tokens, layers, strip=slice(1, None),
                            feat_normed=self.feat_normed)


class DinoV3Backbone:
    name = "dinov3"
    hub_repo = "facebookresearch/dinov3"
    hub_model = "dinov3_vitb16"
    patch_size = 16
    default_ckpt = "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"

    def __init__(self, ckpt: str = "", feat_normed: bool = False):
        self.feat_normed = feat_normed
        self.module = torch.hub.load(
            self.hub_repo, self.hub_model, source="github", pretrained=False).eval()
        try:
            load_weights(self.module, ckpt or self.default_ckpt, self.name)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"{e}\nDINOv3 checkpoints are license-gated; obtain "
                f"{self.default_ckpt} from "
                "https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m "
                "and place it in the weight directory.") from e
        freeze(self.module)
        self.embed_dim = self.module.embed_dim

    def extract(self, x: torch.Tensor, layers) -> torch.Tensor:
        layer_ids = list(layers) if isinstance(layers, (list, tuple)) else [layers]
        outs = self.module.get_intermediate_layers(x, n=layer_ids,
                                                   return_class_token=False)
        return _concat_layers(outs, self.feat_normed)


class DinoV2Backbone:
    name = "dinov2"
    hub_repo = "facebookresearch/dinov2"
    hub_model = "dinov2_vitb14_reg4"
    patch_size = 14
    default_ckpt = "dinov2_vitb14_reg4_pretrain.pth"
    weight_url = ("https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/"
                  "dinov2_vitb14_reg4_pretrain.pth")

    def __init__(self, ckpt: str = "", feat_normed: bool = False):
        self.feat_normed = feat_normed
        self.module = _load_dinov2_hub_repo()
        load_weights(self.module, ckpt or self.default_ckpt, self.name,
                     url=self.weight_url)
        freeze(self.module)
        self.embed_dim = self.module.embed_dim

    def extract(self, x: torch.Tensor, layers) -> torch.Tensor:
        # Manual block walk: drop [CLS] + register tokens after the final norm.
        nreg = int(getattr(self.module, "num_register_tokens", 0))
        prepare = getattr(self.module, "prepare_tokens", None) or self.module.prepare_tokens_with_masks
        tokens = prepare(x)
        return _walk_blocks(self.module, tokens, layers, strip=slice(1 + nreg, None),
                            feat_normed=self.feat_normed)
