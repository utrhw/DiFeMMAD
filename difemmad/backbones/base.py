"""Backbone interface.

A backbone adapter owns everything hub-specific:
  * building the module (torch.hub, pinned revision),
  * loading local weights,
  * extracting intermediate-layer patch tokens with ONE unified semantics:
    `extract(x, layers)` returns the patch-grid tokens [B, N, D] per selected
    forward layer (CLS/register tokens stripped, final LayerNorm applied per
    selected layer), `layers` being an int or a list (multi-layer features).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
import torch
import torch.nn as nn

from difemmad.config import weights_dir


@runtime_checkable
class Backbone(Protocol):
    name: str
    patch_size: int
    embed_dim: int
    module: nn.Module

    def extract(self, x: torch.Tensor, layers) -> torch.Tensor: ...


def load_weights(module: nn.Module, ckpt: Optional[str], tag: str,
                 prefixes=("model", "teacher", "student"),
                 url: Optional[str] = None) -> None:
    """Load a backbone checkpoint, unwrapping a dict/prefix if present.

    Relative names resolve under the weight directory. If the file is missing
    and `url` is set, it is downloaded there once; otherwise the error names
    the file so it can be obtained manually.
    """
    if not ckpt:
        return
    path = Path(ckpt if ckpt.startswith("/") else weights_dir() / ckpt)
    if not path.is_file():
        if url is None:
            raise FileNotFoundError(
                f"[{tag}] backbone checkpoint not found: {path}\n"
                "Download it manually or pass --ckpt with an absolute path.")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{tag}] downloading weights from {url} ...")
        tmp = path.with_suffix(path.suffix + ".download")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    state = torch.load(str(path), map_location="cpu")
    if isinstance(state, dict):
        for p in prefixes:
            if p in state and isinstance(state[p], dict):
                state = state[p]
                break
    missing, unexpected = module.load_state_dict(state, strict=False)
    print(f"[{tag}] weights loaded (missing={len(missing)}, "
          f"unexpected={len(unexpected)}) from {path}")


def freeze(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad = False
    return module


def _selected_layers(layer_ids: Sequence[int], num_blocks: int) -> List[int]:
    return [i for i in (layer_ids if isinstance(layer_ids, (list, tuple)) else [layer_ids])
            if i < num_blocks]


def _concat_layers(outs, feat_normed: bool) -> torch.Tensor:
    """Optional per-layer L2 normalization (the reference `feat_normed` flag),
    applied to the EXTRACTED features before concatenation."""
    if feat_normed:
        outs = [torch.nn.functional.normalize(o, dim=-1) for o in outs]
    return torch.cat(outs, dim=-1)


def _walk_blocks(encoder, x: torch.Tensor, layer_ids: Sequence[int], strip: slice,
                 feat_normed: bool = False):
    """Forward through the blocks collecting `enc.norm`-normalized outputs of
    the selected layers; `strip` slices away CLS (+ register) tokens."""
    layer_ids = _selected_layers(layer_ids, len(encoder.blocks))
    outs = []
    for i, blk in enumerate(encoder.blocks):
        x = blk(x)
        if i in layer_ids:
            outs.append(encoder.norm(x)[:, strip, :])
    return _concat_layers(outs, feat_normed)
