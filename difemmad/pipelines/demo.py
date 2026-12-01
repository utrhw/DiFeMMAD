"""Demo: anomaly heatmaps for an arbitrary image folder.

Trained checkpoints only encode the modality contract they were taught:
rgb_models accept plain rgb images; rgb_normals models look for a sibling
`normals/` folder (same basenames, built from xyz via tools/preprocess_mvtec3d_normals.py)
and fall back to zero-normals with a printed warning otherwise.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt

from difemmad.config import load_config
from difemmad.datasets.transforms import build_base_transform
from difemmad.metrics.protocol import _load_system


def _collect_images(folder: Path):
    exts = (".png", ".jpg", ".jpeg")
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in exts)


def demo(image_dir: Path, ckpt: Path, out_dir: Optional[Path] = None,
         device: str = "cuda:0", resize: int = 224, max_images: int = 5) -> None:
    image_dir = Path(image_dir)
    out_dir = out_dir or (ckpt.parent / "demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Access the params.yaml saved next to the checkpoint for an exact model match.
    params = ckpt.parent / "params.yaml"
    overrides: dict = {}
    if params.is_file():
        import yaml
        saved = yaml.safe_load(open(params))
        KEEP = {"model", "modality_mode", "crop_size", "n_layer", "feat_normed",
                "pred_depth", "pred_emb_dim", "if_pred_pe", "dropout"}
        meta = {k: v for k, v in (saved.get("meta") or {}).items() if k in KEEP}
        if meta:
            overrides["meta"] = meta
    overrides.setdefault("device", device)
    cfg = load_config(None, overrides)
    system = _load_system(ckpt, cfg, torch.device(device if torch.cuda.is_available() else "cpu"))

    transform = __import__("torchvision").transforms.Compose(build_base_transform(resize))
    normals_dir = image_dir / "normals"

    for img_path in _collect_images(image_dir)[:max_images]:
        img = PIL.Image.open(img_path).convert("RGB")
        img_t = transform(img).unsqueeze(0).to(device)

        normals = None
        if system.modality_mode == "rgb_normals":
            np_path = normals_dir / img_path.name
            if np_path.is_file():
                normals = transform(PIL.Image.open(np_path).convert("RGB")).unsqueeze(0).to(device)
            else:
                normals = torch.zeros_like(img_t)
                print(f"[demo] no normals for {img_path.name}; zero-normals fallback")

        with torch.inference_mode():
            enc = system.encode(img_t, normals)
            pred = system.predict(enc)
            l = F.mse_loss(enc, pred, reduction="none").mean(dim=2)
            h = w = int(math.sqrt(l.size(1)))
            pix = F.interpolate(l.view(-1, 1, h, w), size=img_t.shape[2:],
                                mode="bilinear", align_corners=False)
            pix = (pix - pix.min()) / (pix.max() - pix.min() + 1e-8)

        heat = pix[0, 0].cpu().numpy()                      # [H, W] in [0, 1]
        heat_rgb = (plt.get_cmap("jet")(heat)[..., :3] * 255).astype(np.uint8)
        base = np.array(img.resize((pix.shape[-1], pix.shape[-2])))
        overlay = (0.5 * base + 0.5 * heat_rgb).astype(np.uint8)
        for name, arr in ((f"{img_path.stem}_overlay.png", overlay),
                          (f"{img_path.stem}_heatmap.png", heat_rgb)):
            PIL.Image.fromarray(arr).save(out_dir / name)
        print(f"[demo] {img_path.name} -> {(out_dir / (img_path.stem + '_overlay.png'))}")
