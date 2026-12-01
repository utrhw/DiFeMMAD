"""Built-in ablation/sweep specs (multi-modal defaults, mvtec3d 4-shot base).

``base`` holds the config shared by all points of one axis; each spec sweeps
one config key. Apply further overrides via the CLI (--set).
"""

from difemmad.sweep.spec import SweepSpec

BASE = {
    "meta": {"model": "dino", "modality_mode": "rgb_normals", "crop_size": 224,
             "n_layer": 7, "feat_normed": True, "pred_depth": 6,
             "pred_emb_dim": None, "if_pred_pe": False, "loss_mode": "l2",
             "synth_prob": 0.5, "anomaly_diff_prob": 0.5},
    "data": {"dataset": "mvtec3d", "data_name": "mvtec3d_4shot",
             "batch_size": 8},
}


def _layer_label(v):
    return "l" + (str(v) if not isinstance(v, (list, tuple)) else "_".join(map(str, v)))


SPECS = {
    "n_layer": SweepSpec(
        name="n_layer", axis="meta.n_layer",
        values=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, [4, 7, 11]],
        base=dict(BASE), label=_layer_label),
    "pred_depth": SweepSpec(
        name="pred_depth", axis="meta.pred_depth",
        values=[2, 3, 4, 5, 6, 7, 8, 9], base=dict(BASE), label="pd{}".format),
    "pred_emb_dim": SweepSpec(
        name="pred_emb_dim", axis="meta.pred_emb_dim",
        values=[None, 192, 384, 768, 1152, 1536], base=dict(BASE), label="emb{}"),
    "dropout": SweepSpec(
        name="dropout", axis="meta.dropout",
        values=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], base=dict(BASE), label="drop{}"),
    "synth_prob": SweepSpec(
        name="synth_prob", axis="meta.synth_prob",
        values=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        base=dict(BASE), label="synth{}"),
    "cutpaste_diff_prob": SweepSpec(
        name="cutpaste_diff", axis="meta.anomaly_diff_prob",
        values=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        base=dict(BASE), label="cdiff{}"),
    "modality": SweepSpec(
        name="modality", axis="meta.modality_mode",
        values=["rgb", "rgb_normals"], base=dict(BASE), label="{}"),
    "feat_normed": SweepSpec(
        name="feat_normed", axis="meta.feat_normed",
        values=[False, True], base=dict(BASE), label="normed{}"),
    "backbone": SweepSpec(
        name="backbone", axis="meta.model",
        values=["dino", "dinov3", "dinov2"], base=dict(BASE), label="{}"),
}
