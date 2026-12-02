"""Typed experiment configuration.

One experiment = `configs/<experiment>.yaml`; CLI flags override specific
fields; `--set a.b=v` applies YAML-literal overrides for anything not exposed
as a flag. Every derived value (data roots, run dirs, checkpoint paths) is a
computed property, resolved in exactly one place here.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]


def weights_dir() -> Path:
    return Path(os.environ.get("DIFEMMAD_WEIGHTS", _REPO_ROOT / "weights"))


def data_root() -> Path:
    return Path(os.environ.get("DIFEMMAD_DATA_ROOT", _REPO_ROOT / "data"))


def resolve_repo_relative(path: str) -> Path:
    """Absolute paths pass through; otherwise paths are relative to the repo."""
    p = Path(path)
    return p if p.is_absolute() else (_REPO_ROOT / p)


@dataclasses.dataclass
class Meta:
    model: str = "dino"                  # backbone registry name
    modality_mode: str = "rgb_normals"   # rgb | rgb_normals
    pred_depth: int = 6
    pred_emb_dim: Optional[int] = None   # None -> embed_dim // 2
    if_pred_pe: bool = False
    dropout: float = 0.2
    n_layer: Any = 7                     # int or list of ints (multi-layer features)
    feat_normed: bool = True
    crop_size: int = 224
    loss_mode: str = "l2"                # l2 | smooth_l1
    use_bfloat16: bool = False
    cudnn_benchmark: bool = False
    synth_prob: float = 0.5
    anomaly_method: str = "cutpaste"
    anomaly_diff_prob: float = 0.5
    normals_subdir: str = "normals"
    rgb_index: int = 0
    use_fg_mask: bool = False
    fg_dir: str = "fg"
    require_normals: bool = True
    dino_ckpt: str = ""                  # relative to the weights dir
    dinov3_ckpt: str = ""
    dinov2_ckpt: str = ""


@dataclasses.dataclass
class Data:
    dataset: str = "mvtec3d"             # mvtec3d | eyecandies | combined
    data_path: str = ""                  # few-shot root; default <- data_root()/few_shot
    data_name: str = ""                  # e.g. mvtec3d_4shot
    classnames: List[str] = dataclasses.field(default_factory=list)  # empty = all
    test_root: str = ""                  # evaluated dataset root
    train_root: str = ""                 # derived from data_path/data_name unless set
    batch_size: int = 8
    num_workers: int = 8
    mask_native: bool = False
    pin_mem: bool = True
    use_hflip: bool = True
    use_vflip: bool = True
    use_rotate90: bool = True
    use_color_jitter: bool = True
    use_gray: bool = True
    use_blur: bool = True

    @property
    def few_shot_root(self) -> Path:
        if self.data_path:
            return resolve_repo_relative(self.data_path)
        return data_root() / "few_shot"

    @property
    def train_root_path(self) -> Path:
        if self.train_root:
            return resolve_repo_relative(self.train_root)
        return self.few_shot_root / self.data_name

    @property
    def test_root_path(self) -> Path:
        if self.test_root:
            return resolve_repo_relative(self.test_root)
        return data_root() / self.dataset


@dataclasses.dataclass
class Optimization:
    epochs: int = 1000
    lr: float = 0.001
    weight_decay: float = 0.0001
    lr_config: str = "cosine"            # const | step | cosine | cosine_warmup
    min_lr: float = 0.0001
    warmup_epoch: int = 100
    step_size: int = 300
    gamma: float = 0.1
    save_last_every: int = 250


@dataclasses.dataclass
class Testing:
    K_top_mvtec3d: int = 1
    K_top_eyecandies: int = 1
    pro_integration_limit: List[float] = dataclasses.field(
        default_factory=lambda: [0.01, 0.05, 0.1, 0.3])
    pro_approximate: bool = False
    pro_approximate_scale: int = 4
    anomaly_map_smoothing: dict = dataclasses.field(default_factory=dict)
    segmentation_vis: bool = False
    plot_iauroc_curves: bool = False
    benchmark: bool = False


@dataclasses.dataclass
class Logging:
    folder: str = ""                     # run dir; derived unless set
    write_tag: str = "train"

    @property
    def run_dir(self) -> Path:
        if not self.folder:
            return _REPO_ROOT / "logs" / "run"
        p = Path(self.folder)
        return p if p.is_absolute() else (_REPO_ROOT / p)


@dataclasses.dataclass
class Config:
    mode: str = "train"
    device: str = "cuda:0"
    meta: Meta = dataclasses.field(default_factory=Meta)
    data: Data = dataclasses.field(default_factory=Data)
    optimization: Optimization = dataclasses.field(default_factory=Optimization)
    testing: Testing = dataclasses.field(default_factory=Testing)
    logging: Logging = dataclasses.field(default_factory=Logging)
    tag: str = ""                        # appended to the derived run dir name

    def derived_run_dir(self) -> Path | None:
        """logs/<data_name>/<model>__<tag>, for unset logging.folder."""
        if self.logging.folder:
            return None
        leaf = self.meta.model + (f"__{self.tag}" if self.tag else "")
        return resolve_repo_relative(f"logs/{self.data.data_name or 'run'}/{leaf}")


def _apply(dc: Any, values: Dict[str, Any]) -> Any:
    """Dict -> dataclass; unknown keys raise (typos in experiment files should
    fail loudly, not silently no-op); nested dataclasses recurse."""
    out = copy.deepcopy(dc)
    known = {field.name for field in dataclasses.fields(type(out))}
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"unknown key {key!r} for {type(out).__name__}")
        current = getattr(out, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            setattr(out, key, _apply(current, value))
        else:
            setattr(out, key, value)
    return out


def parse_set_overrides(pairs: List[str]) -> Dict[str, Any]:
    """`--set section.field=value` -> nested dict; values parsed as YAML literals."""
    out: Dict[str, Any] = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        node: Dict[str, Any] = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def load_config(experiment: Optional[Path], overrides: Dict[str, Any]) -> Config:
    """Build a Config from an experiment YAML (or all defaults), apply
    overrides, then derive `logging.folder` when it was not set explicitly."""
    base: Dict[str, Any] = {}
    if experiment is not None:
        experiment = Path(experiment)
        if not experiment.is_absolute():
            experiment = _REPO_ROOT / "configs" / experiment
        with open(experiment) as f:
            base = yaml.safe_load(f) or {}
    merged = {**base, **overrides}

    cfg = Config()
    for name, value in merged.items():
        if not hasattr(cfg, name):
            raise KeyError(f"unknown config section: {name!r}")
        current = getattr(cfg, name)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            setattr(cfg, name, _apply(current, value))
        else:
            setattr(cfg, name, value)

    if not cfg.logging.folder:
        derived = cfg.derived_run_dir()
        cfg.logging.folder = str(derived.relative_to(_REPO_ROOT))
    return cfg


def load_run_config(ckpt, overrides: Dict[str, Any],
                    run_dir: Optional[Path] = None) -> Tuple[Config, Path]:
    """Config for evaluating a checkpoint: reuse the run's saved params.yaml.

    The run dir is `run_dir` when given, else the checkpoint's parent directory
    (checkpoints live inside their run dir). If that dir holds a params.yaml it
    is used as the base experiment config; CLI flags / --set overrides still win
    on top. The second return value is the resolved run dir (output files of
    evaluate / benchmark go there).
    """
    run_dir = Path(run_dir) if run_dir is not None else Path(ckpt).parent
    params = (run_dir / "params.yaml").resolve()
    if params.is_file():
        cfg = load_config(params, overrides)
    else:
        print(f"[difemmad] no params.yaml under {run_dir}; building the system "
              "from defaults + CLI flags only (predictor shapes may mismatch "
              "the checkpoint)")
        cfg = load_config(None, overrides)
    return cfg, run_dir


def save_params(cfg: Config, out_path: str | Path) -> None:
    with open(out_path, "w") as f:
        yaml.safe_dump(dataclasses.asdict(cfg), f, default_flow_style=False, sort_keys=False)
