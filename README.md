# DiFeMMAD

Multimodal anomaly detection with frozen DINO-family backbones and a lightweight
ViT predictor trained through multi-modal CutPaste feature synthesis.

## Scope

- Backbones: DINO ViT-B/8 and DINOv2 ViT-B/14 (reg4) — component-swappable.
- Modalities: `rgb` or `rgb_normals` (two streams through the same frozen backbone).
- Datasets: MVTec 3D-AD, EyeCandies, and combined multi-dataset runs (plugin-based).
- Evaluation: image-level AUROC/AUPR, pixel AUROC, and the official MVTec 3D-AD
  AU-PRO protocol at configurable FPR limits; per-class, per-defect-type
  (detailed), and native-GT-resolution (native) protocols.

## Setup

```bash
pip install -r requirements.txt
```

Backbone code is fetched via torch.hub; the pretrained backbone weights are
fetched automatically on first use into the weight directory below, so no
manual download is needed.

Paths are configurable via environment variables (defaults resolve inside the repo):

- `DIFEMMAD_WEIGHTS` — backbone weight directory (default: `./weights`)
- `DIFEMMAD_DATA_ROOT` — dataset root (default: `./data`; few-shot subsets under
  `<root>/few_shot`, test sets at `<root>/mvtec3d`, `<root>/eyecandies`, ...)

## Data preparation

Download [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) and place it under `$DIFEMMAD_DATA_ROOT/mvtec3d`. The
`rgb_normals` mode requires a surface-normal image (`normals/<stem>.png`) next
to every `rgb/` and `xyz/` sample; these are computed from the organized
point clouds:

```bash
pip install tifffile tqdm
python tools/mvtec3d_normals.py --root $DIFEMMAD_DATA_ROOT/mvtec3d --in-place
```

This walks every `xyz/*.tiff` in the dataset and writes `normals/*.png`
siblings (grid central-difference normals, RGB-encoded).

Download [Eyecandies](https://eyecan-ai.github.io/eyecandies/download) and place it under `$DIFEMMAD_DATA_ROOT/eyecandies`. 
Eyecandies requires no preprocessing, it already ships RGB-encoded surface normals.


Then create the few-shot training subsets from the dataset, e.g.:

```bash
python -m difemmad sample --source $DIFEMMAD_DATA_ROOT/mvtec3d \
    --target $DIFEMMAD_DATA_ROOT/few_shot/mvtec3d_4shot --num-samples 4 \
    --deterministic
```


## Usage

```bash
# setting environment variables
export DIFEMMAD_WEIGHTS=/path/to/weights
export DIFEMMAD_DATA_ROOT=/path/to/datasets

# train (defaults to the multi-modal dino config)
python -m difemmad train --data-name mvtec3d_4shot \
    --data-path $DIFEMMAD_DATA_ROOT/few_shot \
    --test-root $DIFEMMAD_DATA_ROOT/mvtec3d --device cuda:0

# evaluate a checkpoint (standard | native | detailed). The run's saved
# params.yaml (next to the ckpt, or under --run-dir) is used as the base
# config, so the system is rebuilt with the exact training-time shapes; CLI
# flags and --set still override it.
python -m difemmad evaluate --ckpt logs/mvtec3d_4shot/<run>/train-last.pth.tar \
    --protocol standard --test-root $DIFEMMAD_DATA_ROOT/mvtec3d

# swap a component via --set (typed config, python literals accepted)
python -m difemmad train --set meta.model=dinov2 meta.crop_size=392

# ablation sweeps (built-in specs: n_layer, pred_depth, pred_emb_dim, dropout,
# synth_prob, cutpaste_diff_prob/per-axis; --dry-run lists the run matrix)
python -m difemmad sweep --spec pred_depth --epochs 1000

# demo heatmaps for arbitrary images
python -m difemmad demo --images <folder> --ckpt <ckpt>

# inference benchmark
python -m difemmad benchmark --ckpt <ckpt>
```

Outputs: run dir holds `params.yaml`, `train.csv` (per-step loss),
`train-last.pth.tar` (predictor-only checkpoint), plus `<tag>_eval.csv`,
`<tag>_native_eval.csv`, `<tag>_detailed.csv` after evaluation.

## Layout

```
difemmad/
├── backbones/     hub adapters (build, weights, unified token extraction)
├── datasets/      mvtec3d + eyecandies plugins, mixture (combined), transforms, samplers
├── synthesis/     CutPaste synthesis (multi-modal, frozen RNG draw order)
├── predictor/     trained ViT predictor (+ vendored layer implementations)
├── objectives/    l2 / smooth_l1 feature-reconstruction losses
├── training/      System assembly (backbone+predictor+objective), trainer, checkpointing
├── scoring/       token-score computation, smoothing, K-top/CFM image scores
├── metrics/       AUROC/AUPR, official PRO curve + integration, protocol evaluators
├── sweep/         declarative sweep specs + in-process runner
├── pipelines/     thin orchestration used by the CLI
├── tools/         inference benchmark
cli.py             python -m difemmad
configs/           example experiment YAMLs
tools/mvtec3d_normals.py   surface-normal computation from xyz clouds
```

## Reproducibility

Training consumes global RNG in a frozen order: seeds 42 (python `random`) /
0 (numpy) / 0 (torch); per step, CutPaste synthesis runs before the
clean/synth coin. Values published were obtained with `num_workers=8`.

## Acknowledgements
This repo utilizes [DINOv2](https://github.com/facebookresearch/dinov2) and [DINO](https://github.com/facebookresearch/dino). Thanks to [FoundAD](https://github.com/ymxlzgy/FoundAD) ([arXiv](http://arxiv.org/abs/2510.01934)) for the inspiration.

## Citation
```bibtex
@misc{aberle2026revisitingfewshotmultimodalanomaly,
      title={Revisiting Few-Shot Multimodal Anomaly Detection without Heuristic Pre- and Post-Processing}, 
      author={Moritz Aberle and Steven Landgraf and Markus Ulrich},
      year={2026},
      eprint={2612.02050},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.02050}, 
}


