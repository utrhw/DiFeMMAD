"""python -m difemmad: train | evaluate | demo | sample | sweep | benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _common_overrides(args) -> dict:
    data = {}
    if getattr(args, "dataset", None):
        data["dataset"] = args.dataset
    if getattr(args, "data_name", None):
        data["data_name"] = args.data_name
    if getattr(args, "data_path", None):
        data["data_path"] = args.data_path
    if getattr(args, "test_root", None):
        data["test_root"] = args.test_root
    if getattr(args, "batch_size", None):
        data["batch_size"] = args.batch_size
    overrides = {"device": args.device}
    if data:
        overrides["data"] = data
    meta = {}
    if getattr(args, "model", None):
        meta["model"] = args.model
    if getattr(args, "modality", None):
        meta["modality_mode"] = args.modality
    if getattr(args, "crop_size", None):
        meta["crop_size"] = args.crop_size
    if getattr(args, "n_layer", None):
        meta["n_layer"] = args.n_layer
    if meta:
        overrides["meta"] = meta
    if args.set:
        from difemmad.config import parse_set_overrides
        extra = parse_set_overrides(args.set)
        for k, v in extra.items():
            if isinstance(v, dict) and isinstance(overrides.get(k), dict):
                overrides[k].update(v)
            else:
                overrides[k] = v
    return overrides


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="difemmad",
        description="DiFeMMAD: multimodal anomaly detection with frozen DINO backbones")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p, eval_needed=False):
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--model", default=None, help="dino | dinov3 | dinov2")
        p.add_argument("--modality", default=None, help="rgb | rgb_normals")
        p.add_argument("--crop-size", type=int, default=None)
        p.add_argument("--n-layer", type=str, default=None, help="int or 4,7,11")
        p.add_argument("--dataset", default=None, help="mvtec3d | eyecandies | combined")
        p.add_argument("--data-name", default=None)
        p.add_argument("--data-path", default=None)
        p.add_argument("--test-root", default=None)
        p.add_argument("--batch-size", type=int, default=None)
        p.add_argument("--set", nargs="*", default=[], help="section.key=value overrides")
        if eval_needed:
            p.add_argument("--ckpt", required=True)
            p.add_argument("--run-dir", default=None)

    p_train = sub.add_parser("train", help="train a system")
    add_common(p_train)
    p_train.add_argument("--epochs", type=int, default=None)

    p_eval = sub.add_parser("evaluate", help="evaluate one checkpoint")
    add_common(p_eval, eval_needed=True)
    p_eval.add_argument("--protocol", default="standard",
                        choices=["standard", "native", "detailed"])

    p_demo = sub.add_parser("demo", help="heatmap overlays for an image folder")
    add_common(p_demo, eval_needed=True)
    p_demo.add_argument("--images", required=True)
    p_demo.add_argument("--out-dir", default=None)

    p_sample = sub.add_parser("sample", help="few-shot subset sampling")
    add_common(p_sample)
    p_sample.add_argument("--source", required=True)
    p_sample.add_argument("--target", required=True)
    p_sample.add_argument("--mode", default="mvtec3d", choices=["mvtec3d", "eyecandies"])
    p_sample.add_argument("--num-samples", type=int, default=1)
    p_sample.add_argument("--split", default="train")
    p_sample.add_argument("--deterministic", action="store_true")
    p_sample.add_argument("--seed", type=int, default=None)

    p_sweep = sub.add_parser("sweep", help="run a builtin sweep (ablation axis)")
    add_common(p_sweep)
    p_sweep.add_argument("--spec", required=True,
                         help="builtin spec name (n_layer, pred_depth, ...)")
    p_sweep.add_argument("--epochs", type=int, default=None)
    p_sweep.add_argument("--eval-only", action="store_true")
    p_sweep.add_argument("--dry-run", action="store_true")

    p_bench = sub.add_parser("benchmark", help="inference benchmark of one ckpt")
    add_common(p_bench, eval_needed=True)

    args = ap.parse_args(argv)
    if args.n_layer and "," in str(args.n_layer):
        args.n_layer = [int(x) for x in str(args.n_layer).split(",")]
    elif args.n_layer is not None:
        try:
            args.n_layer = int(args.n_layer)
        except ValueError:
            pass

    if args.cmd == "train":
        if args.epochs is not None:
            args.set = list(args.set) + [f"optimization.epochs={args.epochs}"]
        from difemmad.pipelines.train import train
        train(_common_overrides(args))
        return 0
    if args.cmd == "evaluate":
        from difemmad.pipelines.evaluate import evaluate
        csv_path = evaluate(_common_overrides(args), Path(args.ckpt),
                            protocol=args.protocol,
                            run_dir=Path(args.run_dir) if args.run_dir else None)
        print(f"metrics written to {csv_path}")
        return 0
    if args.cmd == "demo":
        from difemmad.pipelines.demo import demo
        demo(Path(args.images), Path(args.ckpt),
             out_dir=Path(args.out_dir) if args.out_dir else None,
             device=args.device)
        return 0
    if args.cmd == "sample":
        from difemmad.pipelines.sample import sample
        sample(Path(args.source), Path(args.target), mode=args.mode,
               num_samples=args.num_samples, split=args.split,
               deterministic=args.deterministic, seed=args.seed)
        return 0
    if args.cmd == "sweep":
        from difemmad.sweep.builtin_specs import SPECS
        from difemmad.sweep import run_sweep
        if args.spec not in SPECS:
            sys.exit(f"unknown spec {args.spec!r} (available: {sorted(SPECS)})")
        agg = run_sweep(SPECS[args.spec], device=args.device, epochs=args.epochs,
                        eval_only=args.eval_only, dry_run=args.dry_run)
        print(f"aggregated -> {agg}")
        return 0
    if args.cmd == "benchmark":
        from difemmad.tools.benchmark import run_benchmark
        csv_path = run_benchmark(Path(args.ckpt), _common_overrides(args),
                                 run_dir=Path(args.run_dir) if args.run_dir else None)
        print(f"benchmark written to {csv_path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
