"""CLI pipelines: thin orchestration over the core packages."""

from difemmad.pipelines.train import train
from difemmad.pipelines.evaluate import evaluate
from difemmad.pipelines.demo import demo
from difemmad.pipelines.sample import sample

__all__ = ["train", "evaluate", "demo", "sample"]
