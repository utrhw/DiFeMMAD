from difemmad.datasets.base import (
    TrainBatch,
    TrainSample,
    TestSample,
    TrainDataset,
    TestDataset,
    build_dataloader,
    collate_train,
    collate_test,
)
from difemmad.datasets.mvtec3d import MVTec3D
from difemmad.datasets.eyecandies import Eyecandies
from difemmad.datasets.mixture import MixedDataset

# Register the dataset plugins (family "datasets").
import difemmad.datasets._register  # noqa: F401,E402  (side-effect registration)

__all__ = [
    "MVTec3D", "Eyecandies", "MixedDataset",
    "TrainDataset", "TestDataset", "TrainSample", "TrainBatch",
    "TestSample", "build_dataloader",
    "collate_train", "collate_test",
]
