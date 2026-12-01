"""Batch-composition samplers for few-shot training.

PadToBatchSampler: pads short few-shot sets with replacement to one full batch.
EpochShuffleSampler: deterministic per-epoch order from its own generator
seeded with `seed + epoch` — no global torch RNG draws.
"""

import random
from typing import Iterator, List

import torch
from torch.utils.data import Sampler


class PadToBatchSampler(Sampler[int]):
    def __init__(self, data_source, batch_size: int):
        self.data_source = data_source
        self.batch_size = int(batch_size)

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        if n >= self.batch_size:
            yield from range(n)
            return

        indices: List[int] = list(range(n))
        while len(indices) < self.batch_size:
            indices.append(random.randrange(n))
        yield from indices

    def __len__(self) -> int:
        n = len(self.data_source)
        return n if n >= self.batch_size else self.batch_size

    def set_epoch(self, epoch: int) -> None:
        pass


class EpochShuffleSampler(Sampler[int]):
    def __init__(self, data_source, seed: int = 0):
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        yield from torch.randperm(len(self.data_source), generator=g).tolist()

    def __len__(self) -> int:
        return len(self.data_source)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
