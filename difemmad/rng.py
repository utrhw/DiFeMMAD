"""Reproducibility contract: every stochastic consumer draws from ONE named
stream, derived deterministically from a single run seed.

Streams and their consumers (do not change draw order within a stream):
    "synth"   CutPaste synthesis (python `random`-equivalent draws, per sample)
    "aug"     dataset transforms (geometric augs, per worker/epoch)
    "loader"  shuffling / sampler order
    "init"    model construction (predictor param init, trunc_normal draws)

A worker derives its private streams as stream(seed, worker_id, stream_name),
so augmentations never reseeding-alias with synthesis. See tests/golden for the
pinned sequences that make the contract testable.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import torch


def _stable_int(*parts) -> int:
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "little")


@dataclass
class RNG:
    """A single named stream: python random + numpy + torch generators in
    lockstep. ``key`` is the fully resolved integer seed (see RngStreams)."""

    name: str
    key: int
    _py: random.Random = field(init=False, repr=False)
    _np: np.random.Generator = field(init=False, repr=False)
    _torch: torch.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._py = random.Random(self.key)
        self._np = np.random.default_rng(self.key)
        self._torch = torch.Generator()
        self._torch.manual_seed(self.key)

    def rand(self) -> float:
        return self._py.random()

    def randint(self, a: int, b: int) -> int:
        return self._py.randint(a, b)

    def choice(self, seq):
        return self._py.choice(list(seq))

    def coin(self, p: float) -> bool:
        return self._py.random() < p

    def normal(self, loc: float = 0.0, scale: float = 1.0) -> float:
        return float(self._np.normal(loc, scale))

    def randn_torch(self, *shape, device="cpu", dtype=torch.float32):
        return torch.randn(*shape, device=device, dtype=dtype, generator=self._torch)


@dataclass
class RngStreams:
    """Named streams of one run. Construct once in the entry point; pass
    individual streams (never the whole bundle) down into components so the
    components stay testable."""

    seed: int
    rank: int = 0
    worker: int = 0
    _cache: Dict[str, RNG] = field(default_factory=dict, repr=False)

    def get(self, name: str) -> RNG:
        if name not in self._cache:
            key = _stable_int(self.seed, self.rank, self.worker, name)
            self._cache[name] = RNG(name, key)
        return self._cache[name]
