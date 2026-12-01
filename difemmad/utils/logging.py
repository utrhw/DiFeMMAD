"""Logging helpers: buffered CSV logger, running average, gradient stats.

Derived from FoundAD's logging utils (MIT License; Copyright (c) 2026
FoundAD authors, https://github.com/ymxlzgy/FoundAD) and subsequently
refactored.

`CPU CSVLogger` appends buffered rows in batches; bytes on disk are identical
to per-row writes at flush boundaries.
"""

import torch


class CSVLogger:
    def __init__(self, fname, *argv):
        self.fname = fname
        self.types = []
        self._buf = []
        with open(self.fname, "+a") as f:
            for i, v in enumerate(argv, 1):
                self.types.append(v[0])
                end = "," if i < len(argv) else "\n"
                print(v[1], end=end, file=f)

    def log(self, *argv):
        with open(self.fname, "+a") as f:
            for i, tv in enumerate(zip(self.types, argv), 1):
                end = "," if i < len(argv) else "\n"
                print(tv[0] % tv[1], end=end, file=f)

    def log_buffered(self, *argv):
        row = []
        for fmt, val in zip(self.types, argv):
            row.append(fmt % val)
        self._buf.append(",".join(row))

    def flush(self):
        if not self._buf:
            return
        with open(self.fname, "+a") as f:
            f.write("\n".join(self._buf) + "\n")
        self._buf = []


class AverageMeter:
    """Running average plus observed min/max."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.max = float('-inf')
        self.min = float('inf')
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        try:
            self.max = max(val, self.max)
            self.min = min(val, self.min)
        except Exception:
            pass
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def grad_logger(named_params):
    """Gradient norms of non-bias, multi-dim parameters (qkv blocks marked)."""
    stats = AverageMeter()
    stats.first_layer = None
    stats.last_layer = None
    for n, p in named_params:
        if (p.grad is not None) and not (n.endswith('.bias') or len(p.shape) == 1):
            grad_norm = float(torch.norm(p.grad.data))
            stats.update(grad_norm)
            if 'qkv' in n:
                stats.last_layer = grad_norm
                if stats.first_layer is None:
                    stats.first_layer = grad_norm
    if stats.first_layer is None or stats.last_layer is None:
        stats.first_layer = stats.last_layer = 0.
    return stats
