"""Anomaly synthesis interface.

A Synthesizer transforms a batch of clean samples into (clean, synthesized)
versions using cut/paste style corruptions. Draw order IS the interface: the
trainer consumes the global python `random` module in a fixed sequence
(per sample: shared/independent coin, subtype coin, region draws — see the
CutPaste docstring), and checkpoint-level reproducibility depends on that
sequence staying unchanged.
"""

from typing import Dict, Optional

import torch


class Synthesizer:
    name = "base"

    def __call__(self, modalities: Dict[str, Optional[torch.Tensor]],
                 subclasses, fg=None) -> Dict[str, Optional[torch.Tensor]]:
        raise NotImplementedError
