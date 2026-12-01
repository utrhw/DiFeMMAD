"""DiFeMMAD: diffusion-free multimodal anomaly detection with frozen foundation
backbones and a lightweight predictor trained via CutPaste feature synthesis.

Extension points are the component registries exposed here:
`backbones`, `datasets`, `synthesis`, `predictors`, `objectives`.
"""

__version__ = "1.0.0"

# Component registrations are import side effects.
from difemmad import backbones as _backbones  # noqa: E402,F401
from difemmad import predictor as _predictor  # noqa: E402,F401
from difemmad import datasets as _datasets  # noqa: E402,F401
