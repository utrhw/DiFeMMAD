"""Declarative sweep specification.

A spec is a minimal description of an experiment grid:
    name          run-tag base (each value appends a distinguishing suffix)
    axis          config key path ("meta.pred_depth")
    values        the values to sweep
    base          static config overrides shared by all runs
    label         optional callable(value) -> run-tag suffix (default: str(v))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


@dataclass
class SweepSpec:
    name: str
    axis: str
    values: List[Any]
    base: Dict[str, Any] = field(default_factory=dict)
    label: Callable[[Any], str] = str

    def overrides(self, value: Any) -> Dict[str, Any]:
        """Full config overrides for one grid point."""
        out = dict(self.base)
        node = out
        parts = self.axis.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
        return out

    def tag(self, value: Any) -> str:
        return f"{self.name}__{self.label(value)}"
