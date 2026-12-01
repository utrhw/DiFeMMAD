"""Generic name -> factory registry used by every component interface.

The idiom: each interface module defines its factory signature in its `base.py`
and registers implementations with `@register(FAMILY, "name")`. Pipelines only
ever call `build(FAMILY, name, **kwargs)`, so swapping a component is a config
change, not a code change.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict, List

_REGISTRIES: Dict[str, Dict[str, Callable]] = {}


def register(family: str, name: str) -> Callable:
    """Class/function decorator registering into the named family."""

    def _wrap(obj):
        table = _REGISTRIES.setdefault(family, {})
        if name in table:
            raise KeyError(f"{family}: duplicate registration for {name!r}")
        table[name] = obj
        return obj

    return _wrap


def build(family: str, name: str, *args: Any, **kwargs: Any) -> Any:
    try:
        table = _REGISTRIES[family]
        factory = table[name]
    except KeyError as err:
        raise KeyError(
            f"{family}: unknown component {name!r}"
            + (f" (available: {sorted(table)})" if (_REGISTRIES.get(family)) else "")
        ) from err
    return factory(*args, **kwargs)


def available(family: str) -> List[str]:
    return sorted(_REGISTRIES.get(family, {}))


def get(family: str, name: str) -> Callable:
    return _REGISTRIES[family][name]


def decorator_for(family: str) -> Callable[[str], Callable]:
    """`@register_family_name("tag")` sugar; strictly equivalent to register."""
    return functools.partial(register, family)
