"""Composition of dataset plugins under one root (multi-dataset training).

Plugins keep ownership of their own classnames; a class dir in the shared
few-shot root is routed to whichever plugin owns that classname. A third
dataset then works in combined mode by registering its plugin here.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

from difemmad.datasets.base import TrainEntry


class MixedDataset:
    name = "combined"

    def __init__(self, plugins, name: str = "combined"):
        """plugins: list of plugin classes (or instances) in ownership order."""
        self.name = name
        self.plugins = plugins
        self._owner = {}
        for plugin in plugins:
            for cls in plugin.classnames:
                if cls in self._owner:
                    raise KeyError(f"class {cls!r} owned by two plugins")
                self._owner[cls] = plugin

    @property
    def classnames(self) -> List[str]:
        return list(self._owner.keys())

    def collect_train(self, root, *, classnames: Optional[Sequence[str]] = None,
                      **options) -> List[TrainEntry]:
        filter_set = set(classnames) if classnames else None
        classes = set(filter_set) if filter_set else set(self._owner.keys())
        # Root-wide sorted class-dir order: the dataset position determines the
        # sampler's index->file mapping, so it must be reproducible.
        entries: List[TrainEntry] = []
        for cls_dir in sorted(os.listdir(root)):
            full = os.path.join(root, cls_dir)
            if not os.path.isdir(full) or cls_dir not in classes:
                continue
            plugin = self._owner[cls_dir]
            entries.extend(plugin.collect_train(root, classnames=[cls_dir], **options))
        return entries

    def collect_test(self, source, classname: str, *, rgb_index: int = 4,
                     normals_subdir: str = "normals"):
        plugin = self._owner.get(classname)
        if plugin is None:
            raise KeyError(f"unknown class {classname!r} for {self.name}")
        return plugin.collect_test(source, classname, rgb_index=rgb_index,
                                   normals_subdir=normals_subdir)
