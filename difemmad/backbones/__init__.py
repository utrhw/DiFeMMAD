"""Backbone registry."""

from difemmad import registry
from difemmad.backbones._impl import DinoBackbone, DinoV2Backbone, DinoV3Backbone

for _cls in (DinoBackbone, DinoV2Backbone, DinoV3Backbone):
    registry.register("backbones", _cls.name)(_cls)

__all__ = ["DinoBackbone", "DinoV2Backbone", "DinoV3Backbone"]
