"""Plugin registration."""

from difemmad import registry
from difemmad.datasets.mvtec3d import MVTec3D
from difemmad.datasets.eyecandies import Eyecandies

registry.register("datasets", MVTec3D.name)(MVTec3D)
registry.register("datasets", Eyecandies.name)(Eyecandies)
