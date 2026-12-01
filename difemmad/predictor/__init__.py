from difemmad.predictor.vit_predictor import VisionTransformerPredictor, vit_predictor
from difemmad import registry

registry.register("predictors", "vit_predictor")(vit_predictor)

__all__ = ["VisionTransformerPredictor", "vit_predictor"]
