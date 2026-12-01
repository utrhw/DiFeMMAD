"""Training objectives: predict backbone features from backbone features."""

from difemmad import registry


@registry.register("objectives", "l2")
def l2_loss(target, predicted):
    return torch_mse(target, predicted)


@registry.register("objectives", "smooth_l1")
def smooth_l1_loss(target, predicted):
    import torch.nn.functional as F
    return F.smooth_l1_loss(target.flatten(0, 1), predicted.flatten(0, 1),
                            reduction="mean")


def torch_mse(target, predicted):
    import torch.nn.functional as F
    return F.mse_loss(target.flatten(0, 1), predicted.flatten(0, 1),
                      reduction="mean")


def build(name: str):
    from difemmad import registry
    return registry.get("objectives", name)
