import torch
from torch import nn
from torchvision.transforms import Normalize

from config import checkpoint_path, get_model_config


def get_normalize(name):
    settings = get_model_config(name)["weights"].transforms()
    return Normalize(mean=settings.mean, std=settings.std)


def create_model(name, num_classes, *, pretrained):
    config = get_model_config(name)
    weights = config["weights"] if pretrained else None
    model = config["build"](weights=weights)
    model.requires_grad_(False)

    parent_path, _, attribute = config["layer"].rpartition(".")
    parent = model.get_submodule(parent_path)

    old_layer = getattr(parent, attribute)
    layer = nn.Linear(old_layer.in_features, num_classes)
    setattr(parent, attribute, layer)

    model.eval()
    if pretrained:
        layer.train()

    return model, layer


def load_model(name, device):
    checkpoint = torch.load(checkpoint_path(name), map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model, _ = create_model(name, len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, classes, checkpoint["epoch"]
