from pathlib import Path

from torchvision.models import (
    ConvNeXt_Small_Weights,
    ResNet18_Weights,
    convnext_small,
    resnet18,
)


# TRAIN_MODEL = "resnet18"
TRAIN_MODEL = "convnext_small"


MODEL_CONFIGS = {
    "resnet18": {
        "build": resnet18,
        "weights": ResNet18_Weights.DEFAULT,
        "layer": "fc",
    },
    "convnext_small": {
        "build": convnext_small,
        "weights": ConvNeXt_Small_Weights.DEFAULT,
        "layer": "classifier.2",
    },
}


def get_model_config(name):
    return MODEL_CONFIGS[name]


def checkpoint_path(name):
    folder = Path(__file__).resolve().parent / "weights" / name
    return folder / f"{name}_epoch_1.pth"
