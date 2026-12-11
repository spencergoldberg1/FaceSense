"""Model construction and checkpoints."""

import torch
from torch import nn
from torchvision import models

from .hardware import detect

ARCHITECTURES = ("alexnet", "resnet18", "resnet50")


def build_model(arch, num_classes, pretrained=True):
    """Return a torchvision model with its output layer resized to `num_classes`."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown model '{arch}'; choose from {', '.join(ARCHITECTURES)}")
    model = models.get_model(arch, weights="DEFAULT" if pretrained else None)
    if arch == "alexnet":
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def pick_device(name="auto"):
    return torch.device(detect()["device"] if name == "auto" else name)


def save_checkpoint(path, model, arch, classes, image_size):
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {"arch": arch, "classes": list(classes), "image_size": image_size, "state_dict": state},
        path,
    )


def load_checkpoint(path, device):
    """Load a checkpoint without unpickling arbitrary objects."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["arch"], len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
