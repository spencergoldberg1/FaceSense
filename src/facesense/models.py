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


ARCHITECTURE_INFO = {
    "alexnet": {
        "title": "AlexNet",
        "year": 2012,
        "summary": "Five convolution layers and three fully connected layers. Small enough to "
        "follow layer by layer, which makes it the research framework of this project.",
    },
    "resnet18": {
        "title": "ResNet-18",
        "year": 2015,
        "summary": "Eighteen layers with shortcut connections that let the signal skip layers. "
        "Included as a modern comparison.",
    },
    "resnet50": {
        "title": "ResNet-50",
        "year": 2015,
        "summary": "A deeper ResNet with 50 layers. Slower and larger; best on a GPU.",
    },
}


def _layer_detail(module):
    kind = type(module).__name__
    if isinstance(module, nn.Conv2d):
        k, s = module.kernel_size[0], module.stride[0]
        return "conv", f"{module.out_channels} filters of {k}×{k}, stride {s}"
    if isinstance(module, nn.Linear):
        return "linear", f"{module.in_features} → {module.out_features}"
    if isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
        k = module.kernel_size if isinstance(module.kernel_size, int) else module.kernel_size[0]
        return "pool", f"{k}×{k} window"
    if isinstance(module, nn.AdaptiveAvgPool2d):
        return "pool", f"average to {module.output_size}"
    if isinstance(module, nn.ReLU):
        return "activation", "keep positive values"
    if isinstance(module, nn.Dropout):
        return "dropout", f"switch off {module.p:.0%} of units while training"
    if isinstance(module, nn.BatchNorm2d):
        return "norm", "normalize each channel"
    if isinstance(module, nn.Sequential):
        return "block", f"{len(module)} residual blocks"
    return "other", kind


def describe_model(arch, num_classes=7, image_size=224):
    """List a model's layers with their output shapes and parameter counts."""
    model = build_model(arch, num_classes, pretrained=False).eval()
    if arch == "alexnet":  # every layer is small enough to list on its own
        units = [(f"{p}.{n}" if p else n, mod) for p in ("features", "")
                 for n, mod in (model.features if p else model).named_children()
                 if p or n not in ("features", "classifier")]
        units += [(f"classifier.{n}", mod) for n, mod in model.classifier.named_children()]
    else:  # ResNet: one row per stage
        units = list(model.named_children())

    rows = []
    hooks = [
        mod.register_forward_hook(
            lambda _m, _i, out, name=name, mod=mod: rows.append((name, mod, tuple(out.shape[1:])))
        )
        for name, mod in units
    ]
    with torch.no_grad():
        model(torch.zeros(1, 3, image_size, image_size))
    for hook in hooks:
        hook.remove()

    layers = []
    for name, mod, shape in rows:
        kind, detail = _layer_detail(mod)
        layers.append({
            "name": name, "type": type(mod).__name__, "kind": kind, "detail": detail,
            "output": list(shape), "params": sum(p.numel() for p in mod.parameters()),
        })
    return {
        **ARCHITECTURE_INFO[arch],
        "arch": arch,
        "classes": num_classes,
        "input": [3, image_size, image_size],
        "params": sum(p.numel() for p in model.parameters()),
        "layers": layers,
    }
