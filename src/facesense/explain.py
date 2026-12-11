"""Look inside AlexNet: what it receives, what each layer responds to, where it looked."""

import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

from .data import IMAGENET_MEAN, IMAGENET_STD, build_transform
from .faces import detect_faces
from .models import load_checkpoint, pick_device

# Position of the ReLU after each of AlexNet's five convolutions in `model.features`
CONV_RELUS = {1: "conv1", 4: "conv2", 7: "conv3", 9: "conv4", 11: "conv5"}
TILE = 96
CHANNELS_SHOWN = 8
DISTORTION_SAMPLES = 8


def _png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _denormalize(tensor):
    """Turn a network input back into a picture."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    array = (tensor.cpu() * std + mean).clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array)


def _gray(channel):
    """One feature map as a picture, scaled so its weakest cell is black and strongest white."""
    low, high = channel.min(), channel.max()
    scaled = (channel - low) / (high - low).clamp(min=1e-6)
    image = Image.fromarray(scaled.mul(255).byte().numpy(), "L")
    return image.resize((TILE, TILE), Image.NEAREST)  # nearest keeps the true grid visible


def _heat(values):
    """Blue to red colors for values between 0 and 1."""
    r = np.clip(1.5 - abs(4 * values - 3), 0, 1)
    g = np.clip(1.5 - abs(4 * values - 2), 0, 1)
    b = np.clip(1.5 - abs(4 * values - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def explain(checkpoint_path, image, class_name=None, detect=True, device="auto"):
    """Describe how an AlexNet model processes one image (the largest face, if any is found)."""
    device = pick_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    if checkpoint["arch"] != "alexnet":
        raise ValueError("the inspector is only available for AlexNet models")
    classes = checkpoint["classes"]
    if class_name is not None and class_name not in classes:
        raise ValueError(f"unknown class '{class_name}'")
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False  # lets us keep the intermediate values

    image = ImageOps.exif_transpose(image).convert("RGB")
    boxes = detect_faces(image) if detect else []
    crop = image.crop(boxes[0]) if boxes else image
    size = checkpoint["image_size"]
    x = build_transform(size)(crop).unsqueeze(0).to(device)

    # Run the convolution layers by hand, keeping what each one produces.
    layers, h, last = [], x, None
    for i, layer in enumerate(model.features):
        h = layer(h)
        if i in CONV_RELUS:
            layers.append((CONV_RELUS[i], h.detach().cpu()[0]))
        if i == max(CONV_RELUS):
            last = h
            last.retain_grad()
    logits = model.classifier(torch.flatten(model.avgpool(h), 1))
    probabilities = logits.softmax(1)[0].detach().cpu()
    target = classes.index(class_name) if class_name else int(probabilities.argmax())

    # Grad-CAM: which parts of the last convolution layer raised this class's score.
    model.zero_grad()
    logits[0, target].backward()
    weights = last.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * last.detach()).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[0, 0].cpu()
    cam = (cam / cam.max().clamp(min=1e-8)).numpy()
    seen = _denormalize(x[0])
    blended = 0.55 * np.asarray(seen) / 255 + 0.45 * _heat(cam)
    overlay = Image.fromarray((blended.clip(0, 1) * 255).astype(np.uint8))

    # The random changes training applies to this same picture.
    train_transform = build_transform(size, train=True)
    distorted = [
        _png(_denormalize(train_transform(crop)).resize((TILE, TILE)))
        for _ in range(DISTORTION_SAMPLES)
    ]

    return {
        "face_box": list(boxes[0]) if boxes else None,
        "input": _png(seen),
        "scores": dict(zip(classes, probabilities.tolist(), strict=True)),
        "cam_class": classes[target],
        "cam": _png(overlay),
        "layers": [
            {
                "name": name,
                "filters": activation.shape[0],
                "size": f"{activation.shape[1]}x{activation.shape[2]}",
                "maps": [
                    _png(_gray(activation[c]))
                    for c in activation.mean(dim=(1, 2)).argsort(descending=True)[:CHANNELS_SHOWN]
                ],
            }
            for name, activation in layers
        ],
        "distortions": distorted,
    }
