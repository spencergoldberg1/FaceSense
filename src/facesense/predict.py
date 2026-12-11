"""Classify the expressions in an image."""

import torch
from PIL import Image, ImageOps

from .data import build_transform
from .faces import detect_faces
from .models import load_checkpoint, pick_device


def predict_image(checkpoint_path, image, detect=True, device="auto"):
    """Return one result per detected face in a PIL image.

    If no face is found (for example the image is already a tight face crop),
    the whole image is classified and `box` is None.
    """
    device = pick_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    transform = build_transform(checkpoint["image_size"])
    image = ImageOps.exif_transpose(image).convert("RGB")
    results = []
    for box in (detect_faces(image) if detect else []) or [None]:
        crop = image.crop(box) if box else image
        with torch.no_grad():
            scores = model(transform(crop).unsqueeze(0).to(device)).softmax(1)[0].tolist()
        ranked = sorted(zip(checkpoint["classes"], scores, strict=True), key=lambda p: -p[1])
        results.append({"box": box, "scores": dict(ranked)})
    return {"width": image.width, "height": image.height, "faces": results}


def predict(checkpoint_path, image_paths, detect=True, device="auto"):
    """Classify image files. Returns one result per face, tagged with its path."""
    results = []
    for path in image_paths:
        with Image.open(path) as image:
            found = predict_image(checkpoint_path, image, detect, device)
        results += [{"image": str(path), **face} for face in found["faces"]]
    return results
