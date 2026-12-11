"""Draw the README figures: image distortions, AlexNet filters and feature maps.

    uv run python scripts/make_figures.py runs/<run>/best.pt

A drawn face is used so that no real person's photo is published. Pass --image to use your own.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torchvision.transforms import functional as F

from facesense.data import build_transform
from facesense.models import load_checkpoint

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
SIZE = 224


def drawn_face():
    image = Image.new("L", (SIZE, SIZE), 60)
    d = ImageDraw.Draw(image)
    d.ellipse((34, 18, 190, 208), fill=185, outline=30, width=3)
    for x in (62, 128):
        d.arc((x - 4, 66, x + 38, 92), 200, 340, fill=40, width=5)  # eyebrows
        d.ellipse((x, 84, x + 34, 102), fill=235, outline=30, width=2)
        d.ellipse((x + 11, 86, x + 23, 100), fill=30)
    d.line((112, 100, 104, 134, 118, 136), fill=70, width=3)  # nose
    d.chord((72, 134, 152, 180), 0, 180, fill=240, outline=30, width=3)  # smile
    return image


def sheet(tiles, columns, tile=SIZE, labels=True):
    """Lay (label, image) pairs out on a white grid."""
    gap, text = 8, 26 if labels else 0
    rows = (len(tiles) + columns - 1) // columns
    canvas = Image.new(
        "RGB", (columns * (tile + gap) + gap, rows * (tile + text + gap) + gap), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for i, (label, image) in enumerate(tiles):
        x = gap + (i % columns) * (tile + gap)
        y = gap + (i // columns) * (tile + text + gap)
        if labels:
            draw.text((x + 4, y + 3), label, fill="black", font=font)
        canvas.paste(image.convert("RGB").resize((tile, tile), Image.NEAREST), (x, y + text))
    return canvas


def distortions(face):
    torch.manual_seed(7)
    erased = F.to_pil_image(
        transforms.RandomErasing(p=1, scale=(0.08, 0.12), value=0)(F.to_tensor(face))
    )
    return sheet(
        [
            ("original", face),
            ("crop: upper face", F.resized_crop(face, 30, 30, 120, 160, [SIZE, SIZE])),
            ("crop: mouth", F.resized_crop(face, 110, 50, 90, 124, [SIZE, SIZE])),
            ("mirror", F.hflip(face)),
            ("rotate", F.rotate(face, 15)),
            ("shear", F.affine(face, 0, [0, 0], 1.0, [15.0, 0.0])),
            ("low light", F.adjust_brightness(face, 0.55)),
            ("hidden patch", erased),
        ],
        columns=4,
    )


def to_gray(tensor):
    tensor = tensor - tensor.min()
    return F.to_pil_image(tensor / tensor.max().clamp(min=1e-6))


def filters(model):
    """The 11x11 patterns the first convolution layer looks for."""
    weights = model.features[0].weight.detach().cpu()
    tiles = [("", to_gray(w)) for w in weights[:32]]
    return sheet(tiles, columns=8, tile=88, labels=False)


@torch.no_grad()
def feature_maps(model, face):
    """Where the strongest channels respond after each convolution layer."""
    x = build_transform(SIZE)(face.convert("RGB")).unsqueeze(0)
    tiles, conv = [], 0
    for layer in model.features:
        x = layer(x)
        if isinstance(layer, torch.nn.ReLU):
            conv += 1
            strongest = x[0].mean(dim=(1, 2)).argsort(descending=True)[:5]
            size = f"{x.shape[2]}x{x.shape[3]}"
            tiles += [
                (f"conv{conv}  {size}" if i == 0 else "", to_gray(x[0, c : c + 1]))
                for i, c in enumerate(strongest)
            ]
    return sheet(tiles, columns=5, tile=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", help="a trained AlexNet best.pt")
    parser.add_argument("--image", help="use this picture instead of the drawn face")
    args = parser.parse_args()
    model, checkpoint = load_checkpoint(args.checkpoint, "cpu")
    if checkpoint["arch"] != "alexnet":
        parser.error("these figures are for AlexNet checkpoints")
    face = drawn_face()
    if args.image:
        face = Image.open(args.image).convert("L").resize((SIZE, SIZE))
    OUT.mkdir(parents=True, exist_ok=True)
    distortions(face).save(OUT / "distortions.png")
    filters(model).save(OUT / "filters.png")
    feature_maps(model, face).save(OUT / "feature-maps.png")
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
