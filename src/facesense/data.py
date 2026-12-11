"""Dataset preparation and loading."""

import hashlib
import random
import shutil
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def prepare(source, out, classes=None, val=0.15, test=0.15, seed=42):
    """Copy a `source/<class>/<image>` folder into stratified train/val/test splits.

    Byte-identical images are kept once, so the same picture cannot land in two
    splits. Images that appear under more than one class are dropped.
    Returns the number of images per split and class.
    """
    source, out = Path(source), Path(out)
    if not source.is_dir():
        raise ValueError(f"{source} is not a folder")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; choose a new folder")
    if val <= 0 or test <= 0 or val + test >= 1:
        raise ValueError("val and test must be above 0 and add up to less than 1")

    skipped = {*SPLITS, "valid"}
    names = classes or sorted(
        p.name
        for p in source.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in skipped
    )
    if len(names) < 2:
        raise ValueError(f"need at least two class folders in {source}")

    found = {}  # content hash -> (path, set of labels)
    for name in names:
        folder = source / name
        if not folder.is_dir():
            raise ValueError(f"no folder for class '{name}' in {source}")
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith("."):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                found.setdefault(digest, (path, set()))[1].add(name)

    by_class = {name: [] for name in names}
    for path, labels in found.values():
        if len(labels) == 1:
            by_class[next(iter(labels))].append(path)

    rng = random.Random(seed)
    counts = {split: {} for split in SPLITS}
    for name, paths in by_class.items():
        if len(paths) < 3:
            raise ValueError(f"class '{name}' needs at least 3 unique images")
        rng.shuffle(paths)
        n_val = max(1, round(len(paths) * val))
        n_test = max(1, round(len(paths) * test))
        parts = {
            "val": paths[:n_val],
            "test": paths[n_val : n_val + n_test],
            "train": paths[n_val + n_test :],
        }
        for split, files in parts.items():
            target = out / split / name
            target.mkdir(parents=True, exist_ok=True)
            for file in files:
                shutil.copy2(file, target / file.name)
            counts[split][name] = len(files)
    return counts


def build_transform(image_size=224, train=False):
    """Preprocessing. Training and inference share everything except augmentation."""
    steps = [transforms.Grayscale(num_output_channels=3)]
    if train:
        steps += [
            # train on parts of the face, not only the whole picture
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            # tilt, shift and skew the geometry
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), shear=10),
            # simulate different lighting
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
        ]
    else:
        steps += [transforms.Resize((image_size, image_size))]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        # blank out a random patch, so no single feature can be relied on
        steps += [transforms.RandomErasing(p=0.5, scale=(0.02, 0.2))]
    return transforms.Compose(steps)


def build_loader(data_dir, split, image_size, batch_size, workers=0):
    folder = Path(data_dir) / split
    if not folder.is_dir():
        raise ValueError(f"{folder} not found; run `facesense prepare` first")
    dataset = datasets.ImageFolder(folder, build_transform(image_size, train=split == "train"))
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=split == "train", num_workers=workers
    )
