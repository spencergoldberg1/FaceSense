"""Training and evaluation."""

import json
import os
import random
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from .data import build_loader
from .metrics import confusion_matrix, summarize
from .models import build_model, load_checkpoint, pick_device, save_checkpoint


@torch.no_grad()
def run_evaluation(model, loader, device):
    model.eval()
    targets, predictions = [], []
    for images, labels in loader:
        predictions.append(model(images.to(device)).argmax(1).cpu())
        targets.append(labels)
    classes = loader.dataset.classes
    matrix = confusion_matrix(torch.cat(targets), torch.cat(predictions), len(classes))
    return summarize(matrix, classes)


def train(
    data_dir,
    out_dir,
    arch="alexnet",
    epochs=10,
    batch_size=64,
    lr=None,
    weight_decay=0.01,
    image_size=224,
    pretrained=True,
    seed=42,
    device="auto",
    workers=None,
):
    """Train a model and keep the epoch with the best validation macro-F1."""
    if lr is None:
        lr = 1e-4 if arch == "alexnet" else 3e-4  # AlexNet diverges easily
    random.seed(seed)
    torch.manual_seed(seed)
    device = pick_device(device)
    cuda = device.type == "cuda"
    if workers is None:
        workers = min(4, os.cpu_count() or 1) if cuda else 0

    train_loader = build_loader(data_dir, "train", image_size, batch_size, workers)
    val_loader = build_loader(data_dir, "val", image_size, batch_size, workers)
    classes = train_loader.dataset.classes
    if val_loader.dataset.classes != classes:
        raise ValueError("train and val have different class folders")

    model = build_model(arch, len(classes), pretrained).to(device)

    # Weight each class inversely to its size, so rare expressions still count.
    counts = torch.bincount(torch.tensor(train_loader.dataset.targets), minlength=len(classes))
    weights = counts.sum() / (len(classes) * counts.clamp(min=1))
    loss_fn = nn.CrossEntropyLoss(weight=weights.float().to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "data_dir": str(data_dir), "arch": arch, "epochs": epochs, "batch_size": batch_size,
        "lr": lr, "weight_decay": weight_decay, "image_size": image_size,
        "pretrained": pretrained, "seed": seed, "device": str(device), "classes": classes,
    }
    scaler = torch.amp.GradScaler(enabled=cuda)  # mixed precision on NVIDIA GPUs
    history, best = [], -1.0
    print(f"training {arch} on {device}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()  # evaluation switches dropout off, so turn it back on every epoch
        total_loss, seen = 0.0, 0
        batches = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}")
        for step, (images, labels) in enumerate(batches, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=cuda):
                loss = loss_fn(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
            (out_dir / "progress.json").write_text(
                json.dumps({"epoch": epoch, "epochs": epochs, "step": step, "steps": len(batches)})
            )
        scheduler.step()

        val = run_evaluation(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        }
        history.append(row)
        print(
            f"loss {row['train_loss']:.4f}  val accuracy {val['accuracy']:.1%}  "
            f"val macro-F1 {val['macro_f1']:.3f}",
            flush=True,
        )
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            save_checkpoint(out_dir / "best.pt", model, arch, classes, image_size)
        (out_dir / "history.json").write_text(
            json.dumps({"settings": settings, "epochs": history}, indent=2)
        )
    return out_dir / "best.pt"


def evaluate(checkpoint_path, data_dir, split="test", batch_size=64, device="auto", workers=0):
    device = pick_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    loader = build_loader(data_dir, split, checkpoint["image_size"], batch_size, workers)
    if loader.dataset.classes != checkpoint["classes"]:
        raise ValueError(
            f"model classes {checkpoint['classes']} do not match data {loader.dataset.classes}"
        )
    return {"split": split, "arch": checkpoint["arch"], **run_evaluation(model, loader, device)}
