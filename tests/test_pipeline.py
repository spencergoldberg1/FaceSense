import random

import pytest
import torch
from PIL import Image

from facesense import data
from facesense.cli import build_parser, train_settings
from facesense.engine import evaluate, train
from facesense.metrics import confusion_matrix, summarize
from facesense.models import ARCHITECTURES, build_model
from facesense.predict import predict


@pytest.fixture
def source(tmp_path):
    """Two classes of tiny random images: dark and bright."""
    rng = random.Random(0)
    for name, base in (("happy", 200), ("sad", 40)):
        folder = tmp_path / "source" / name
        folder.mkdir(parents=True)
        for i in range(12):
            pixels = bytes(base + rng.randrange(30) for _ in range(48 * 48))
            Image.frombytes("L", (48, 48), pixels).save(folder / f"{i}.png")
    return tmp_path / "source"


def files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.png"))


def test_prepare_splits_without_overlap(source, tmp_path):
    counts = data.prepare(source, tmp_path / "out")
    assert sum(sum(c.values()) for c in counts.values()) == 24
    images = [p.read_bytes() for p in (tmp_path / "out").rglob("*.png")]
    assert len(images) == len(set(images))


def test_prepare_is_repeatable(source, tmp_path):
    data.prepare(source, tmp_path / "a")
    data.prepare(source, tmp_path / "b")
    assert files(tmp_path / "a") == files(tmp_path / "b")


def test_prepare_drops_duplicates_and_conflicts(source, tmp_path):
    (source / "happy" / "copy.png").write_bytes((source / "happy" / "0.png").read_bytes())
    (source / "sad" / "conflict.png").write_bytes((source / "happy" / "1.png").read_bytes())
    counts = data.prepare(source, tmp_path / "out")
    assert sum(c["happy"] for c in counts.values()) == 11
    assert sum(c["sad"] for c in counts.values()) == 12


def test_prepare_refuses_non_empty_output(source):
    with pytest.raises(ValueError, match="not empty"):
        data.prepare(source, source)


def test_inference_preprocessing_is_deterministic(source):
    image = Image.open(source / "happy" / "0.png").convert("RGB")
    transform = data.build_transform(64)
    assert torch.equal(transform(image), transform(image))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_model_output_size(arch):
    model = build_model(arch, 7, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 7)


def test_metrics():
    matrix = confusion_matrix(torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1, 1]), 2)
    report = summarize(matrix, ["a", "b"])
    assert report["accuracy"] == 0.75
    assert report["per_class"]["a"]["recall"] == 0.5


def test_command_line_overrides_config(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text('arch = "alexnet"\nepochs = 5\n')
    flags = ["train", "--config", str(config), "--epochs", "1", "--data", "d"]
    args = build_parser().parse_args(flags)
    settings = train_settings(args)
    assert (settings["arch"], settings["epochs"]) == ("alexnet", 1)
    assert settings["out_dir"] == "runs/alexnet"


def test_train_evaluate_predict(source, tmp_path):
    data.prepare(source, tmp_path / "out")
    checkpoint = train(
        tmp_path / "out", tmp_path / "run", epochs=1, batch_size=4,
        image_size=64, pretrained=False, device="cpu",
    )
    report = evaluate(checkpoint, tmp_path / "out", device="cpu")
    assert 0 <= report["accuracy"] <= 1
    result = predict(checkpoint, [source / "happy" / "0.png"], device="cpu")[0]
    assert result["box"] is None
    assert sum(result["scores"].values()) == pytest.approx(1)
