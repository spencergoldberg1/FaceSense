"""Datasets and training runs kept on disk, as used by the web app."""

import json
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from .data import IMAGE_SUFFIXES, SPLITS
from .models import ARCHITECTURES

MAX_UNZIPPED_BYTES = 2 * 1024**3
MAX_FILES = 200_000


def check_name(name):
    """Names become folder names, so allow only plain characters."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name or ""):
        raise ValueError("use 1-64 letters, numbers, '-' or '_' for names")
    return name


def count_images(folder):
    return {
        p.name: sum(f.suffix.lower() in IMAGE_SUFFIXES for f in p.iterdir())
        for p in sorted(folder.iterdir())
        if p.is_dir() and not p.name.startswith(".") and p.name not in (*SPLITS, "valid")
    }


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):  # missing, or being written right now
        return None


class Workspace:
    def __init__(self, root):
        root = Path(root)
        self.raw = root / "data" / "raw"
        self.processed = root / "data" / "processed"
        self.runs = root / "runs"
        for folder in (self.raw, self.processed, self.runs):
            folder.mkdir(parents=True, exist_ok=True)
        self._job = None  # (run name, process)
        self._lock = threading.Lock()

    # datasets
    def datasets(self):
        def listing(base, counter):
            return [
                {"name": p.name, "classes": counter(p)}
                for p in sorted(base.iterdir())
                if p.is_dir() and not p.name.startswith(".")
            ]

        def splits(folder):
            return {s: count_images(folder / s) for s in SPLITS if (folder / s).is_dir()}

        processed = [
            {"name": p.name, "splits": splits(p)}
            for p in sorted(self.processed.iterdir())
            if p.is_dir() and not p.name.startswith(".")
        ]
        return {"raw": listing(self.raw, count_images), "processed": processed}

    def sample_images(self, name, per_class=8):
        """A few image URLs per class, from the prepared training split if there is one."""
        check_name(name)
        for base, split in ((self.processed / name, "train"), (self.raw / name, None)):
            folder = base / split if split else base
            if folder.is_dir():
                where = split or "raw"
                samples = {}
                for cls in sorted(count_images(folder)):
                    files = sorted(
                        f.name for f in (folder / cls).iterdir()
                        if f.suffix.lower() in IMAGE_SUFFIXES and not f.name.startswith(".")
                    )
                    step = max(1, len(files) // per_class)
                    samples[cls] = [
                        f"/api/datasets/{name}/image/{where}/{cls}/{quote(f)}"
                        for f in files[::step][:per_class]
                    ]
                return {"source": where, "samples": samples}
        raise FileNotFoundError(f"no dataset called '{name}'")

    def image_path(self, name, where, cls, filename):
        """Path of one dataset image; every part must be a plain name inside the dataset."""
        parts = (check_name(name), check_name(cls))
        unsafe = re.search(r"[/\\]", filename) or filename.startswith(".")
        if where not in ("raw", *SPLITS) or unsafe:
            raise FileNotFoundError("image not found")
        base = self.raw / parts[0] / parts[1] if where == "raw" else (
            self.processed / parts[0] / where / parts[1])
        path = base / filename
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            raise FileNotFoundError("image not found")
        return path

    def add_zip(self, name, file):
        """Unpack a zip of class folders into data/raw/<name>."""
        target = self.raw / check_name(name)
        if target.exists():
            raise ValueError(f"dataset '{name}' already exists")
        try:
            archive = zipfile.ZipFile(file)
        except zipfile.BadZipFile as error:
            raise ValueError("that file is not a zip archive") from error
        with archive:
            members = []
            for info in archive.infolist():
                path = PurePosixPath(info.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
                    raise ValueError("the zip contains unsafe paths")
                hidden = any(part.startswith((".", "__MACOSX")) for part in path.parts)
                if not info.is_dir() and not hidden and path.suffix.lower() in IMAGE_SUFFIXES:
                    members.append((info, path))
            total = sum(i.file_size for i, _ in members)
            if len(members) > MAX_FILES or total > MAX_UNZIPPED_BYTES:
                raise ValueError("the zip is too large")
            # Class folder is the image's parent, whatever wraps it. Split folders are skipped.
            kept = [
                (info, path)
                for info, path in members
                if len(path.parts) >= 2 and not set(path.parts[:-2]) & {*SPLITS, "valid"}
            ]
            if len({path.parent.name for _, path in kept}) < 2:
                raise ValueError("the zip needs at least two class folders of images")
            for info, path in kept:
                folder = target / path.parent.name
                folder.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, open(folder / path.name, "wb") as out:
                    shutil.copyfileobj(source, out)
        return count_images(target)

    # runs
    def run_path(self, name):
        path = self.runs / check_name(name)
        if not path.is_dir():
            raise FileNotFoundError(f"no run called '{name}'")
        return path

    def running(self):
        if self._job and self._job[1].poll() is None:
            return self._job[0]
        return None

    def start_run(self, dataset, model, epochs, batch_size, image_size, pretrained, lr=None):
        data_dir = self.processed / check_name(dataset)
        if not (data_dir / "train").is_dir():
            raise ValueError(f"dataset '{dataset}' has not been prepared")
        if model not in ARCHITECTURES:
            raise ValueError(f"unknown model '{model}'")
        with self._lock:
            if self.running():
                raise ValueError("a training run is already in progress")
            name = f"{time.strftime('%Y%m%d-%H%M%S')}-{model}"
            out = self.runs / name
            out.mkdir()
            command = [
                sys.executable, "-m", "facesense.cli", "train",
                "--data", str(data_dir), "--out", str(out), "--model", model,
                "--epochs", str(epochs), "--batch-size", str(batch_size),
                "--image-size", str(image_size),
            ]
            if not pretrained:
                command.append("--no-pretrained")
            if lr:
                command += ["--lr", str(lr)]
            meta = {"dataset": dataset, "model": model, "started": time.time()}
            (out / "meta.json").write_text(json.dumps(meta))
            with open(out / "train.log", "w") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            self._job = (name, process)
        return name

    def stop_run(self, name):
        if self.running() != name:
            raise ValueError("that run is not in progress")
        process = self._job[1]
        process.terminate()
        process.wait(timeout=30)
        (self.run_path(name) / "stopped").touch()

    def describe_run(self, name):
        path = self.run_path(name)
        history = read_json(path / "history.json") or {}
        epochs = history.get("epochs", [])
        meta = read_json(path / "meta.json") or {}
        total = history.get("settings", {}).get("epochs")
        if self.running() == name:
            status = "running"
        elif (path / "stopped").exists():
            status = "stopped"
        elif total and len(epochs) == total:
            status = "finished"
        else:
            status = "failed"
        return {
            "name": name,
            "status": status,
            "dataset": meta.get("dataset"),
            "model": meta.get("model"),
            "device": history.get("settings", {}).get("device"),
            "settings": history.get("settings"),
            "started": meta.get("started"),
            "epochs": epochs,
            "progress": read_json(path / "progress.json"),
            "has_model": (path / "best.pt").exists(),
            "report": read_json(path / "report.json"),
        }

    def list_runs(self):
        names = sorted((p.name for p in self.runs.iterdir() if p.is_dir()), reverse=True)
        return [self.describe_run(n) for n in names]

    def checkpoint(self, name):
        path = self.run_path(name) / "best.pt"
        if not path.exists():
            raise FileNotFoundError("that run has no saved model yet")
        return path
