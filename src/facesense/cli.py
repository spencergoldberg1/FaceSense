"""Command line interface: serve, doctor, prepare, train, evaluate, predict."""

import argparse
import json
import tomllib
from pathlib import Path

from . import data
from .models import ARCHITECTURES


def build_parser():
    parser = argparse.ArgumentParser(prog="facesense", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("serve", help="start the web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    commands.add_parser("doctor", help="show which hardware will be used")

    p = commands.add_parser("prepare", help="split class folders into train/val/test")
    p.add_argument("source", help="folder with one subfolder of images per class")
    p.add_argument("--out", help="default: data/processed/<source folder name>")
    p.add_argument("--classes", nargs="+", help="use only these classes, e.g. happy sad")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)

    # Training options default to None so that a config file can supply them.
    p = commands.add_parser("train", help="train a model")
    p.add_argument("--config", help="TOML file, e.g. configs/resnet18.toml")
    p.add_argument("--data", dest="data_dir")
    p.add_argument("--out", dest="out_dir")
    p.add_argument("--model", dest="arch", choices=ARCHITECTURES)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--image-size", type=int)
    p.add_argument("--device")
    p.add_argument("--workers", type=int)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=None)

    p = commands.add_parser("evaluate", help="score a trained model")
    p.add_argument("checkpoint")
    p.add_argument("--data", required=True, help="a prepared dataset folder")
    p.add_argument("--split", default="test", choices=data.SPLITS)
    p.add_argument("--out", help="also write the report to this JSON file")
    p.add_argument("--device", default="auto")

    p = commands.add_parser("predict", help="classify faces in images")
    p.add_argument("checkpoint")
    p.add_argument("images", nargs="+")
    p.add_argument("--no-face-detection", dest="detect", action="store_false")
    p.add_argument("--device", default="auto")
    return parser


def train_settings(args):
    """Merge a config file with command line options; the command line wins."""
    settings = {}
    if args.config:
        settings |= tomllib.loads(Path(args.config).read_text())
    ignore = ("command", "config")
    settings |= {k: v for k, v in vars(args).items() if k not in ignore and v is not None}
    if "data_dir" not in settings:
        raise ValueError("--data is required: a prepared dataset folder")
    settings.setdefault("out_dir", f"runs/{settings.get('arch', 'alexnet')}")
    return settings


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            import uvicorn

            from .web import create_app

            uvicorn.run(create_app(), host=args.host, port=args.port)
        elif args.command == "doctor":
            from .hardware import detect

            print(json.dumps(detect(), indent=2))
        elif args.command == "prepare":
            out = args.out or Path("data/processed") / Path(args.source).resolve().name
            counts = data.prepare(
                args.source, out, args.classes, args.val, args.test, args.seed
            )
            print(f"prepared {out}")
            for split, per_class in counts.items():
                print(f"{split}: {sum(per_class.values())} images {per_class}")
        elif args.command == "train":
            from .engine import train

            print(f"best model saved to {train(**train_settings(args))}")
        elif args.command == "evaluate":
            from .engine import evaluate

            report = evaluate(args.checkpoint, args.data, args.split, device=args.device)
            print(f"{report['arch']} on {report['split']}: accuracy {report['accuracy']:.1%}, "
                  f"macro-F1 {report['macro_f1']:.3f}")
            for name, row in report["per_class"].items():
                print(f"  {name:<12} precision {row['precision']:.2f}  "
                      f"recall {row['recall']:.2f}  n={row['support']}")
            if args.out:
                Path(args.out).write_text(json.dumps(report, indent=2))
        else:
            from .predict import predict

            for result in predict(args.checkpoint, args.images, args.detect, args.device):
                where = f"face at {result['box']}" if result["box"] else "whole image"
                top = ", ".join(f"{k} {v:.1%}" for k, v in list(result["scores"].items())[:3])
                print(f"{result['image']} ({where}): {top}")
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
