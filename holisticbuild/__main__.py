"""Command line for data preparation, training, generation and evaluation."""
import argparse
from pathlib import Path
from .plan import read_json, save_json


def main():
    parser = argparse.ArgumentParser(prog="holisticbuild", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", help="augment raw RPLAN PNGs")
    prep.add_argument("source", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--multi", action="store_true")
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--holdout", type=int, default=3000)
    trainer = commands.add_parser("train", help="train a single variant")
    trainer.add_argument("data", type=Path)
    trainer.add_argument("out", type=Path)
    trainer.add_argument("--stage", choices=["all", "vq", *"ZTCASR"], default="all")
    trainer.add_argument("--lr", type=float, default=1e-4)
    trainer.add_argument("--epochs", type=int)
    trainer.add_argument("--batch", type=int, default=32)
    trainer.add_argument("--workers", type=int, default=2)
    trainer.add_argument("--seed", type=int, default=42)
    fac = commands.add_parser("extract", help="generate the shell and extract facade conditions")
    fac.add_argument("image", type=Path)
    fac.add_argument("out", type=Path)
    fac.add_argument("--shell", type=Path, help="existing Y-up GLB to use in place of TRELLIS")
    fac.add_argument("--seed", type=int, default=6191980)
    pred = commands.add_parser("predict", help="decode one building from fixed conditions")
    pred.add_argument("source", type=Path)
    pred.add_argument("weights", type=Path)
    pred.add_argument("out", type=Path)
    batch = commands.add_parser("predict-set", help="decode the figure subset")
    batch.add_argument("dataset", type=Path)
    batch.add_argument("weights", type=Path, help="parent of single and multi checkpoint directories")
    batch.add_argument("out", type=Path)
    metric = commands.add_parser("evaluate")
    metric.add_argument("dataset", type=Path)
    metric.add_argument("predictions", type=Path)
    metric.add_argument("report", type=Path)
    metric.add_argument("--distribution", action="store_true")
    mesh = commands.add_parser("assemble", help="rebuild a GLB from existing room IDs")
    mesh.add_argument("source", type=Path)
    mesh.add_argument("--shell", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        from .data import prepare
        prepare(args.source, args.out, args.multi, args.seed, args.holdout)
    elif args.action == "train":
        from .engine import train
        train(args)
    elif args.action == "extract":
        from .facade import extract
        extract(args.image, args.out, args.seed, args.shell)
    elif args.action == "predict":
        from .engine import predict
        predict(args.source, args.out, args.weights)
    elif args.action == "predict-set":
        from .engine import predict
        for record in read_json(args.dataset / "index.json"):
            variant = "multi" if record["floors"] > 1 else "single"
            predict(args.dataset / record["id"], args.out / record["id"], args.weights / variant)
    elif args.action == "evaluate":
        from .evaluate import evaluate
        report = evaluate(args.dataset, args.predictions, args.distribution)
        save_json(args.report, report)
        print(report["means"])
    elif args.action == "assemble":
        from .assembly import assemble
        assemble(args.source, shell=args.shell)


if __name__ == "__main__":
    main()
