"""Build a PatchCore memory bank and evaluate it on MVTec AD."""

from __future__ import annotations

import argparse
from pathlib import Path

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and evaluate PatchCore on an MVTec AD category."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("datasets/MVTecAD"),
        help="MVTec AD root containing category directories",
    )
    parser.add_argument("--category", default="screw", help="MVTec AD category")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/patchcore_screw"),
        help="Directory for logs, checkpoints, and test results",
    )
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--coreset-sampling-ratio",
        type=float,
        default=0.1,
        help="Fraction of patch features retained in the memory bank",
    )
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument(
        "--accelerator",
        choices=("auto", "gpu", "cpu"),
        default="gpu",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    train_good = args.data_root / args.category / "train" / "good"
    if not train_good.is_dir():
        raise FileNotFoundError(
            f"Training data not found: {train_good}\n"
            "Place the dataset as documented in README.md, then run "
            "src/check_dataset.py."
        )
    if not 0 < args.coreset_sampling_ratio <= 1:
        raise ValueError("--coreset-sampling-ratio must be in the range (0, 1]")
    if args.train_batch_size < 1 or args.eval_batch_size < 1:
        raise ValueError("Batch sizes must be greater than zero")


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    datamodule = MVTecAD(
        root=args.data_root,
        category=args.category,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=("layer2", "layer3"),
        coreset_sampling_ratio=args.coreset_sampling_ratio,
        num_neighbors=args.num_neighbors,
    )
    engine = Engine(
        accelerator=args.accelerator,
        devices=1,
        default_root_dir=args.output_root,
    )

    print(f"Building PatchCore memory bank for: {args.category}")
    engine.fit(model=model, datamodule=datamodule)

    print("Evaluating on the MVTec AD test set")
    results = engine.test(model=model, datamodule=datamodule)
    print(f"Evaluation finished. Results: {args.output_root.resolve()}")
    if results:
        print(results)


if __name__ == "__main__":
    main()
