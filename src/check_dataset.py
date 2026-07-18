"""Validate the local MVTec AD directory before running PatchCore."""

from __future__ import annotations

import argparse
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images(directory: Path) -> int:
    """Count supported image files recursively."""
    if not directory.is_dir():
        return 0
    return sum(
        path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        for path in directory.rglob("*")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate an MVTec AD dataset.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("datasets/MVTecAD"),
        help="MVTec AD root containing category directories",
    )
    parser.add_argument("--category", default="screw", help="Category to validate")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    category_root = args.data_root / args.category
    train_good = category_root / "train" / "good"
    test_root = category_root / "test"
    ground_truth = category_root / "ground_truth"

    errors: list[str] = []
    train_count = count_images(train_good)
    if train_count == 0:
        errors.append(f"No normal training images found: {train_good}")

    test_good_count = count_images(test_root / "good")
    if test_good_count == 0:
        errors.append(f"No normal test images found: {test_root / 'good'}")

    defect_directories = (
        [path for path in test_root.iterdir() if path.is_dir() and path.name != "good"]
        if test_root.is_dir()
        else []
    )
    defect_count = sum(count_images(path) for path in defect_directories)
    if defect_count == 0:
        errors.append(f"No defective test images found: {test_root}")

    print(f"Dataset: {category_root.resolve()}")
    print(f"Normal training images: {train_count}")
    print(f"Normal test images: {test_good_count}")
    print(f"Defective test images: {defect_count}")
    print(f"Defect types: {', '.join(path.name for path in defect_directories) or 'none'}")
    print(f"Ground-truth masks: {'present' if ground_truth.is_dir() else 'missing'}")

    if errors:
        print("\nDataset validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print("\nDataset validation passed. PatchCore is ready to run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
