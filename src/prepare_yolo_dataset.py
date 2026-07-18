"""Convert MVTec AD defect masks to a YOLO segmentation dataset."""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2

DEFECT_CLASSES = (
    "manipulated_front",
    "scratch_head",
    "scratch_neck",
    "thread_side",
    "thread_top",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MVTec screw masks to YOLO segmentation labels."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("datasets/MVTecAD/screw"),
        help="MVTec category directory containing test and ground_truth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/yolo_screw"),
        help="Destination for the derived YOLO dataset",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-contour-area",
        type=float,
        default=8.0,
        help="Ignore mask contours smaller than this many pixels",
    )
    parser.add_argument(
        "--simplify-ratio",
        type=float,
        default=0.001,
        help="Contour approximation epsilon as a fraction of perimeter",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output dataset",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not (args.source / "test").is_dir():
        raise FileNotFoundError(f"Missing MVTec test directory: {args.source / 'test'}")
    if not (args.source / "ground_truth").is_dir():
        raise FileNotFoundError(
            f"Missing ground-truth directory: {args.source / 'ground_truth'}"
        )
    if args.val_ratio <= 0 or args.test_ratio <= 0:
        raise ValueError("Validation and test ratios must be greater than zero")
    if args.val_ratio + args.test_ratio >= 1:
        raise ValueError("Validation and test ratios must sum to less than one")
    if args.min_contour_area < 0:
        raise ValueError("--min-contour-area cannot be negative")
    if not 0 <= args.simplify_ratio <= 0.05:
        raise ValueError("--simplify-ratio must be in the range [0, 0.05]")
    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {args.output}. Use --overwrite to replace it."
            )
        shutil.rmtree(args.output)


def find_mask(mask_dir: Path, image_path: Path) -> Path:
    preferred = mask_dir / f"{image_path.stem}_mask.png"
    if preferred.is_file():
        return preferred
    matches = sorted(mask_dir.glob(f"{image_path.stem}_mask.*"))
    if not matches:
        raise FileNotFoundError(f"No mask found for {image_path}")
    return matches[0]


def split_items(
    items: list[tuple[Path, Path]],
    val_ratio: float,
    test_ratio: float,
    rng: random.Random,
) -> dict[str, list[tuple[Path, Path]]]:
    shuffled = items.copy()
    rng.shuffle(shuffled)
    if len(shuffled) < 3:
        raise ValueError("Each defect class needs at least three images")

    test_count = max(1, round(len(shuffled) * test_ratio))
    val_count = max(1, round(len(shuffled) * val_ratio))
    if test_count + val_count >= len(shuffled):
        val_count = 1
        test_count = 1

    return {
        "test": shuffled[:test_count],
        "val": shuffled[test_count : test_count + val_count],
        "train": shuffled[test_count + val_count :],
    }


def mask_to_segments(
    mask_path: Path,
    min_contour_area: float,
    simplify_ratio: float,
) -> tuple[list[list[float]], tuple[int, int]]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Unable to read mask: {mask_path}")
    height, width = mask.shape
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    segments: list[list[float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_contour_area:
            continue
        epsilon = simplify_ratio * cv2.arcLength(contour, closed=True)
        polygon = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if len(polygon) < 3:
            continue
        coordinates: list[float] = []
        for x, y in polygon:
            coordinates.extend(
                (
                    min(max(float(x) / width, 0.0), 1.0),
                    min(max(float(y) / height, 0.0), 1.0),
                )
            )
        segments.append(coordinates)
    return segments, (width, height)


def write_data_yaml(output: Path) -> None:
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(DEFECT_CLASSES))
    content = (
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"{names}\n"
    )
    (output / "data.yaml").write_text(content, encoding="utf-8")


def convert(args: argparse.Namespace) -> Counter:
    validate_args(args)
    rng = random.Random(args.seed)
    stats: Counter = Counter()

    for split in SPLITS:
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    for class_id, class_name in enumerate(DEFECT_CLASSES):
        image_dir = args.source / "test" / class_name
        mask_dir = args.source / "ground_truth" / class_name
        if not image_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(f"Missing images or masks for class: {class_name}")

        images = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        items = [(image, find_mask(mask_dir, image)) for image in images]
        for split, split_items_for_class in split_items(
            items, args.val_ratio, args.test_ratio, rng
        ).items():
            for image_path, mask_path in split_items_for_class:
                segments, image_size = mask_to_segments(
                    mask_path,
                    args.min_contour_area,
                    args.simplify_ratio,
                )
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError(f"Unable to read image: {image_path}")
                if (image.shape[1], image.shape[0]) != image_size:
                    raise ValueError(f"Image and mask dimensions differ: {image_path}")
                if not segments:
                    raise ValueError(
                        f"Mask has no usable contours after filtering: {mask_path}"
                    )

                destination_stem = f"{class_name}_{image_path.stem}"
                destination_image = (
                    args.output / "images" / split / f"{destination_stem}{image_path.suffix.lower()}"
                )
                destination_label = (
                    args.output / "labels" / split / f"{destination_stem}.txt"
                )
                shutil.copy2(image_path, destination_image)
                lines = [
                    " ".join(
                        [str(class_id), *(f"{coordinate:.6f}" for coordinate in segment)]
                    )
                    for segment in segments
                ]
                destination_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
                stats[f"{split}:{class_name}"] += 1
                stats[f"{split}:segments"] += len(segments)

    write_data_yaml(args.output)
    return stats


def main() -> int:
    args = parse_args()
    stats = convert(args)
    print(f"YOLO dataset created at: {args.output.resolve()}")
    for split in SPLITS:
        class_counts = ", ".join(
            f"{name}={stats[f'{split}:{name}']}" for name in DEFECT_CLASSES
        )
        print(f"{split}: {class_counts}; segments={stats[f'{split}:segments']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
