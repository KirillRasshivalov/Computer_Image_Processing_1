"""Подготовка train/val из Kaggle Natural Images и test из my_images."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

CLASSES = ("airplane", "car")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

TEST_LABELS = {
    "images.jpeg": "airplane",
    **{f"images-{i}.jpeg": "airplane" for i in range(2, 26)},
    **{f"images-{i}.jpeg": "car" for i in range(26, 51)},
}


def list_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def clear_split_dirs(output: Path) -> None:
    for split in ("train", "val", "test"):
        target = output / split
        if target.exists():
            shutil.rmtree(target)
        for class_name in CLASSES:
            (target / class_name).mkdir(parents=True, exist_ok=True)


def prepare_train_val(
    source: Path, output: Path, val_ratio: float, seed: int
) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str, str]] = []

    for class_name in CLASSES:
        images = list_images(source / class_name)
        if not images:
            raise FileNotFoundError(f"Нет изображений в {source / class_name}")
        rng.shuffle(images)
        val_count = max(1, int(round(len(images) * val_ratio)))
        val_images = images[:val_count]
        train_images = images[val_count:]

        for split, split_images in (("train", train_images), ("val", val_images)):
            for index, image_path in enumerate(split_images):
                destination = output / split / class_name / f"{class_name}_{index:04d}{image_path.suffix.lower()}"
                shutil.copy2(image_path, destination)
                rows.append((split, f"{split}/{class_name}/{destination.name}", class_name))
    return rows


def prepare_test(my_images: Path, output: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    missing = [name for name in TEST_LABELS if not (my_images / name).exists()]
    if missing:
        raise FileNotFoundError(f"В my_images нет файлов: {missing[:5]}")

    counters = {class_name: 0 for class_name in CLASSES}
    for filename, class_name in sorted(TEST_LABELS.items(), key=lambda item: item[0]):
        source = my_images / filename
        index = counters[class_name]
        destination = output / "test" / class_name / f"{class_name}_{index:03d}{source.suffix.lower()}"
        shutil.copy2(source, destination)
        counters[class_name] += 1
        rows.append(("test", f"test/{class_name}/{destination.name}", class_name))

    if sum(counters.values()) < 50:
        raise ValueError(f"В test меньше 50 изображений: {sum(counters.values())}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("archive/natural_images"),
        help="Kaggle Natural Images с папками airplane и car",
    )
    parser.add_argument("--my-images", type=Path, default=Path("my_images"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clear_split_dirs(args.output)
    rows = prepare_train_val(args.source, args.output, args.val_ratio, args.seed)
    rows.extend(prepare_test(args.my_images, args.output))

    with (args.output / "labels.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "path", "label"))
        writer.writerows(rows)

    counts = {split: 0 for split in ("train", "val", "test")}
    for split, _, _ in rows:
        counts[split] += 1
    print(
        f"Готово: train={counts['train']}, val={counts['val']}, "
        f"test={counts['test']} (классы: {', '.join(CLASSES)})"
    )


if __name__ == "__main__":
    main()
