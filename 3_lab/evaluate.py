"""Оценка лучшей модели на val/test и построение иллюстраций."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import build_model


def predict(model, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    expected: list[int] = []
    predicted: list[int] = []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device))
            expected.extend(labels.tolist())
            predicted.extend(outputs.argmax(dim=1).cpu().tolist())
    return expected, predicted


def save_confusion_matrix(
    expected: list[int], predicted: list[int], classes: list[str], output: Path
) -> None:
    matrix = confusion_matrix(expected, predicted, labels=range(len(classes)))
    display = ConfusionMatrixDisplay(matrix, display_labels=classes)
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title("Матрица ошибок test: airplane / car")
    display.figure_.tight_layout()
    display.figure_.savefig(output, dpi=160)
    plt.close(display.figure_)


def save_examples(
    samples: list[tuple[str, int]],
    predicted: list[int],
    classes: list[str],
    output: Path,
) -> None:
    indexes = np.linspace(0, len(samples) - 1, min(12, len(samples)), dtype=int)
    figure, axes = plt.subplots(3, 4, figsize=(11, 8))
    for axis, index in zip(axes.flat, indexes):
        path, target = samples[index]
        axis.imshow(Image.open(path).convert("RGB"))
        prediction = predicted[index]
        axis.set_title(
            f"истина: {classes[target]}\nпрогноз: {classes[prediction]}",
            color="green" if prediction == target else "red",
            fontsize=9,
        )
        axis.axis("off")
    for axis in axes.flat[len(indexes) :]:
        axis.axis("off")
    figure.suptitle("Примеры классификации тестовых изображений")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    classes: list[str] = checkpoint["classes"]
    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("normalization", {}).get("mean", [0.485, 0.456, 0.406])
    std = checkpoint.get("normalization", {}).get("std", [0.229, 0.224, 0.225])

    model = build_model(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, object] = {}

    for split in ("val", "test"):
        dataset = datasets.ImageFolder(args.data / split, transform=transform)
        if dataset.classes != classes:
            raise ValueError(f"Порядок классов в {split} не совпадает с checkpoint")
        expected, predicted = predict(
            model, DataLoader(dataset, batch_size=32, shuffle=False), device
        )
        report = classification_report(
            expected,
            predicted,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )
        all_metrics[split] = {
            "images": len(dataset),
            "accuracy": accuracy_score(expected, predicted),
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class": {name: report[name] for name in classes},
        }
        print(f"\n{split.upper()} ({len(dataset)} изображений)")
        print(classification_report(expected, predicted, target_names=classes, zero_division=0))
        if split == "test":
            save_confusion_matrix(
                expected, predicted, classes, args.output / "confusion_airplane_car.png"
            )
            save_examples(
                dataset.samples, predicted, classes, args.output / "predictions_my_test.png"
            )

    (args.output / "metrics.json").write_text(
        json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
