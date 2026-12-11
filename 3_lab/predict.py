"""Классификация одного изображения обученной моделью."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pt"))
    args = parser.parse_args()

    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    classes: list[str] = checkpoint["classes"]
    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("normalization", {}).get("mean", [0.485, 0.456, 0.406])
    std = checkpoint.get("normalization", {}).get("std", [0.229, 0.224, 0.225])

    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    image = transform(Image.open(args.image).convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(image), dim=1)[0]
    index = int(probabilities.argmax())
    print(f"Класс: {classes[index]}")
    print(f"Уверенность: {probabilities[index].item():.2%}")
    print("Все вероятности:")
    for class_name, probability in zip(classes, probabilities.tolist()):
        print(f"  {class_name}: {probability:.2%}")


if __name__ == "__main__":
    main()
