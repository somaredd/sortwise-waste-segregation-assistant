#!/usr/bin/env python3
"""Fine-tune MobileNetV3-Small and export a browser-ready ONNX classifier."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

CLASSES = ["dry", "hazardous", "recyclable", "wet"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared dataset containing train/, validation/, test/")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "models" / "waste-classifier")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume-from", type=Path, help="Continue from a saved best_state.pt checkpoint")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, names: list[str]) -> dict[str, object]:
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.tolist())
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", labels=list(range(len(names))), zero_division=0)),
        "per_class": classification_report(targets, predictions, labels=list(range(len(names))), target_names=names, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=list(range(len(names)))).tolist(),
        "class_names": names,
    }


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)
    train_dir, val_dir = args.data / "train", args.data / "validation"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise SystemExit("Expected --data/train and --data/validation. Run prepare_dataset.py first.")
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.78, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_set = datasets.ImageFolder(train_dir, transform=train_transform)
    val_set = datasets.ImageFolder(val_dir, transform=eval_transform)
    names = train_set.classes
    if names != CLASSES:
        raise SystemExit(f"Expected class folders {CLASSES}, found {names}. Folder names are case-sensitive.")
    if val_set.classes != names:
        raise SystemExit(f"Validation classes {val_set.classes} do not match training classes {names}.")
    train_counts = Counter(label for _, label in train_set.samples)
    if any(train_counts.get(i, 0) == 0 for i in range(len(names))):
        raise SystemExit("Every category needs training images.")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    pin = device.type == "cuda"
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if args.pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(names))
    model.to(device)
    counts = torch.tensor([train_counts[i] for i in range(len(names))], dtype=torch.float32, device=device)
    class_weights = counts.sum() / (len(names) * counts)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_path = args.output / "best_state.pt"
    args.output.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    if args.resume_from:
        model.load_state_dict(torch.load(args.resume_from, map_location=device, weights_only=True))
        baseline = evaluate(model, val_loader, device, names)
        best_f1 = float(baseline["macro_f1"])
        torch.save(model.state_dict(), best_path)
        print(f"Resumed checkpoint; baseline val_acc={baseline['accuracy']:.3f} val_macro_f1={best_f1:.3f}")

    print(f"Device: {device}; training examples: {len(train_set)}; validation examples: {len(val_set)}")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.size(0)
        scheduler.step()
        validation = evaluate(model, val_loader, device, names)
        print(f"epoch {epoch + 1:02d}/{args.epochs}: loss={total_loss / max(seen, 1):.4f} train_acc={correct / max(seen, 1):.3f} val_acc={validation['accuracy']:.3f} val_macro_f1={validation['macro_f1']:.3f}")
        if float(validation["macro_f1"]) > best_f1:
            best_f1 = float(validation["macro_f1"])
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    final_val = evaluate(model, val_loader, device, names)
    test_dir = args.data / "test"
    final_test = None
    if test_dir.is_dir():
        test_set = datasets.ImageFolder(test_dir, transform=eval_transform)
        if test_set.classes != names:
            raise SystemExit(f"Test classes {test_set.classes} do not match training classes {names}.")
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
        final_test = evaluate(model, test_loader, device, names)

    model.eval().cpu()
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(model, dummy, args.output / "model.onnx", input_names=["images"], output_names=["logits"], opset_version=17, dynamo=False)
    config = {"architecture": "torchvision.mobilenet_v3_small", "input_size": 224, "resize_short_edge": 256, "class_names": names, "mean": MEAN, "std": STD, "input_name": "images", "output_name": "logits", "best_validation_macro_f1": best_f1}
    (args.output / "inference_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    catalog_path = args.data / "item-catalog.json"
    if catalog_path.is_file():
        shutil.copy2(catalog_path, args.output / "item-catalog.json")
    metrics = {"validation": final_val, "test": final_test, "class_counts_train": {names[i]: train_counts[i] for i in range(len(names))}}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    best_path.unlink(missing_ok=True)
    print(f"Exported browser model to: {args.output.resolve()}")
    print("Validation and test metrics saved in metrics.json. Review per-class recall before relying on this model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
