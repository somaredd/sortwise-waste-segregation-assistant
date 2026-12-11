#!/usr/bin/env python3
"""Validate a labeled image CSV and create stratified ImageFolder splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

CLASSES = {"wet", "dry", "recyclable", "hazardous"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Directory containing source photos")
    parser.add_argument("--labels", type=Path, required=True, help="CSV with filename, category, item, materials")
    parser.add_argument("--output", type=Path, required=True, help="New or replaceable processed dataset directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 < args.val_fraction < 0.4 or not 0 < args.test_fraction < 0.4 or args.val_fraction + args.test_fraction >= 0.8:
        sys.exit("Validation and test fractions must each be between 0 and 0.4 and sum to less than 0.8.")
    if not args.images.is_dir() or not args.labels.is_file():
        sys.exit("Both --images and --labels must point to existing paths.")

    rows: list[dict[str, str | Path]] = []
    seen_hashes: set[str] = set()
    item_categories: dict[str, set[str]] = defaultdict(set)
    errors: list[str] = []
    with args.labels.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"filename", "category", "item", "materials"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            sys.exit("CSV columns required: filename, category, item, materials")
        for line, raw in enumerate(reader, start=2):
            filename = (raw.get("filename") or "").strip()
            category = (raw.get("category") or "").strip().lower()
            item = (raw.get("item") or "").strip()
            materials = (raw.get("materials") or "").strip()
            if category not in CLASSES:
                errors.append(f"line {line}: category must be one of {', '.join(sorted(CLASSES))}")
                continue
            if not filename or not item:
                errors.append(f"line {line}: filename and item are required")
                continue
            image_path = (args.images / filename).resolve()
            if not image_path.is_relative_to(args.images.resolve()):
                errors.append(f"line {line}: filename must stay inside the images folder")
                continue
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS or not image_path.is_file():
                errors.append(f"line {line}: missing or unsupported image {filename}")
                continue
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except (UnidentifiedImageError, OSError) as exc:
                errors.append(f"line {line}: unreadable image {filename} ({exc})")
                continue
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                errors.append(f"line {line}: duplicate image content for {filename}")
                continue
            seen_hashes.add(digest)
            item_categories[item.casefold()].add(category)
            rows.append({"source": image_path, "category": category, "item": item, "materials": materials})

    for item_name, categories in item_categories.items():
        if len(categories) > 1:
            errors.append(f"item '{item_name}' has conflicting categories ({', '.join(sorted(categories))}); use distinct item names when disposal depends on condition")

    counts = Counter(str(row["category"]) for row in rows)
    missing = CLASSES - set(counts)
    if errors:
        print("Dataset issues:", file=sys.stderr)
        print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
        return 1
    if missing:
        sys.exit(f"Missing required class(es): {', '.join(sorted(missing))}")
    too_small = [label for label in sorted(CLASSES) if counts[label] < 3]
    if too_small:
        sys.exit(f"Need at least 3 unique images per class for train/validation/test splits: {', '.join(too_small)}")
    if min(counts.values()) < 50:
        print("Warning: fewer than 50 images in at least one class; expect unstable validation results.", file=sys.stderr)

    by_class: dict[str, list[dict[str, str | Path]]] = defaultdict(list)
    for row in rows:
        by_class[str(row["category"])].append(row)
    randomizer = random.Random(args.seed)
    split_rows: dict[str, list[dict[str, str | Path]]] = {"train": [], "validation": [], "test": []}
    for category, examples in by_class.items():
        randomizer.shuffle(examples)
        test_n = max(1, round(len(examples) * args.test_fraction))
        val_n = max(1, round(len(examples) * args.val_fraction))
        if test_n + val_n >= len(examples):
            test_n, val_n = 1, 1
        split_rows["test"].extend(examples[:test_n])
        split_rows["validation"].extend(examples[test_n:test_n + val_n])
        split_rows["train"].extend(examples[test_n + val_n:])

    if args.output.exists():
        shutil.rmtree(args.output)
    catalog: dict[str, dict[str, object]] = {}
    for split, examples in split_rows.items():
        for index, row in enumerate(examples):
            category = str(row["category"])
            item = str(row["item"])
            source = Path(row["source"])
            destination = args.output / split / category / f"{index:05d}_{source.name}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            slug = item.casefold()
            entry = catalog.setdefault(slug, {"name": item, "aliases": [], "materials": [], "kind": category})
            if item not in entry["aliases"]:
                entry["aliases"].append(item)
            material = str(row["materials"])
            if material and material not in entry["materials"]:
                entry["materials"].append(material)

    (args.output / "item-catalog.json").write_text(json.dumps(list(catalog.values()), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {split: dict(Counter(str(row["category"]) for row in examples)) for split, examples in split_rows.items()}
    (args.output / "split-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "source_images": len(rows), "class_counts": dict(counts), "splits": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
