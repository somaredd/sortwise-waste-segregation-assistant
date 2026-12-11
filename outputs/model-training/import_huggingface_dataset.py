#!/usr/bin/env python3
"""Import the public SortWise training ZIP into the labeled-photo workflow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import zipfile
from pathlib import Path

SOURCE_TO_SORTWISE = {
    "Organic waste": ("wet", "organic material"),
    "General waste": ("dry", "mixed residual household waste"),
    "Plastic waste": ("recyclable", "plastic"),
    "Paper and cardboard waste": ("recyclable", "paper or cardboard"),
    "Glass waste": ("recyclable", "glass"),
    "Metal waste": ("recyclable", "metal"),
    "Electronic waste": ("hazardous", "electronic components"),
    "Medicinal waste": ("hazardous", "medicinal products"),
    "Hazardous waste": ("hazardous", "hazardous material"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output folder containing images/ and labels.csv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    labels_path = args.output / "labels.csv"

    seen: set[str] = set()
    imported = 0
    skipped = 0
    with zipfile.ZipFile(args.archive) as archive, labels_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["filename", "category", "item", "materials"])
        writer.writeheader()
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if len(parts) < 3:
                continue
            source_label = parts[-2]
            mapping = SOURCE_TO_SORTWISE.get(source_label)
            if not mapping:
                continue
            category, materials = mapping
            suffix = Path(info.filename).suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            data = archive.read(info)
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                skipped += 1
                continue
            seen.add(digest)
            safe_label = re.sub(r"[^a-z0-9]+", "_", source_label.casefold()).strip("_")
            filename = f"{safe_label}_{imported:04d}{suffix}"
            (image_dir / filename).write_bytes(data)
            writer.writerow({"filename": filename, "category": category, "item": source_label, "materials": materials})
            imported += 1

    print(f"Imported {imported} unique images; skipped {skipped} duplicate image(s).")
    print(f"Labeled images: {labels_path}")


if __name__ == "__main__":
    main()
