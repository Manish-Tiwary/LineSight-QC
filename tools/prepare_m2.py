"""Verify the official M2 screw folders and write a classification manifest."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import tempfile

import cv2
import numpy as np

SOURCE = {
    "dataset": "M2 screw defect detection dataset",
    "url": "https://data.mendeley.com/datasets/2y6mcsyrpy/1",
    "doi": "10.17632/2y6mcsyrpy.1",
    "version": 1,
    "license": "CC BY 4.0",
    "contributors": ["Rizki Putra Prastio", "Rodik Wahyu Indrawan"],
}
COUNTS = {
    "body": {"train": (1000, 1000), "test": (500, 500)},
    "head": {"train": (1000, 1000), "test": (257, 279)},
}
LABELS = {"ok": "accept", "ng": "reject"}
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def child_directory(parent, name):
    matches = [item for item in parent.iterdir() if item.is_dir() and item.name.lower() == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} directory in {parent}, found {len(matches)}.")
    return matches[0]


def build(root, validation_fraction, seed, part_ids=None):
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")
    samples = []
    groups = defaultdict(list)
    by_checksum = defaultdict(list)
    for folder, splits in COUNTS.items():
        view = "thread" if folder == "body" else folder
        for source_split, counts in splits.items():
            split_dir = child_directory(child_directory(root, folder), source_split)
            for (source_label, label), expected in zip(LABELS.items(), counts):
                directory = child_directory(split_dir, source_label)
                images = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
                if len(images) != expected:
                    raise ValueError(f"{directory}: expected {expected} images, found {len(images)}.")
                for image in images:
                    data = image.read_bytes()
                    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if decoded is None:
                        raise ValueError(f"Could not decode {image}.")
                    relative = image.relative_to(root).as_posix()
                    if part_ids is not None and not part_ids.get(relative):
                        raise ValueError(f"Missing physical part ID for {relative}.")
                    checksum = hashlib.sha256(data).hexdigest()
                    sample = {"image": relative, "view": view, "label": label,
                              "split": source_split, "source_split": source_split,
                              "sha256": checksum, "bytes": len(data),
                              "width": decoded.shape[1], "height": decoded.shape[0]}
                    if part_ids is not None:
                        sample["part_id"] = part_ids[relative]
                    samples.append(sample)
                    groups[sample.get("part_id", checksum)].append(sample)
                    by_checksum[checksum].append(sample)

    for identical in by_checksum.values():
        if len({(s["view"], s["label"]) for s in identical}) > 1:
            raise ValueError(f"Identical files have conflicting labels or views: {[s['image'] for s in identical]}")
        if part_ids is not None and len({s["part_id"] for s in identical}) > 1:
            raise ValueError(f"Identical files have different part IDs: {[s['image'] for s in identical]}")
    strata = defaultdict(list)
    for group in groups.values():
        splits = {s["source_split"] for s in group}
        if len(splits) > 1:
            raise ValueError(f"Physical part or exact duplicate crosses official splits: {[s['image'] for s in group]}")
        if "train" in splits:
            stratum = tuple(sorted({(s["view"], s["label"]) for s in group}))
            strata[stratum].append(group)
    rng = random.Random(seed)
    for stratum, candidates in sorted(strata.items()):
        rng.shuffle(candidates)
        count = min(len(candidates) - 1, max(1, round(len(candidates) * validation_fraction)))
        for group in candidates[:count]:
            for sample in group:
                sample["split"] = "validation"

    for view in ("head", "thread"):
        for label in LABELS.values():
            observed = {s["split"] for s in samples if s["view"] == view and s["label"] == label}
            if observed != {"train", "validation", "test"}:
                raise ValueError(f"Expected training, validation, and test samples for {view}/{label}.")
    if part_ids is not None and part_ids.keys() != {s["image"] for s in samples}:
        raise ValueError("Part ID mapping contains paths outside the image inventory.")
    return {**SOURCE, "seed": seed, "validation_fraction": validation_fraction,
            "split_note": "Validation is drawn from official training groups. Official test is preserved.",
            "identity_note": ("Grouped using supplied physical part IDs." if part_ids is not None else
                              "Grouped exact duplicates by SHA-256. Physical part identity was not verified."),
            "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted directory containing Body and Head")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--part-ids", type=Path, help="JSON mapping every relative image path to a physical part ID")
    args = parser.parse_args()
    try:
        part_ids = json.loads(args.part_ids.read_text(encoding="utf-8")) if args.part_ids else None
        if args.part_ids and (not isinstance(part_ids, dict) or
                              any(not isinstance(value, str) or not value.strip() for value in part_ids.values())):
            raise ValueError("Part IDs must be a JSON object with nonempty string values.")
        manifest = build(args.root, args.validation_fraction, args.seed, part_ids)
        output = args.root / "manifest.json"
        with tempfile.TemporaryDirectory(dir=args.root) as directory:
            temp = Path(directory) / output.name
            temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            temp.replace(output)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {len(manifest['samples'])} samples to {output}.")


if __name__ == "__main__":
    main()
