"""Validate a manually labeled screw-station ledger and create a training manifest."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

FIELDS = ("physical_part_id", "split", "view", "image", "manual_decision", "defect", "lot", "orientation",
          "belt_speed", "lighting", "capture_session", "footage_reference")


def build(ledger):
    root = ledger.resolve().parent
    samples, paths, part_splits, verdicts, by_hash = [], set(), {}, {}, {}
    required = set(FIELDS) - {"defect", "footage_reference"}
    with ledger.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        if tuple(rows.fieldnames or ()) != FIELDS:
            raise ValueError("Use the column names and order in the M2 development capture template.")
        for raw in rows:
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError(f"Line {rows.line_num} has the wrong number of fields.")
            row = {key: value.strip() for key, value in raw.items()}
            if any(not row[field] for field in required):
                raise ValueError(f"Line {rows.line_num} is missing required capture or QC information.")
            part, split, view = row.pop("physical_part_id"), row["split"], row["view"]
            label = row.pop("manual_decision")
            if (split not in {"train", "validation", "test"} or view not in {"head", "thread"}
                    or label not in {"accept", "reject"} or (label == "accept" and row["defect"])):
                raise ValueError(f"Line {rows.line_num} has an invalid split, view, or manual verdict.")
            if part_splits.setdefault(part, split) != split:
                raise ValueError(f"Physical screw {part} crosses splits.")
            if verdicts.setdefault((part, view), label) != label:
                raise ValueError(f"Physical screw {part} has conflicting manual verdicts for {view}.")
            relative = Path(row["image"])
            image = (root / relative).resolve()
            if relative.is_absolute() or not image.is_relative_to(root) or image in paths:
                raise ValueError(f"Line {rows.line_num} needs a unique image path relative to the ledger.")
            paths.add(image)
            data = image.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            identity = (part, split, view, label)
            if by_hash.setdefault(digest, identity) != identity:
                raise ValueError(f"Identical image bytes have conflicting part, split, view, or label: {relative}")
            decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if decoded is None:
                raise ValueError(f"Could not decode {relative}.")
            samples.append({**row, "image": image.relative_to(root).as_posix(), "part_id": part,
                            "label": label, "sha256": digest, "bytes": len(data),
                            "width": decoded.shape[1], "height": decoded.shape[0]})
    if not samples:
        raise ValueError("The ledger contains no capture rows.")
    return {"dataset": "M2 screw-station captures", "version": 1, "seed": None,
            "split_note": "Splits supplied by operator and checked by physical screw ID.", "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, help="Filled CSV next to the images or image subdirectory")
    args = parser.parse_args()
    try:
        manifest = build(args.ledger)
        output = args.ledger.with_name("manifest.json")
        payload = json.dumps(manifest, indent=2) + "\n"
        with output.open("x", encoding="utf-8") as target:
            target.write(payload)
    except (OSError, ValueError, csv.Error, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {len(manifest['samples'])} station captures to {output}.")


if __name__ == "__main__":
    main()
