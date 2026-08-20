"""Score the frozen M2 thread classifier on the MVTec AD Screw test split."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from tools.evaluate_m2_holdout import read_record, score_view, write_record

SOURCE = "https://www.mvtec.com/research-teaching/datasets/mvtec-ad"
TEST_COUNTS = {"good": 41, "thread_side": 23, "thread_top": 23,
               "manipulated_front": 24, "scratch_head": 24, "scratch_neck": 25}
THREAD_GROUPS = ("good", "thread_side", "thread_top")


def test_inventory(root):
    paths = {}
    for category, expected in TEST_COUNTS.items():
        files = sorted((root / "test" / category).glob("*.png"))
        if len(files) != expected:
            raise ValueError(f"Expected {expected} MVTec Screw test images in {category}, found {len(files)}.")
        for path in files:
            relative = path.relative_to(root).as_posix()
            paths[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return paths


def benchmark(lock_path, development_path, category, output, previous=None):
    lock, frozen_sha = read_record(lock_path)
    development, development_sha = read_record(development_path)
    if lock.get("schema_version") != 1 or development_sha != lock["development_manifest_sha256"]:
        raise ValueError("The frozen selection and development manifest do not match.")
    root = category.resolve()
    inventory = test_inventory(root)
    development_hashes = {sample["sha256"] for sample in development["samples"]}
    rows = []
    for image, checksum in inventory.items():
        group = Path(image).parent.name
        if group not in THREAD_GROUPS:
            continue
        if checksum in development_hashes:
            raise ValueError(f"MVTec test image overlaps model development: {image}")
        rows.append({"image": image, "sha256": checksum, "category": group,
                     "label": "accept" if group == "good" else "reject"})
    scored = score_view(lock_path.parent, lock["views"]["thread"], "thread", root, rows)
    observations = scored["observations"]
    by_category = {group: {"images": TEST_COUNTS[group],
                           "rejected": sum(row["reject"] for row in observations if row["category"] == group)}
                   for group in THREAD_GROUPS}
    report = {"dataset": "MVTec AD Screw", "source": SOURCE, "license": "CC BY-NC-SA 4.0",
              "scope": "Cross-dataset thread benchmark on whole screw images",
              "frozen_sha256": frozen_sha, "evaluated_at": datetime.now(timezone.utc).isoformat(),
              "image_sha256": inventory, "excluded_test_categories": {
                  group: count for group, count in TEST_COUNTS.items() if group not in THREAD_GROUPS},
              "categories": by_category, "thread": scored}
    if previous is not None:
        prior = test_inventory(previous.resolve())
        report["overlap_with_previous_copy"] = {"identical_at_same_path": sum(
            checksum == prior.get(image) for image, checksum in inventory.items()), "test_images": len(inventory)}
    write_record(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument("screw_category", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Earlier Screw directory to check for identical test files")
    args = parser.parse_args()
    try:
        benchmark(args.lock, args.development, args.screw_category, args.output, args.previous)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote MVTec Screw cross-dataset results to {args.output}.")


if __name__ == "__main__":
    main()
