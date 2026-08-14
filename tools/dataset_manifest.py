"""Dataset manifest validation shared by evaluation and optional manifest-based training."""
import hashlib
import json
from pathlib import Path

SPLITS = {"train", "validation", "test"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_manifest(path):
    path = Path(path).resolve()
    root = path.parent
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    for key in ("dataset", "category", "source", "split_id"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"Missing dataset metadata: {key}")
    samples = manifest["samples"]
    seen_paths, groups, images = set(), {}, {}
    state = hashlib.sha256(path.read_bytes())
    for sample in samples:
        split = sample["split"]
        defect = sample["defect"]
        if split not in SPLITS or not isinstance(defect, str) or not defect.strip():
            raise ValueError(f"Invalid split or defect for {sample['image']}")
        image = (root / sample["image"]).resolve()
        if not image.is_relative_to(root) or image in seen_paths:
            raise ValueError(f"Duplicate or out-of-dataset image: {sample['image']}")
        seen_paths.add(image)
        fingerprint = digest(image.read_bytes())
        state.update(fingerprint.encode())
        if images.setdefault(fingerprint, split) != split:
            raise ValueError(f"Identical image found across splits: {sample['image']}")
        group = sample.get("group")
        if group and groups.setdefault(group, split) != split:
            raise ValueError(f"Capture group spans multiple splits: {group}")
        if defect == "good" and sample.get("mask"):
            raise ValueError(f"Normal image should omit its mask: {sample['image']}")
        if defect != "good":
            if not sample.get("mask"):
                raise ValueError(f"Defect needs a mask: {sample['image']}")
            mask = (root / sample["mask"]).resolve()
            if not mask.is_relative_to(root):
                raise ValueError(f"Mask outside dataset: {sample['mask']}")
            state.update(digest(mask.read_bytes()).encode())
    if {sample["split"] for sample in samples} != SPLITS:
        raise ValueError("Manifest must contain train, validation and test images.")
    return manifest, state.hexdigest()
