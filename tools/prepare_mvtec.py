"""Create a LineSight manifest from an MVTec AD category directory."""
import argparse
import json
from pathlib import Path


def build(category, validation_count, source):
    normals = sorted((category / "train" / "good").glob("*.png"))
    if not 0 < validation_count < len(normals):
        raise ValueError("Reserve at least one normal for training and one for validation.")
    samples = []
    for i, image in enumerate(normals):
        samples.append({"image": image.relative_to(category).as_posix(),
                        "split": "validation" if i >= len(normals)-validation_count else "train",
                        "defect": "good"})
    for image in sorted((category / "test").glob("*/*.png")):
        defect = image.parent.name
        sample = {"image": image.relative_to(category).as_posix(), "split":"test", "defect":defect}
        if defect != "good":
            sample["mask"] = f"ground_truth/{defect}/{image.stem}_mask.png"
            if not (category / sample["mask"]).is_file():
                raise ValueError(f"Missing mask for {image}")
        samples.append(sample)
    return {"dataset":"MVTec AD", "category":category.name, "source":source,
            "split_id":f"provided-training-{len(normals)}-tail-validation-{validation_count}-official-test",
            "split_note":"Validation uses the tail of the provided normal training files. Official test split is preserved. Physical part IDs are unavailable.",
            "samples":samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", type=Path)
    parser.add_argument("--validation-count", type=int, default=20)
    parser.add_argument("--source", default="https://www.mvtec.com/research-teaching/datasets/mvtec-ad")
    args = parser.parse_args()
    manifest = build(args.category, args.validation_count, args.source)
    (args.category / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
