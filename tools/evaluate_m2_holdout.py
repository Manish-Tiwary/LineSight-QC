"""Lock the selected M2 artifacts and score independent station images without refitting."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort

from tools.train_m2 import HEIGHT, WIDTH, VIEWS, load_image, metrics, session


def read_record(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def write_record(path, record):
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as output:
        output.write(payload)


def read_model(folder, file, view, candidate, threshold):
    if Path(file).name != file or Path(file).suffix != ".onnx":
        raise ValueError("Choose a self-contained ONNX artifact beside its validation report.")
    if type(threshold) not in (int, float) or not math.isfinite(threshold):
        raise ValueError(f"A finite threshold is required for {view}.")
    raw = (folder / file).read_bytes()
    model = onnx.load_from_string(raw)
    metadata = {prop.key: prop.value for prop in model.metadata_props}
    if (metadata.get("result_type"), metadata.get("view"), metadata.get("candidate"),
            float(metadata.get("threshold", "nan"))) != ("classification", view, candidate, threshold):
        raise ValueError(f"ONNX metadata does not match the frozen selection for {view}.")
    return model, hashlib.sha256(raw).hexdigest()


def freeze(validation_path, development_path):
    validation, validation_hash = read_record(validation_path)
    _, development_hash = read_record(development_path)
    if "test" in validation or any("test" in result for result in validation["views"].values()):
        raise ValueError("Use validation.json as the source of the frozen selection.")
    if development_hash != validation["manifest_sha256"]:
        raise ValueError("The development manifest does not match the training report.")
    selections = {}
    for view, result in validation["views"].items():
        if view not in VIEWS:
            raise ValueError(f"Unknown screw view: {view}")
        name = result["selected"]
        chosen = result["candidates"][name]
        file, threshold = chosen["file"], chosen["threshold"]
        _, model_hash = read_model(validation_path.parent, file, view, name, threshold)
        selections[view] = {"candidate": name, "file": file, "threshold": threshold, "sha256": model_hash}
    if not selections:
        raise ValueError("No classifiers were selected in the validation report.")
    output = validation_path.with_name("frozen.json")
    write_record(output, {"schema_version": 1, "frozen_at": datetime.now(timezone.utc).isoformat(),
                          "development_manifest_sha256": development_hash,
                          "validation_sha256": validation_hash, "views": selections})
    return output


def holdout_rows(holdout, development, selections):
    if holdout.get("dataset") != "M2 screw-station captures":
        raise ValueError("Provide the independently labeled station manifest, not the official M2 manifest.")
    development_parts = {row.get("part_id") for row in development["samples"]}
    development_hashes = {row["sha256"] for row in development["samples"]}
    groups, seen_parts, seen_hashes = {}, set(), set()
    for row in holdout["samples"]:
        view, image = row["view"], row["image"]
        part, digest = row.get("part_id"), row["sha256"]
        if (row["split"] != "test" or view not in selections or not isinstance(part, str) or not part.strip()
                or row["label"] not in ("accept", "reject")):
            raise ValueError(f"Expected a labeled station test image with a physical part ID and frozen view: {image}")
        if part in development_parts or digest in development_hashes:
            raise ValueError(f"Holdout overlaps the frozen development inventory: {image}")
        if (part, view) in seen_parts or digest in seen_hashes:
            raise ValueError(f"Use one image per physical screw per view, with unique image bytes: {image}")
        seen_parts.add((part, view))
        seen_hashes.add(digest)
        groups.setdefault(view, []).append(row)
    if not groups:
        raise ValueError("No station holdout images were provided.")
    for view, rows in groups.items():
        if {row["label"] for row in rows} != {"accept", "reject"}:
            raise ValueError(f"The {view} holdout needs both good and defective screws.")
    return groups


def evaluate(lock_path, development_path, holdout_path, output):
    lock, lock_hash = read_record(lock_path)
    if lock.get("schema_version") != 1:
        raise ValueError("Unsupported frozen selection format.")
    development, development_hash = read_record(development_path)
    if development_hash != lock["development_manifest_sha256"]:
        raise ValueError("The development manifest changed after the freeze.")
    holdout, holdout_hash = read_record(holdout_path)
    selections = lock["views"]
    groups = holdout_rows(holdout, development, selections)
    root = holdout_path.resolve().parent
    report = {"frozen_sha256": lock_hash, "holdout_manifest_sha256": holdout_hash,
              "evaluated_at": datetime.now(timezone.utc).isoformat(),
              "onnxruntime": ort.__version__, "provider": "CPUExecutionProvider", "threads": 2,
              "views_without_holdout": sorted(selections.keys() - groups.keys()), "views": {}}
    for view, rows in sorted(groups.items()):
        selected = selections[view]
        threshold = selected["threshold"]
        model, model_hash = read_model(lock_path.parent, selected["file"], view, selected["candidate"], threshold)
        if model_hash != selected["sha256"]:
            raise ValueError(f"The {view} model changed after the freeze.")
        runtime = session(model)
        inputs, outputs = runtime.get_inputs(), runtime.get_outputs()
        if (len(inputs) != 1 or inputs[0].shape != [1, 1, HEIGHT, WIDTH] or inputs[0].type != "tensor(float)"
                or len(outputs) != 1 or outputs[0].shape != [1, 1] or outputs[0].type != "tensor(float)"):
            raise ValueError(f"The {view} model does not meet the station tensor contract.")
        scores, timings = [], []
        for row in rows:
            image = load_image(root, row)
            start = perf_counter()
            score = float(runtime.run(None, {inputs[0].name: image})[0].item())
            timings.append((perf_counter() - start) * 1000)
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for {row['image']}.")
            scores.append(score)
        labels = np.array([row["label"] == "reject" for row in rows])
        report["views"][view] = {**selected, **metrics(np.array(scores), labels, threshold, rows),
                                 "observations": [{"part_id": row["part_id"], "image": row["image"],
                                                   "label": row["label"], "score": score, "reject": score >= threshold}
                                                  for row, score in zip(rows, scores)],
                                 "onnx_inference_ms": {"p50": float(np.median(timings)),
                                                       "p95": float(np.percentile(timings, 95))}}
    write_record(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lock_command = commands.add_parser("freeze", help="Record the selected artifacts beside validation.json")
    lock_command.add_argument("validation", type=Path)
    lock_command.add_argument("development", type=Path)
    score_command = commands.add_parser("evaluate", help="Score a separate station test manifest")
    score_command.add_argument("lock", type=Path)
    score_command.add_argument("development", type=Path)
    score_command.add_argument("holdout", type=Path)
    score_command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            print(f"Wrote frozen selection to {freeze(args.validation, args.development)}.")
        else:
            evaluate(args.lock, args.development, args.holdout, args.output)
            print(f"Wrote holdout results to {args.output}.")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
