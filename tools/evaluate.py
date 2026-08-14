"""Evaluate the browser residual detectors and ONNX models on a labeled manifest."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4

import cv2
import numpy as np
import onnxruntime as ort

from tools.dataset_manifest import digest, load_manifest

ROOT = Path(__file__).parent
WIDTH, HEIGHT = 256, 160
MIN_AREA = 8


def read(path, mask=False):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA)


def image_score(scores):
    return float(np.partition(scores.ravel(), -MIN_AREA)[-MIN_AREA])


def calibrate(scores, target):
    ordered = sorted(scores, reverse=True)
    allowed = int(len(ordered) * target)
    boundary = np.float32(max(0, ordered[allowed]))
    return float(np.nextafter(boundary, np.float32(np.inf)))


def auroc(labels, scores):
    normal = np.sort(scores[~labels])
    left = np.searchsorted(normal, scores[labels], side="left")
    right = np.searchsorted(normal, scores[labels], side="right")
    return float(np.mean((left + right) / (2 * len(normal))))


def evaluate_model(samples, frames, truth, maps, threshold, times, output, model_id):
    labels = np.array([sample["defect"] != "good" for sample in samples])
    scores = np.array([image_score(score_map) for score_map in maps])
    pred = maps >= threshold
    reject = pred.sum(axis=(1, 2)) >= MIN_AREA
    fp, fn = reject & ~labels, ~reject & labels
    defect_results = {}
    for sample, missed in zip(samples, fn):
        defect = sample["defect"]
        if defect != "good":
            counts = defect_results.setdefault(defect, {"samples": 0, "misses": 0})
            counts["samples"] += 1
            counts["misses"] += int(missed)
    overlap = (truth & pred).sum(axis=(1, 2))
    union = (truth | pred).sum(axis=(1, 2))
    examples = []
    groups = [
        ("missed_defect", np.flatnonzero(fn)),
        ("false_reject", np.flatnonzero(fp)),
        ("low_overlap", sorted(np.flatnonzero(labels & reject), key=lambda i: overlap[i] / max(1, union[i])))
    ]
    for kind, indices in groups:
        for index in list(indices)[:4]:
            key = f"{model_id}-{kind}-{index}"
            for suffix, pixels in (("image", frames[index]), ("truth", truth[index]), ("prediction", pred[index])):
                array = pixels.astype(np.uint8) * 255 if pixels.dtype == np.bool_ else pixels
                if not cv2.imwrite(str(output / f"{key}-{suffix}.png"), array):
                    raise OSError("Could not write evaluation preview.")
            examples.append({"id":key, "sample":samples[index]["image"], "defect":samples[index]["defect"],
                             "kind":kind, "score":float(scores[index]), "reject":bool(reject[index]),
                             "iou":float(overlap[index] / max(1, union[index]))})
    return {
        "auroc":auroc(labels, scores), "iou":float(overlap.sum() / max(1, union.sum())),
        "pixel_accuracy":float(np.mean(truth == pred)), "false_reject_rate":float(fp.sum()/sum(~labels)),
        "miss_rate":float(fn.sum()/sum(labels)), "false_rejects":int(fp.sum()), "misses":int(fn.sum()),
        "mean_ms":float(np.mean(times)), "p95_ms":float(np.percentile(times, 95)), "examples":examples,
        "defects":defect_results,
    }


def onnx_maps(path, frames):
    model = path.read_bytes()
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    def infer(frame):
        prepared = frame[None, None].astype(np.float32) / 255
        start = time.perf_counter()
        scores = session.run(None, {input_name: prepared})[0]
        ms = (time.perf_counter() - start) * 1000
        if scores.shape != (1, 1, HEIGHT, WIDTH) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid ONNX score map: {path}")
        return scores[0, 0], ms
    infer(frames[0])
    maps, times = zip(*(infer(frame) for frame in frames))
    return np.array(maps, dtype=np.float32), times, digest(model)


def run(manifest_path, model_paths, directory, target):
    manifest, fingerprint = load_manifest(manifest_path)
    root = manifest_path.resolve().parent
    train = [s for s in manifest["samples"] if s["split"] == "train" and s["defect"] == "good"]
    validation = [s for s in manifest["samples"] if s["split"] == "validation" and s["defect"] == "good"]
    test = [s for s in manifest["samples"] if s["split"] == "test"]
    normal_count = sum(s["defect"] == "good" for s in test)
    if not train or not validation or not 0 < normal_count < len(test):
        raise ValueError("Supply normal training and validation samples, and both classes in the test split.")
    frames = [read(root / s["image"]) for s in validation + test]
    truth = np.array([read(root / s["mask"], mask=True) > 0 if "mask" in s
                      else np.zeros((HEIGHT, WIDTH), dtype=bool) for s in test])
    directory.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    model_results = []
    with tempfile.TemporaryDirectory(dir=directory) as staging, tempfile.TemporaryDirectory() as temp:
        scratch, output = Path(temp), Path(staging) / run_id
        output.mkdir()
        training_frames = [read(root / s["image"]) for s in train]
        names = [f"frame-{i}.bin" for i in range(len(train) + len(frames))]
        for name, frame in zip(names, training_frames + frames):
            (scratch / name).write_bytes(frame.tobytes())
        (scratch / "job.json").write_text(json.dumps({"train":names[:len(train)], "evaluate":names[len(train):]}), encoding="utf-8")
        command = subprocess.run(["node", str(ROOT / "evaluate_browser.cjs"), temp], check=True, capture_output=True, text=True)
        browser_times = json.loads(command.stdout)

        def record(name, kind, version, maps, times):
            n = len(validation)
            validation_scores = [image_score(score_map) for score_map in maps[:n]]
            threshold = calibrate(validation_scores, target)
            result = evaluate_model(test, frames[n:], truth, maps[n:], threshold, times[n:],
                                    output, f"model-{len(model_results)}")
            model_results.append({"name":name, "kind":kind, "version":version, "threshold":threshold,
                                  "validation_false_rejects":sum(score >= threshold for score in validation_scores),
                                  **result})

        engine_hash = digest((ROOT.parent / "web" / "engine.js").read_bytes())
        for method, times in browser_times.items():
            maps = np.array([np.fromfile(scratch / f"{method}-{i}.bin", dtype="<f4").reshape(HEIGHT, WIDTH)
                             for i in range(len(frames))])
            record(method, "browser residual (Node.js)", engine_hash, maps, times)
        for path in model_paths:
            maps, times, version = onnx_maps(path, frames)
            record(path.stem, "ONNX Runtime CPU", version, maps, times)
        report = {key:manifest[key] for key in ("dataset", "category", "source", "split_id")}
        report.update(id=run_id, created=datetime.now(timezone.utc).isoformat(),
                      split_note=manifest.get("split_note", ""), manifest_sha256=fingerprint,
                      hardware={"system":platform.platform(), "cpu":platform.processor() or platform.machine(),
                                "onnxruntime":ort.__version__,
                                "node":subprocess.check_output(["node", "--version"], text=True).strip()},
                      frame={"width":WIDTH,"height":HEIGHT,"minimum_defect_pixels":MIN_AREA},
                      counts={"train_normals":len(train),"validation_normals":len(validation),
                              "test_normals":normal_count,"test_defective":len(test)-normal_count},
                      validation_target_false_reject_rate=target, models=model_results)
        shutil.copyfile(manifest_path, output / "manifest.json")
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        output.rename(directory / run_id)
    return directory / run_id / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", action="append", type=Path, default=[], help="ONNX checkpoint; repeat to compare models")
    parser.add_argument("--output", type=Path, default=Path("data/station/evaluations"))
    parser.add_argument("--validation-frr", type=float, default=.05)
    args = parser.parse_args()
    if not 0 <= args.validation_frr < 1:
        parser.error("Validation false-rejection rate must be in [0, 1).")
    print(run(args.manifest, args.model, args.output, args.validation_frr))
