"""Train and compare scalar ONNX classifiers for the M2 head and thread views."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

from tools.evaluate import HEIGHT, WIDTH
from tools.train_features import feature_model, make_model

VIEWS = ("head", "thread")
SPLITS = ("train", "validation", "test")
RIDGE = 0.01


def load_image(root, sample):
    path = (root / sample["image"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image path escapes the dataset root: {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sample["sha256"]:
        raise ValueError(f"Image differs from the prepared manifest: {path}")
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f"Cannot decode {path}")
    resized = cv2.resize(pixels, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return resized[None, None].astype(np.float32) / 255


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def descriptor_models(backbone, compare_edges=False):
    baseline = [helper.make_node("AveragePool", ["image"], ["grid"], kernel_shape=[16, 16], strides=[16, 16]),
                helper.make_node("Flatten", ["grid"], ["embedding"])]
    yield "pooled_intensity", make_model(baseline, [], "embedding", [1, HEIGHT // 16 * (WIDTH // 16)])
    if compare_edges:
        horizontal = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        kernels = np.stack([horizontal, horizontal.T])[:, None]
        edges = [helper.make_node("Conv", ["image", "edge_kernels"], ["gradient"]),
                 helper.make_node("Abs", ["gradient"], ["magnitude"]),
                 helper.make_node("AveragePool", ["magnitude"], ["edge_grid"], kernel_shape=[16, 16],
                                  strides=[16, 16], ceil_mode=1),
                 helper.make_node("Flatten", ["edge_grid"], ["embedding"])]
        yield "pooled_sobel", make_model(edges, [numpy_helper.from_array(kernels, "edge_kernels")],
                                        "embedding", [1, 2 * (HEIGHT // 16) * (WIDTH // 16)])
    if backbone is not None:
        features = feature_model(backbone)
        pool = helper.make_node("GlobalAveragePool", ["patch_grid"], ["feature_mean"])
        flatten = helper.make_node("Flatten", ["feature_mean"], ["embedding"])
        channels = features.graph.output[0].type.tensor_type.shape.dim[1]
        shape = [1, channels.dim_value or None]
        yield "squeezenet", make_model([*features.graph.node, pool, flatten], features.graph.initializer,
                                      "embedding", shape)


def fit(descriptors, labels):
    inputs = np.asarray(descriptors, dtype=np.float64)
    weights = np.where(labels, 0.5 / labels.sum(), 0.5 / (~labels).sum())
    center = weights @ inputs
    centered = inputs - center
    targets = labels.astype(float) - 0.5
    covariance = (centered.T * weights) @ centered
    coefficients = np.linalg.solve(covariance + RIDGE * np.eye(covariance.shape[0]),
                                  centered.T @ (weights * targets)).astype(np.float32)
    return coefficients.reshape(-1, 1), np.array([0.5 - center @ coefficients], dtype=np.float32)


def error_counts(scores, labels, threshold):
    reject = np.asarray(scores, dtype=np.float64) >= threshold
    return int(np.count_nonzero(labels & ~reject)), int(np.count_nonzero(~labels & reject))


def balanced_loss(misses, false_rejects, labels):
    return (misses / np.count_nonzero(labels) + false_rejects / np.count_nonzero(~labels)) / 2


def choose_threshold(scores, labels):
    values = np.unique(scores.astype(np.float64))
    candidates = np.r_[values[0] - 1, (values[:-1] + values[1:]) / 2, values[-1] + 1]
    tradeoff = []
    for threshold in candidates:
        misses, false_rejects = error_counts(scores, labels, threshold)
        tradeoff.append((balanced_loss(misses, false_rejects, labels), misses, false_rejects, float(threshold)))
    return min(tradeoff)[-1], tradeoff


def metrics(scores, labels, threshold, rows):
    misses, false_rejects = error_counts(scores, labels, threshold)
    defects = int(np.count_nonzero(labels))
    good = len(labels) - defects
    errors = np.flatnonzero((np.asarray(scores, dtype=np.float64) >= threshold) != labels)
    ranked = sorted(errors, key=lambda i: -abs(float(scores[i]) - threshold))
    return {"defects": defects, "good": good, "missed_defects": misses, "false_rejects": false_rejects,
            "correct_accepts": good - false_rejects, "correct_rejects": defects - misses,
            "balanced_error": balanced_loss(misses, false_rejects, labels),
            "examples": [{"image": rows[i]["image"], "label": rows[i]["label"], "score": float(scores[i])}
                         for i in ranked[:10]]}


def evaluate(reference, exported, root, rows, weights, bias, threshold):
    scores, timings = [], []
    max_delta = 0.0
    for row in rows:
        image = load_image(root, row)
        embedding = reference.run(None, {"image": image})[0]
        native = float((embedding @ weights + bias).item())
        start = perf_counter()
        score = float(exported.run(None, {"image": image})[0].item())
        timings.append((perf_counter() - start) * 1000)
        max_delta = max(max_delta, abs(score - native))
        if not np.isclose(score, native, rtol=1e-5, atol=1e-6) or (score >= threshold) != (native >= threshold):
            raise ValueError(f"ONNX score or decision differs for {row['image']}: {score} vs {native}")
        scores.append(score)
    labels = np.array([row["label"] == "reject" for row in rows])
    return {**metrics(np.array(scores), labels, threshold, rows), "max_onnx_score_delta": max_delta,
            "onnx_inference_ms": {"p50": float(np.median(timings)), "p95": float(np.percentile(timings, 95))}}


def train(manifest_path, output, backbone=None, validation_only=False, compare_edges=False, view=None):
    if compare_edges and not validation_only:
        raise ValueError("Use --validation-only with --compare-edges to preserve the official test baseline.")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    root = manifest_path.resolve().parent
    views = (view,) if view else VIEWS
    datasets = {(name, split): [] for name in views for split in SPLITS}
    for sample in manifest["samples"]:
        if sample["view"] not in views and sample["view"] in VIEWS:
            continue
        if sample["label"] not in ("accept", "reject"):
            raise ValueError(f"Unknown classification label: {sample['label']}")
        datasets[sample["view"], sample["split"]].append(sample)
    for (view, split), rows in datasets.items():
        if split == "test" and validation_only:
            continue
        if {row["label"] for row in rows} != {"accept", "reject"}:
            raise ValueError(f"Expected both labels in the {view}/{split} split.")

    output.mkdir(parents=True)
    report = {"source": manifest.get("doi") or manifest["dataset"], "version": manifest["version"],
              "manifest_sha256": hashlib.sha256(raw).hexdigest(), "split_seed": manifest["seed"],
              "backbone_sha256": hashlib.sha256(backbone.read_bytes()).hexdigest() if backbone else None,
              "ridge": RIDGE, "model_version": "m2-classification-v1", "views": {},
              "runtime": {"onnxruntime": ort.__version__, "provider": "CPUExecutionProvider", "threads": 2,
                          "platform": platform.platform(), "processor": platform.processor()},
              "input": {"shape": [1, 1, HEIGHT, WIDTH], "color": "grayscale", "resize": "INTER_AREA",
                        "normalization": "divide by 255"},
              "threshold_rule": "Minimize validation balanced error, then missed defects."}
    descriptors = [(name, graph, session(graph)) for name, graph in descriptor_models(backbone, compare_edges)]
    selected = {}
    for view in views:
        candidates = {}
        train_rows, validation_rows = (datasets[view, split] for split in SPLITS[:2])
        labels = np.array([row["label"] == "reject" for row in train_rows])
        validation_labels = np.array([row["label"] == "reject" for row in validation_rows])
        for name, graph, reference in descriptors:
            def embeddings(rows):
                return np.stack([reference.run(None, {"image": load_image(root, row)})[0][0] for row in rows])

            weights, bias = fit(embeddings(train_rows), labels)
            scores = (embeddings(validation_rows) @ weights + bias).ravel()
            threshold, tradeoff = choose_threshold(scores, validation_labels)
            nodes = [*graph.graph.node, helper.make_node("MatMul", ["embedding", "weights"], ["linear"]),
                     helper.make_node("Add", ["linear", "bias"], ["score"])]
            model = make_model(nodes, [*graph.graph.initializer, numpy_helper.from_array(weights, "weights"),
                                      numpy_helper.from_array(bias, "bias")], "score", [1, 1])
            helper.set_model_props(model, {"result_type": "classification", "view": view,
                                          "threshold": repr(threshold), "candidate": name,
                                          "version": report["model_version"]})
            file = f"{view}-{name}.onnx"
            onnx.save(model, output / file)
            exported = session(model)
            validation = evaluate(reference, exported, root, validation_rows, weights, bias, threshold)
            details = {"file": file, "threshold": threshold, "validation": validation,
                       "validation_tradeoff": [{"threshold": t, "balanced_error": loss, "missed_defects": miss,
                                                "false_rejects": false} for loss, miss, false, t in tradeoff]}
            candidates[name] = (details, reference, exported, weights, bias)
        best = min(candidates, key=lambda name: (candidates[name][0]["validation"]["balanced_error"],
                                                candidates[name][0]["validation"]["missed_defects"], name))
        selected[view] = candidates[best]
        report["views"][view] = {"selected": best, "training_samples": len(train_rows),
                                 "candidates": {name: data[0] for name, data in candidates.items()}}
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not validation_only:
        for view, (details, reference, exported, weights, bias) in selected.items():
            report["views"][view]["test"] = evaluate(reference, exported, root, datasets[view, "test"],
                                                     weights, bias, details["threshold"])
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="New local directory for classifiers and reports")
    parser.add_argument("--backbone", type=Path, help="Also evaluate pretrained SqueezeNet 1.1 features")
    parser.add_argument("--validation-only", action="store_true", help="Leave official test images unopened")
    parser.add_argument("--compare-edges", action="store_true", help="Compare pooled Sobel features on development data")
    parser.add_argument("--view", choices=VIEWS, help="Train only the selected view")
    args = parser.parse_args()
    try:
        train(args.manifest, args.output, args.backbone, args.validation_only, args.compare_edges, args.view)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
