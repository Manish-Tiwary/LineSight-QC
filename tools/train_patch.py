"""Fit the grayscale patch-distance baseline and export ONNX using NumPy."""
import argparse
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper, save

from tools.dataset_manifest import load_manifest
from tools.evaluate import HEIGHT, WIDTH, read


def patches(frame):
    image = frame.astype(np.float32) / 255
    pooled = image.reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3))
    padded = np.pad(pooled, 1)
    return np.lib.stride_tricks.sliding_window_view(padded, (3, 3))[::2, ::2].reshape(-1, 9)


def fit(manifest_path, describe=patches):
    manifest, _ = load_manifest(manifest_path)
    training = [row for row in manifest["samples"] if row["split"] == "train"]
    if not training or any(row["defect"] != "good" for row in training):
        raise ValueError("Patch training requires a normal-only train split.")
    rng = np.random.default_rng(17)
    root = manifest_path.resolve().parent
    sampled = []
    for row in training:
        descriptors = describe(read(root / row["image"]))
        sampled.append(descriptors[rng.choice(len(descriptors), min(64, len(descriptors)), replace=False)])
    bank = np.concatenate(sampled)
    return bank[rng.choice(len(bank), min(len(bank), 512), replace=False)]


def distance_head(bank, height, width):
    node = helper.make_node
    initializers = {
        "bank_t": np.ascontiguousarray(bank.T),
        "bank_norm": (bank ** 2).sum(axis=1),
        "feature_shape": np.array([height * width, bank.shape[1]], dtype=np.int64),
        "map_shape": np.array([1, 1, height, width], dtype=np.int64),
        "feature_axis": np.array([1], dtype=np.int64),
        "two": np.float32(2),
        "zero": np.float32(0),
        "map_size": np.array([1, 1, HEIGHT, WIDTH], dtype=np.int64),
    }
    nodes = [
        node("Transpose", ["patch_grid"], ["grid_hwc"], perm=[0, 2, 3, 1]),
        node("Reshape", ["grid_hwc", "feature_shape"], ["features"]),
        node("Mul", ["features", "features"], ["squares"]),
        node("ReduceSum", ["squares", "feature_axis"], ["feature_norm"], keepdims=1),
        node("MatMul", ["features", "bank_t"], ["dot"]),
        node("Mul", ["dot", "two"], ["scaled_dot"]),
        node("Add", ["feature_norm", "bank_norm"], ["norms"]),
        node("Sub", ["norms", "scaled_dot"], ["distances"]),
        node("ReduceMin", ["distances"], ["nearest"], axes=[1], keepdims=0),
        node("Max", ["nearest", "zero"], ["nonnegative"]),
        node("Sqrt", ["nonnegative"], ["scores"]),
        node("Reshape", ["scores", "map_shape"], ["small_map"]),
        node("Resize", ["small_map", "", "", "map_size"], ["map"], mode="linear",
             coordinate_transformation_mode="half_pixel"),
    ]
    return nodes, [numpy_helper.from_array(np.asarray(value), name) for name, value in initializers.items()]


def export(bank, output):
    nodes, initializers = distance_head(bank, HEIGHT // 4, WIDTH // 4)
    graph = helper.make_graph([
        helper.make_node("AveragePool", ["image"], ["pooled"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["pooled", "patch_filters"], ["patch_grid"], pads=[1, 1, 1, 1], strides=[2, 2]),
        *nodes,
    ], "PatchDistance", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, HEIGHT, WIDTH])],
        [helper.make_tensor_value_info("map", TensorProto.FLOAT, [1, 1, HEIGHT, WIDTH])],
        [numpy_helper.from_array(np.eye(9, dtype=np.float32).reshape(9, 1, 3, 3), "patch_filters"), *initializers])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    checker.check_model(model)
    save(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(fit(args.manifest), args.output)
