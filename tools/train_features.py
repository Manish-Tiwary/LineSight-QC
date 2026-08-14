"""Fit normal-image patch distances using pretrained SqueezeNet features."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper
from onnx.utils import Extractor
import onnxruntime as ort

from tools.dataset_manifest import digest
from tools.evaluate import HEIGHT, WIDTH
from tools.train_patch import distance_head, fit


def feature_model(backbone_path):
    backbone = onnx.load(backbone_path)
    input_name = backbone.graph.input[0].name
    fire_outputs = [node.output[0] for node in backbone.graph.node if node.op_type == "Concat"]
    if len(fire_outputs) < 2:
        raise ValueError("Expected the SqueezeNet 1.1 graph with Fire modules.")
    early = Extractor(onnx.shape_inference.infer_shapes(backbone)).extract_model([input_name], [fire_outputs[1]])
    early = compose.add_prefix(early, "backbone_")
    input_name = early.graph.input[0].name
    feature_name = early.graph.output[0].name
    nodes = [
        helper.make_node("Concat", ["image", "image", "image"], ["rgb"], axis=1),
        helper.make_node("Sub", ["rgb", "rgb_mean"], ["centered"]),
        helper.make_node("Div", ["centered", "rgb_std"], [input_name]),
        *early.graph.node,
        helper.make_node("LpNormalization", [feature_name], ["patch_grid"], axis=1, p=2),
    ]
    rgb_stats = {"rgb_mean": [.485, .456, .406], "rgb_std": [.229, .224, .225]}
    initializers = [*early.graph.initializer, *(numpy_helper.from_array(
        np.array(values, dtype=np.float32).reshape(1, 3, 1, 1), name) for name, values in rgb_stats.items())]
    return make_model(nodes, initializers, "patch_grid", [1, None, None, None])


def make_model(nodes, initializers, output, shape):
    graph = helper.make_graph(nodes, "SqueezeNetPatchDistance",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, HEIGHT, WIDTH])],
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, shape)], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    return model


def train(manifest, backbone, output):
    features = feature_model(backbone)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(features.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def describe(frame):
        values = session.run(None, {"image": frame[None, None].astype(np.float32) / 255})[0]
        return values[0].transpose(1, 2, 0)

    _, height, width = session.get_outputs()[0].shape[1:]
    if not isinstance(height, int) or not isinstance(width, int):
        height, width, _ = describe(np.zeros((HEIGHT, WIDTH), dtype=np.uint8)).shape

    def descriptors(frame):
        grid = describe(frame)
        return grid.reshape(-1, grid.shape[-1])

    bank = fit(manifest, descriptors)
    nodes, initializers = distance_head(bank, height, width)
    model = make_model([*features.graph.node, *nodes], [*features.graph.initializer, *initializers],
                       "map", [1, 1, HEIGHT, WIDTH])
    helper.set_model_props(model, {"backbone_sha256": digest(backbone.read_bytes()), "feature_layer": "second Fire module"})
    onnx.save(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("backbone", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.manifest, args.backbone, args.output)
