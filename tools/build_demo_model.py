"""Build the bundled ONNX model for the deterministic synthetic panel demo."""
import argparse
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

SHAPE = (1, 1, 160, 256)


def build(path):
    # Expected intensity of a clean panel from the renderer in engine.js.
    y, x = np.mgrid[:160, :256]
    reference = (142 + 29 * np.cos(x / 256 * 3.5 - .6) + 11 * np.sin(y / 38)) / 255
    initializer = numpy_helper.from_array(reference.astype(np.float32).reshape(SHAPE), "reference")
    inputs = [helper.make_tensor_value_info("image", TensorProto.FLOAT, SHAPE)]
    outputs = [helper.make_tensor_value_info("scores", TensorProto.FLOAT, SHAPE)]
    nodes = [
        helper.make_node("Sub", ["image", "reference"], ["residual"]),
        helper.make_node("Abs", ["residual"], ["absolute"]),
        helper.make_node("AveragePool", ["absolute"], ["scores"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(nodes, "synthetic-panel-reference", inputs, outputs, [initializer])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    save(model, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
