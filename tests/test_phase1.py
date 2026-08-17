"""Run with python -m unittest test_phase1 after installing onnx and httpx."""
import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np
from onnx import TensorProto, helper, save

from station.server import app, MAX_UPLOAD, SHAPE


class StationTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", {"LINESIGHT_DATA_DIR": folder}))
    def test_invalid_model_keeps_station_available(self):
        with patch.dict("os.environ", {"MODEL_PATH": "missing-test-model.onnx"}), TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertFalse(client.get("/health").json()["ready"])
            self.assertEqual(client.post("/inspect?threshold=.5", files={"image": b"image"}).status_code, 503)

    def test_identity_model_decision_and_aligned_mask(self):
        source = helper.make_tensor_value_info("image", TensorProto.FLOAT, SHAPE)
        output = helper.make_tensor_value_info("scores", TensorProto.FLOAT, SHAPE)
        graph = helper.make_graph([helper.make_node("Identity", ["image"], ["scores"])],
                                  "fixture", [source], [output])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "identity.onnx"
            save(model, path)
            with patch.dict("os.environ", {"MODEL_PATH": str(path), "MODEL_THRESHOLD": ".5"}), TestClient(app) as client:
                health = client.get("/health").json()
                self.assertTrue(health["ready"])
                frame = np.zeros(SHAPE[-2:], dtype=np.uint8)
                frame[20:24, 40:44] = 255
                encoded = cv2.imencode(".png", frame)[1].tobytes()
                response = client.post("/inspect?threshold=.5", files={"image": encoded})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertTrue(result["reject"])
                self.assertEqual(result["pixels"], 16)
                self.assertEqual(result["model_version"], health["model_version"])
                for key in ("frame_png", "mask_png"):
                    payload = np.frombuffer(base64.b64decode(result[key]), np.uint8)
                    np.testing.assert_array_equal(cv2.imdecode(payload, cv2.IMREAD_GRAYSCALE), frame)
                accepted = client.post("/inspect?threshold=1.1", files={"image": encoded})
                self.assertFalse(accepted.json()["reject"])
                self.assertEqual(client.post("/inspect?threshold=.5", files={"image": b"invalid"}).status_code, 422)
                self.assertEqual(client.post("/inspect?threshold=inf", files={"image": encoded}).status_code, 422)
                self.assertEqual(client.post("/inspect?threshold=.5", files={"image": b"x" * (MAX_UPLOAD + 1)}).status_code, 413)


if __name__ == "__main__":
    unittest.main()
