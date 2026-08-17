"""Restart, recipe snapshots, region rules, and idempotent batch capture."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import cv2
from fastapi.testclient import TestClient
import numpy as np
from onnx import TensorProto, helper, save

from station.server import SHAPE, app


class BatchTests(unittest.TestCase):
    def test_batch_survives_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            model_path = folder / "identity.onnx"
            x = helper.make_tensor_value_info("x", TensorProto.FLOAT, SHAPE)
            y = helper.make_tensor_value_info("y", TensorProto.FLOAT, SHAPE)
            graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "fixture", [x], [y])
            save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), model_path)
            config = {"MODEL_PATH": str(model_path), "LINESIGHT_DATA_DIR": str(folder / "station")}
            capture_id = uuid4()
            pixels = np.zeros(SHAPE[-2:], dtype=np.uint8)
            pixels[20:24, 40:44] = pixels[80:90, 80:90] = 255
            encoded = cv2.imencode(".png", pixels)[1].tobytes()
            with patch.dict("os.environ", config):
                with TestClient(app) as client:
                    model = client.get("/health").json()
                    recipe = {"product":"Panel", "model_version":model["model_version"],
                              "threshold":.5, "minimum_area":12,
                              "region":{"x":30, "y":10, "width":30, "height":30}}
                    first = client.post("/api/recipes", json=recipe)
                    self.assertEqual(first.status_code, 201)
                    batch = client.post("/api/batches", json={
                        "number":"RUN-1", "operator":"Operator", "recipe_id":first.json()["id"]})
                    self.assertEqual(batch.status_code, 201)
                    bid = batch.json()["id"]
                    updated = client.post("/api/recipes", json={**recipe, "threshold":1.5}).json()
                    self.assertEqual(updated["version"], 2)
                    next_batch = client.post("/api/batches", json={
                        "number":"RUN-2", "operator":"Operator", "recipe_id":updated["id"]}).json()
                    self.assertEqual(next_batch["recipe"]["version"], 2)
                    self.assertEqual(next_batch["recipe"]["threshold"], 1.5)
                    query = f"/inspect?batch_id={bid}&capture_id={capture_id}&threshold=1.5"

                    def submit():
                        return client.post(query, files={"image": encoded})

                    with ThreadPoolExecutor(2) as pool:
                        responses = list(pool.map(lambda _: submit(), range(2)))
                    self.assertEqual([response.status_code for response in responses], [200, 200])
                    result = responses[0].json()
                    iid = result["inspection_id"]
                    self.assertEqual(responses[1].json()["inspection_id"], iid)
                    self.assertEqual(result["pixels"], 16)
                    self.assertTrue(result["reject"])
                    self.assertEqual(result["threshold"], .5)
                    self.assertTrue(client.post(f"/api/batches/{bid}/finish").json()["finished"])
                    self.assertEqual(submit().json()["inspection_id"], iid)
                    new_capture = client.post(f"/inspect?batch_id={bid}&capture_id={uuid4()}", files={"image": encoded})
                    self.assertEqual(new_capture.status_code, 409)
                with TestClient(app) as restarted:
                    listed = restarted.get(f"/api/inspections?batch_id={bid}&decision=reject").json()["items"]
                    self.assertEqual([item["id"] for item in listed], [iid])
                    self.assertEqual(restarted.get(f"/api/inspections?batch_id={bid}&decision=accept").json()["items"], [])
                    detail = restarted.get(f"/api/inspections/{iid}").json()
                    self.assertEqual(detail["recipe"]["version"], 1)
                    self.assertEqual(detail["recipe"]["region"], recipe["region"])
                    self.assertEqual(restarted.get(f"/api/inspections/{iid}/original").content, encoded)
                    mask = restarted.get(f"/api/inspections/{iid}/mask").content
                    mask_pixels = cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_GRAYSCALE)
                    self.assertEqual(np.count_nonzero(mask_pixels), 16)
                    self.assertEqual(mask_pixels[20, 40], 255)
                    self.assertEqual(mask_pixels[80, 80], 0)


if __name__ == "__main__":
    unittest.main()
