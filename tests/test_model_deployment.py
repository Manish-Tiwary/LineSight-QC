"""Regression checks for admin model deployment and rollback."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import onnx
from onnx import TensorProto, helper

from tools.build_demo_model import build
from station.server import SHAPE, app
from station.station_auth import put_account
from station.station_backup import backup, restore
from station.storage import Store


class ModelDeploymentTests(unittest.TestCase):
    def test_compatible_deployment_survives_restart_and_can_roll_back(self):
        intent = {"X-LineSight-Intent": "1"}
        password = "Example deployment password"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            models = root / "models"
            models.mkdir()
            demo = root / "demo.onnx"
            build(demo)
            identity = helper.make_graph([helper.make_node("Identity", ["image"], ["map"])], "Identity",
                                         [helper.make_tensor_value_info("image", TensorProto.FLOAT, SHAPE)],
                                         [helper.make_tensor_value_info("map", TensorProto.FLOAT, SHAPE)])
            onnx.save(helper.make_model(identity, opset_imports=[helper.make_opsetid("", 17)], ir_version=10),
                      models / "identity.onnx")
            (models / "broken.onnx").write_bytes(b"not a checkpoint")
            data = root / "station"
            store = Store(data)
            put_account(store, "admin", "admin", password)
            put_account(store, "operator", "operator", password)
            env = {"LINESIGHT_DATA_DIR": str(data), "LINESIGHT_MODEL_DIR": str(models),
                   "MODEL_PATH": str(demo), "MODEL_THRESHOLD": ".1"}

            def login(client, user):
                self.assertEqual(client.post("/api/session", headers=intent,
                                             json={"username": user, "password": password}).status_code, 200)

            with patch.dict(os.environ, env), patch("station.server.DEMO_MODEL", demo):
                with TestClient(app) as client:
                    original = client.get("/health").json()
                    login(client, "operator")
                    self.assertEqual(client.get("/api/models").status_code, 403)
                    candidate = {"checkpoint": "identity.onnx", "threshold": .6}
                    self.assertEqual(client.post("/api/models/deploy", headers=intent, json=candidate).status_code, 403)
                    batch = client.post("/api/batches", headers=intent, json={"number": "OLD-1", "operator": "operator",
                                        "recipe_id": original["demo_recipe_id"]}).json()
                    login(client, "admin")
                    self.assertEqual(client.post("/api/models/deploy", headers=intent, json=candidate).status_code, 409)
                    self.assertEqual(client.get("/health").json(), original)
                    self.assertEqual(client.post(f"/api/batches/{batch['id']}/finish", headers=intent).status_code, 200)
                    bad = client.post("/api/models/deploy", headers=intent, json={"checkpoint": "broken.onnx"})
                    self.assertEqual(bad.status_code, 422)
                    self.assertEqual(client.get("/health").json(), original)
                    changed = client.post("/api/models/deploy", headers=intent, json=candidate)
                    self.assertEqual(changed.status_code, 200)
                    self.assertEqual(changed.json()["recommended_threshold"], .6)
                    active = changed.json()["model_version"]
                    self.assertNotEqual(active, original["model_version"])
                    self.assertEqual(client.get(f"/api/batches/{batch['id']}").json()["recipe"]["model_version"],
                                     original["model_version"])
                archive = root / "station.zip"
                manifest = backup(data, archive)
                self.assertEqual(set(manifest["modelVersions"]), {original["model_version"], active})
                restored = root / "restored"
                restore(archive, restored)
                with patch.dict(os.environ, {"LINESIGHT_DATA_DIR": str(restored)}), TestClient(app) as client:
                    self.assertEqual(client.get("/health").json()["model_version"], active)
                    login(client, "admin")
                    rolled_back = client.post("/api/models/rollback", headers=intent, json={})
                    self.assertEqual(rolled_back.json(), {key: value for key, value in original.items() if key != "status"})
                    self.assertEqual(client.get("/api/models").json()["previous"]["version"], active)
                    actions = [event["action"] for event in client.get("/api/audit").json()]
                    self.assertEqual(actions[:2], ["model.rolled_back", "model.deployed"])
                with patch.dict(os.environ, {"LINESIGHT_DATA_DIR": str(restored)}), TestClient(app) as client:
                    self.assertEqual(client.get("/health").json(), original)
