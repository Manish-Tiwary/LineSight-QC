"""Managed-mode session, role and audit regression checks."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import cv2
from fastapi.testclient import TestClient
import numpy as np

from tools.build_demo_model import build
from station.server import app
from station.station_auth import COOKIE, put_account
from station.station_backup import backup, restore
from station.storage import Store


class StationAuthTests(unittest.TestCase):
    def test_roles_audit_and_restored_sessions(self):
        password = "Station example password"
        intent = {"X-LineSight-Intent": "1"}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "demo.onnx"
            build(model)
            folder = root / "data"
            store = Store(folder)
            for role in ("operator", "reviewer", "admin"):
                put_account(store, role, role, password)
            env = {"LINESIGHT_DATA_DIR": str(folder), "MODEL_PATH": str(model), "MODEL_THRESHOLD": ".1",
                   "LINESIGHT_AUTH": "0"}
            with patch.dict(os.environ, env), TestClient(app, base_url="https://testserver") as client:
                self.assertEqual(client.get("/api/session").json(), {"required": True, "user": None})
                self.assertEqual(client.get("/api/batches").status_code, 401)
                self.assertEqual(client.get("/api/evaluations").status_code, 401)
                self.assertEqual(client.get("/api/diagnostics").status_code, 401)
                self.assertEqual(client.post("/inspect", files={"image": b"x"}).status_code, 401)

                def sign_in(role):
                    response = client.post("/api/session", headers=intent, json={"username": role, "password": password})
                    self.assertEqual(response.status_code, 200)
                    for attribute in ("httponly", "samesite=strict", "secure"):
                        self.assertIn(attribute, response.headers["set-cookie"].lower())

                version = client.get("/health").json()["model_version"]
                recipe = {"product": "Test panel", "model_version": version, "threshold": .1}
                sign_in("reviewer")
                self.assertEqual(client.post("/api/recipes", json=recipe).status_code, 403)
                published = client.post("/api/recipes", headers=intent, json=recipe)
                self.assertEqual(published.status_code, 201)
                batch_input = {"number": "RUN-1", "operator": "Spoofed name", "recipe_id": published.json()["id"]}
                self.assertEqual(client.post("/api/batches", headers=intent, json=batch_input).status_code, 403)

                old_token = client.cookies.get(COOKIE)
                sign_in("operator")
                self.assertEqual(client.get("/api/diagnostics").status_code, 200)
                self.assertNotEqual(client.cookies.get(COOKIE), old_token)
                self.assertEqual(client.post("/api/recipes", headers=intent, json=recipe).status_code, 403)
                batch = client.post("/api/batches", headers=intent, json=batch_input).json()
                self.assertEqual(batch["operator"], "operator")
                frame = cv2.imencode(".png", np.full((160, 256), 255, dtype=np.uint8))[1].tobytes()
                captured = client.post(f"/inspect?batch_id={batch['id']}&capture_id={uuid4()}",
                                       headers=intent, files={"image": frame}).json()
                path = f"/api/inspections/{captured['inspection_id']}/reviews"
                review = {"reviewer": "Spoofed name", "disposition": "false_rejection"}
                self.assertEqual(client.post(path, headers=intent, json=review).status_code, 403)
                self.assertEqual(client.post(f"/api/batches/{batch['id']}/manual-qc", headers=intent,
                                             files={"log": b"physical_part_id,manual_decision\nA,accept\n"}).status_code, 403)
                self.assertEqual(client.get("/api/audit").status_code, 403)

                sign_in("reviewer")
                decision = client.post(path, headers=intent, json=review)
                self.assertEqual(decision.status_code, 201)
                self.assertEqual(decision.json()["reviewer"], "reviewer")
                self.assertEqual(client.get("/api/audit").status_code, 403)
                sign_in("admin")
                events = client.get("/api/audit").json()
                self.assertEqual([(event["actor"], event["action"]) for event in events[:3]], [
                    ("reviewer", "inspection.reviewed"), ("operator", "batch.started"), ("reviewer", "recipe.published")])
                archive = root / "station.zip"
                backup(folder, archive, [model])
                restored = root / "restored"
                restore(archive, restored)
                with Store(restored).connect() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM station_sessions").fetchone()[0], 0)
                    self.assertEqual(db.execute("SELECT count(*) FROM station_users").fetchone()[0], 3)
                self.assertEqual(client.delete("/api/session", headers=intent).status_code, 204)
                self.assertEqual(client.get("/api/audit").status_code, 401)
