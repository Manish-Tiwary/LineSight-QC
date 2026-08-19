"""Packaged demo release regression tests."""
from contextlib import closing
import errno
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import cv2
from fastapi.testclient import TestClient
import numpy as np

from tools.build_demo_model import build
from station.server import app
from station.station_backup import backup, restore
from station.storage import SCHEMA_MIGRATIONS, Store


class DemoReleaseTests(unittest.TestCase):
    def test_optional_screw_package_requires_matching_model_and_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "model.onnx"
            build(model)
            media = {"clip.mp4": b"test video", "labels.json": b"[]"}
            for name, content in media.items():
                (root / name).write_bytes(content)
            (root / "provenance.json").write_text(json.dumps({
                "modelSha256": sha256(model.read_bytes()).hexdigest(), "threshold": .25}), encoding="utf-8")
            env = {"LINESIGHT_DATA_DIR": str(root / "station"), "LINESIGHT_SCREW_DEMO_DIR": str(root),
                   "MODEL_PATH": str(model), "MODEL_THRESHOLD": ".25", "LINESIGHT_AUTH": "0"}
            with patch.dict("os.environ", env), TestClient(app) as client:
                record = client.get("/health").json()["screw_demo_recipe_id"]
                recipe = next(r for r in client.get("/api/recipes").json() if r["id"] == record)
                self.assertEqual(recipe["threshold"], .25)
                for name, content in media.items():
                    self.assertEqual(client.get(f"/api/demo/screws/{name}").content, content)
            with patch.dict("os.environ", {**env, "MODEL_THRESHOLD": ".5"}), TestClient(app) as client:
                self.assertNotIn("screw_demo_recipe_id", client.get("/health").json())
                self.assertEqual(client.get("/api/demo/screws/clip.mp4").status_code, 404)

    def test_migrates_legacy_database_without_replacing_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with closing(sqlite3.connect(root / "station.sqlite3")) as legacy, legacy:
                legacy.executescript(SCHEMA_MIGRATIONS[0])
                legacy.execute("INSERT INTO recipes(product,version,settings) VALUES ('Existing',1,'{}')")
            store = Store(root)
            with store.connect() as db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], len(SCHEMA_MIGRATIONS))
                self.assertEqual(db.execute("SELECT product FROM recipes").fetchone()[0], "Existing")
                self.assertEqual(db.execute("SELECT count(*) FROM reviews").fetchone()[0], 0)

    def test_seed_inspect_recover_and_report_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "panel-reference.onnx"
            build(model_path)
            env = {"LINESIGHT_DATA_DIR": str(root / "station"), "MODEL_PATH": str(model_path), "MODEL_THRESHOLD": ""}
            with patch("station.server.DEMO_MODEL", model_path), patch.dict("os.environ", env):
                with TestClient(app) as client:
                    seed = client.get("/health").json()["demo_recipe_id"]
                    batch = client.post("/api/batches", json={
                        "number":"DEMO-TEST", "recipe_id":seed, "operator":"Demo operator"}).json()
                    capture = uuid4()
                    query = f"/inspect?batch_id={batch['id']}&capture_id={capture}&source=camera&physical_part_id=%20SCREW-001%20"
                    failure = client.post(query, files={"image": b"invalid"})
                    self.assertEqual(failure.status_code, 422)
                    y, x = np.mgrid[:160, :256]
                    normal = (142 + 29*np.cos(x/256*3.5-.6) + 11*np.sin(y/38)).astype(np.uint8)
                    normal_png = cv2.imencode(".png", normal)[1].tobytes()
                    with patch.object(Store, "persist", side_effect=OSError(errno.ENOSPC, "full")):
                        full = client.post(query, files={"image": normal_png})
                    self.assertEqual(full.status_code, 507)
                    self.assertIsNone(client.get("/api/diagnostics").json()["last_saved_inspection"])
                    result = client.post(query, files={"image":normal_png}).json()
                    self.assertFalse(result["reject"])
                    self.assertEqual(result["physical_part_id"], "SCREW-001")
                    duplicate = client.post(query, files={"image":normal_png}).json()
                    self.assertEqual(duplicate["inspection_id"], result["inspection_id"])
                    for collision in (query.replace(str(capture), str(uuid4())), query.replace("SCREW-001", "SCREW-002")):
                        self.assertEqual(client.post(collision, files={"image": normal_png}).status_code, 409)
                    self.assertEqual(client.post(query.replace("source=camera", "source=replay"),
                                                 files={"image": normal_png}).status_code, 422)
                    timing_url = f"/api/inspections/{result['inspection_id']}/camera-timing"
                    self.assertEqual(client.post(timing_url, json={"snapshot_to_result_ms": 0}).status_code, 422)
                    self.assertEqual(client.post(timing_url, json={"snapshot_to_result_ms": 22.5}).json(),
                                     {"snapshot_to_result_ms": 22.5})
                    self.assertEqual(client.post(timing_url, json={"snapshot_to_result_ms": 10}).json(),
                                     {"snapshot_to_result_ms": 22.5})
                    normal[60:67, 60:150] = 255
                    defect_png = cv2.imencode(".png", normal)[1].tobytes()
                    reject = client.post(f"/inspect?batch_id={batch['id']}&capture_id={uuid4()}&source=video&video_time=1.25",
                                         files={"image":defect_png}).json()
                    self.assertTrue(reject["reject"])
                    non_camera = f"/api/inspections/{reject['inspection_id']}/camera-timing"
                    self.assertEqual(client.post(non_camera, json={"snapshot_to_result_ms": 15}).status_code, 422)
                    review = client.post(f"/api/inspections/{reject['inspection_id']}/reviews", json={
                        "reviewer":"Demo reviewer", "disposition":"false_rejection"})
                    self.assertEqual(review.status_code, 201)
                    self.assertTrue(client.post(f"/api/batches/{batch['id']}/finish").json()["finished"])
                with TestClient(app) as client:
                    self.assertEqual(client.get("/health").json()["demo_recipe_id"], seed)
                    self.assertEqual(len(client.get("/api/recipes").json()), 1)
                    report = client.get(f"/api/batches/{batch['id']}/report").json()
                    self.assertEqual(report["counts"]["inspected"], 2)
                    self.assertEqual(report["counts"]["automated_rejects"], 1)
                    self.assertEqual(report["counts"]["false_rejections"], 1)
                    self.assertEqual(report["camera_timing"], {"camera_captures": 1, "measured": 1, "p95_ms": 22.5})
                    export = client.get(f"/api/batches/{batch['id']}/report.csv")
                    self.assertIn("false_rejection", export.text)
                    self.assertIn("camera_snapshot_to_result_ms", export.text)
                    self.assertIn("physical_part_id", export.text)
                    self.assertIn("SCREW-001", export.text)
                    self.assertIn(",22.5", export.text)
                    original = client.get(f"/api/inspections/{reject['inspection_id']}/original")
                    self.assertEqual(original.content, defect_png)
                    saved_video = client.get(f"/api/inspections/{reject['inspection_id']}").json()
                    self.assertEqual(saved_video["source"], "video")
                    self.assertEqual(saved_video["video_time"], 1.25)
                    diagnostics = client.get("/api/diagnostics").json()
                    self.assertTrue(diagnostics["database_ready"])
                    self.assertTrue(diagnostics["model"]["ready"])
                    self.assertGreater(diagnostics["storage"]["total_bytes"], 0)
                    self.assertEqual(diagnostics["last_saved_inspection"]["id"], reject["inspection_id"])
                    draft = {**report["batch"]["recipe"], "threshold": 2}
                    preview_url = f"/api/batches/{batch['id']}/recipe-preview"
                    preview = client.post(preview_url, json=draft)
                    self.assertEqual(preview.status_code, 200)
                    self.assertEqual(preview.json(), {
                        "evaluated": 2, "unavailable": 0, "truncated": False,
                        "changes": [{"inspection_id": reject["inspection_id"], "original_reject": True,
                                     "candidate_reject": False, "pixels": 0,
                                     "review_disposition": "false_rejection", "review_defect": None}],
                    })
                    self.assertEqual(client.get(f"/api/batches/{batch['id']}/report").json(), report)
                    self.assertEqual(len(client.get("/api/recipes").json()), 1)
                    self.assertEqual(client.post(preview_url, json={**draft, "product": "Other"}).status_code, 422)
                    def filtered(**params):
                        response = client.get("/api/inspections", params=params)
                        self.assertEqual(response.status_code, 200)
                        return [item["id"] for item in response.json()["items"]]
                    product = draft["product"]
                    self.assertEqual(filtered(product=product, review_status="reviewed"), [reject["inspection_id"]])
                    self.assertEqual(filtered(product=product, review_status="unreviewed"), [result["inspection_id"]])
                    self.assertEqual(filtered(physical_part_id="SCREW-001"), [result["inspection_id"]])
                    self.assertEqual(filtered(physical_part_id="SCREW-002"), [])
                    qc_url = f"/api/batches/{batch['id']}/manual-qc"
                    qc_log = b"physical_part_id,manual_decision,defect\nSCREW-001,reject,Scratch\nSCREW-002,reject,Thread damage\n"
                    qc = client.post(qc_url, files={"log": ("manual.csv", qc_log)})
                    self.assertEqual(qc.status_code, 200)
                    self.assertEqual(qc.json()["non_camera_captures"], 1)
                    self.assertEqual(qc.json()["counts"], {
                        "manual": 2, "matched": 1, "agreement": 0, "false_reject": 0, "missed_defect": 1,
                        "no_capture": 1, "defective_no_capture": 1, "no_manual_verdict": 0, "unidentified_capture": 0,
                    })
                    self.assertEqual(qc.json()["rows"][0]["inspection_id"], result["inspection_id"])
                    self.assertEqual(qc.json()["rows"][0]["snapshot_to_result_ms"], 22.5)
                    self.assertEqual(qc.json()["log_sha256"], sha256(qc_log).hexdigest())
                    repeated = qc_log + b" SCREW-001,accept,\n"
                    self.assertEqual(client.post(qc_url, files={"log": ("repeat.csv", repeated)}).status_code, 422)
                    self.assertEqual(client.get(f"/api/batches/{batch['id']}/report").json(), report)
                    self.assertEqual(filtered(product="Other", review_status="reviewed"), [])
                    self.assertEqual(filtered(product=product, review_status="reviewed", decision="accept"), [])
                    archive = root / "station.zip"
                    manifest = backup(root / "station", archive, [model_path])
                    self.assertEqual(manifest["missingModelVersions"], [])
                    with self.assertRaises(FileExistsError):
                        backup(root / "station", archive)
                restored = root / "restored"
                self.assertEqual(restore(archive, restored), manifest)
                self.assertEqual(next((restored / "checkpoints").glob("*.onnx")).read_bytes(), model_path.read_bytes())
                with self.assertRaises(FileExistsError):
                    restore(archive, restored)
                with patch.dict("os.environ", {"LINESIGHT_DATA_DIR": str(restored)}), TestClient(app) as client:
                    self.assertEqual(client.get(f"/api/batches/{batch['id']}/report").json(), report)
                    self.assertEqual(client.get(f"/api/batches/{batch['id']}/report.csv").content, export.content)
                    detail = f"/api/inspections/{reject['inspection_id']}"
                    self.assertEqual(client.get(detail).json(), saved_video)
                    self.assertEqual(client.get(detail + "/original").content, defect_png)
                    self.assertTrue(client.get(detail + "/mask").content.startswith(b"\x89PNG"))

    def test_restore_rejects_unexpected_paths_and_corrupt_members(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Store(root / "station")
            valid = root / "valid.zip"
            manifest = backup(root / "station", valid)
            malformed = root / "malformed.zip"
            with ZipFile(malformed, "w") as archive:
                archive.writestr("backup.json", json.dumps({**manifest, "files": {**manifest["files"], "../escape": "x"}}))
                archive.writestr("station.sqlite3", b"wrong bytes")
                archive.writestr("../escape", "x")
            with self.assertRaisesRegex(ValueError, "archive paths"):
                restore(malformed, root / "target")
            corrupt = root / "corrupt.zip"
            with ZipFile(corrupt, "w") as archive:
                archive.writestr("backup.json", json.dumps(manifest))
                archive.writestr("station.sqlite3", b"wrong bytes")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                restore(corrupt, root / "target")
            self.assertFalse((root / "target").exists())


if __name__ == "__main__":
    unittest.main()
