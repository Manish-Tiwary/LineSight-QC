"""Regression checks for evaluation splits, scoring, and published reports."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from tools.dataset_manifest import load_manifest
from tools.evaluate import HEIGHT, WIDTH, auroc, calibrate, onnx_maps, run
from station.server import app
from tools.train_patch import export, patches


class EvaluationTests(unittest.TestCase):
    def test_cpu_patch_export_matches_reference_distances(self):
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 256, (HEIGHT, WIDTH), dtype=np.uint8)
        bank = rng.random((5, 9), dtype=np.float32)
        features = patches(frame)
        distances = ((features[:, None] - bank[None]) ** 2).sum(axis=2)
        small = np.sqrt(distances.min(axis=1)).reshape(HEIGHT // 4, WIDTH // 4)
        expected = cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "patch.onnx"
            export(bank, model)
            maps, _, _ = onnx_maps(model, [frame])
        np.testing.assert_allclose(maps[0], expected, atol=2e-6)

    def test_ties_and_validation_only_calibration(self):
        labels = np.array([True, False, True, False])
        self.assertAlmostEqual(auroc(labels, np.array([2., 2., 3., 1.])), .875)
        threshold = calibrate([1., 2., 2., 3.], .25)
        self.assertGreater(threshold, 2)
        self.assertEqual(sum(score >= threshold for score in [1., 2., 2., 3.]), 1)

    def test_manifest_evaluation_and_preview_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            state = folder / "station"
            samples = []
            for index, (split, defect, value) in enumerate([
                ("train", "good", 100), ("validation", "good", 101),
                ("test", "good", 102), ("test", "dent", 103)
            ]):
                image = np.full((160, 256), value, dtype=np.uint8)
                item = {"image": f"{index}.png", "split": split, "defect": defect}
                if defect != "good":
                    mask = np.zeros_like(image)
                    mask[10:25, 10:25] = 255
                    image[mask > 0] = 200
                    item["mask"] = "mask.png"
                    cv2.imwrite(str(folder / item["mask"]), mask)
                cv2.imwrite(str(folder / item["image"]), image)
                samples.append(item)
            path = folder / "manifest.json"
            manifest = {"dataset":"fixture", "category":"surface", "source":"generated",
                        "split_id":"fixture-v1", "samples":samples}
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report_path = run(path, [], state / "evaluations", .05)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(len(report["models"]), 2)
            self.assertEqual(report["models"][0]["auroc"], 1)
            self.assertEqual(report["counts"]["test_defective"], 1)
            for model in report["models"]:
                self.assertEqual(model["defects"], {"dent": {"samples": 1, "misses": model["misses"]}})
            self.assertTrue(report["models"][0]["examples"])
            with patch.dict("os.environ", {"LINESIGHT_DATA_DIR":str(state), "MODEL_PATH":""}), TestClient(app) as client:
                self.assertEqual(client.get("/api/evaluations").json()[0]["id"], report["id"])
                url = "/api/evaluations/" + report["id"]
                self.assertEqual(client.get(url).json()["split_id"], "fixture-v1")
                preview = report["models"][0]["examples"][0]["id"] + "-truth.png"
                self.assertEqual(client.get(url + "/images/" + preview).headers["content-type"], "image/png")
                self.assertEqual(client.get(url + "/images/manifest.json").status_code, 404)
                self.assertEqual(client.get(url + "/manifest").json(), manifest)
            samples[0]["group"] = samples[-1]["group"] = "same physical part"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Capture group spans"):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
