import unittest

from tools.pilot_report import scorecard


class PilotReportTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {
            "source": "simulated", "conditions": "Test fixture", "minimum_good_parts": 1,
            "minimum_defective_parts": 2,
            "limits": {metric: 0 for metric in ("missed_capture_rate", "duplicate_capture_rate", "unexpected_capture_rate",
                                                "false_reject_rate", "defects_without_rejection_rate")},
        }
        accepted = {"inspectionId": "a" * 32, "decision": "accept", "inferenceMs": 4}
        missed = {"inspectionId": "b" * 32, "decision": "accept", "inferenceMs": 8}
        duplicate = {"inspectionId": "c" * 32, "decision": "reject"}
        self.comparison = {"batch": 1, "video": "clip.mp4", "videoSha256": "d" * 64, "counts": {"missedDefects": 0},
                           "recipe": {"model_version": "abc"}, "unexpected": [{"inspectionId": "e" * 32, "decision": "reject"}],
                           "rows": [
            {"id": "normal", "expected": "accept", "primary": accepted, "observations": [accepted]},
            {"id": "scratch", "expected": "reject", "defect": "scratch", "primary": missed, "observations": [missed, duplicate]},
            {"id": "no-frame", "expected": "reject", "defect": "scratch", "primary": None, "observations": []},
        ]}

    def test_distinguishes_model_miss_from_capture_failure(self):
        report = scorecard(self.protocol, [self.comparison])
        self.assertEqual(report["result"], "fail")
        self.assertEqual(report["counts"]["missed_defect"], 1)
        self.assertEqual(report["counts"]["defective_uncaptured"], 1)
        self.assertEqual(report["metrics"]["defects_without_rejection_rate"], {"count": 2, "total": 2, "rate": 1})
        self.assertEqual(report["counts"]["duplicate"], 1)
        self.assertEqual(report["counts"]["unexpected"], 1)
        self.assertEqual(report["defects"]["scratch"], {"parts": 2, "rejected": 0, "accepted": 1, "uncaptured": 1})
        self.assertEqual(report["inference"], {"samples": 2, "p95_ms": 8})

    def test_rejects_duplicate_clips_and_mixed_recipes(self):
        with self.assertRaisesRegex(ValueError, "distinct clip"):
            scorecard(self.protocol, [self.comparison, self.comparison])
        different = {**self.comparison, "videoSha256": "f" * 64, "recipe": {"model_version": "different"}}
        with self.assertRaisesRegex(ValueError, "same recipe"):
            scorecard(self.protocol, [self.comparison, different])
