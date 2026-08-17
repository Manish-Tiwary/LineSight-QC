import unittest

from tools.camera_pilot_report import camera_scorecard


class CameraPilotReportTests(unittest.TestCase):
    def setUp(self):
        self.protocol = dict(source="simulated", conditions="Fixture", minimum_good_parts=1, minimum_defective_parts=1,
                             limits=dict(missed_capture_rate=0, unreconciled_capture_rate=0, false_reject_rate=0,
                                         defects_without_rejection_rate=0), timing=dict(minimum_coverage=1, max_p95_ms=100))

    def batch(self, number, rows):
        return dict(batch_id=number, batch_number=f"B-{number}", batch_finished="2026-12-19T00:00:00Z",
                    log_sha256=str(number) * 64, recipe={"model_version": "fixture", "threshold": .5}, rows=rows)

    def test_combines_distinct_finished_batches_and_checks_timing(self):
        good = dict(physical_part_id="A", inspection_id="a" * 32, manual_decision="accept", automated_decision="accept",
                    snapshot_to_result_ms=20, status="agreement", review_disposition="acceptable")
        defective = dict(physical_part_id="B", inspection_id="b" * 32, manual_decision="reject", automated_decision="reject",
                         snapshot_to_result_ms=90, status="agreement", defect="scratch", review_disposition=None)
        batches = [self.batch(1, [good]), self.batch(2, [defective])]
        result = camera_scorecard(self.protocol, batches)
        self.assertEqual(result["result"], "pass")
        self.assertEqual(result["camera_timing"]["p95_ms"], 90)
        self.assertEqual(result["review_rate"]["rate"], .5)
        defective["snapshot_to_result_ms"] = None
        self.assertEqual(camera_scorecard(self.protocol, batches)["result"], "insufficient")
        defective["snapshot_to_result_ms"] = 101
        self.assertEqual(camera_scorecard(self.protocol, batches)["checks"]["snapshot_to_result_p95"]["status"], "fail")
        defective["physical_part_id"] = "A"
        with self.assertRaisesRegex(ValueError, "unique across batches"):
            camera_scorecard(self.protocol, batches)

    def test_uncaptured_defects_and_unidentified_captures_fail_separately(self):
        rows = [dict(physical_part_id="A", manual_decision="reject", status="no_capture", defect="scratch"),
                dict(inspection_id="a" * 32, automated_decision="accept", status="unidentified_capture")]
        result = camera_scorecard(self.protocol, [self.batch(1, rows)])
        self.assertEqual(result["result"], "fail")
        self.assertEqual(result["counts"]["defective_no_capture"], 1)
        self.assertEqual(result["counts"]["missed_defect"], 0)
        self.assertEqual(result["metrics"]["unreconciled_capture_rate"]["rate"], 1)
        self.assertEqual(result["defects"]["scratch"]["uncaptured"], 1)
