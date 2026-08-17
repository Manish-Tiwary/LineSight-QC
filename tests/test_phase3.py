"""Exercise reviewer decisions and report accounting against existing batches."""
import csv
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from station.server import app


class ReviewTests(unittest.TestCase):
    def test_review_queue_and_report_keep_automated_decisions(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "os.environ", {"LINESIGHT_DATA_DIR": folder, "MODEL_PATH": ""}), TestClient(app) as client:
            store = app.state.store
            recipe = {"product": "Panel", "threshold": .5, "version": 1}
            ids = [uuid4().hex for _ in range(4)]
            with store.connect() as db:
                db.execute("INSERT INTO recipes VALUES (1,'Panel',1,?)", (json.dumps(recipe),))
                db.execute("INSERT INTO batches(id,number,recipe_id,recipe,operator) VALUES (1,'RUN',1,?,'Operator')",
                           (json.dumps(recipe),))
                for iid, rejected, score in zip(ids, (True, False, False, False), (.8, .1, .48, .2)):
                    metadata = {"reject": rejected, "score": score, "threshold": .5, "model_version": "fixture"}
                    defect = "Unclassified anomaly" if rejected else "Within tolerance"
                    db.execute("""INSERT INTO inspections(id,batch_id,capture_id,source,defect,reject,metadata)
                                  VALUES (?,1,?,'upload',?,?,?)""",
                               (iid, iid, defect, rejected, json.dumps(metadata)))

            def queue(group="priority", status="pending"):
                return {item["id"] for item in client.get(
                    f"/api/review-queue?batch_id=1&group={group}&status={status}").json()["items"]}

            self.assertEqual(queue(), {ids[0], ids[2]})
            self.assertEqual(queue("samples"), {ids[1]})
            self.assertEqual(client.get("/api/batches/1/report").json()["counts"]["outstanding_reviews"], 3)
            target = f"/api/inspections/{ids[0]}/reviews"
            self.assertEqual(client.post(target, json={"reviewer": "QC", "disposition": "acceptable"}).status_code, 422)
            self.assertEqual(client.post(target, json={"reviewer": "QC", "disposition": "confirmed_defect"}).status_code, 422)
            reviewer = {"reviewer": "QC", "disposition": "confirmed_defect", "defect_label": "Scratch"}
            self.assertEqual(client.post(target, json=reviewer).status_code, 201)
            correction = {"reviewer": "QC", "disposition": "false_rejection", "notes": "=checked"}
            self.assertEqual(client.post(target, json=correction).status_code, 201)
            self.assertEqual(client.post(f"/api/inspections/{ids[1]}/reviews", json={
                "reviewer": "QC", "disposition": "missed_defect", "defect_label": "Crack"
            }).status_code, 201)
            detail = client.get(f"/api/inspections/{ids[0]}").json()
            self.assertTrue(detail["reject"])
            self.assertEqual([r["disposition"] for r in detail["reviews"]], ["false_rejection", "confirmed_defect"])
            report = client.get("/api/batches/1/report").json()
            self.assertEqual(report["counts"], {
                "inspected":4, "automated_accepts":3, "automated_rejects":1, "confirmed_defects":0,
                "false_rejections":1, "missed_defects":1, "acceptable_parts":0, "outstanding_reviews":1
            })
            self.assertEqual(queue(), {ids[2]})
            self.assertEqual(queue(status="reviewed"), {ids[0]})
            listed = client.get("/api/inspections?defect=Crack").json()["items"]
            self.assertEqual([item["id"] for item in listed], [ids[1]])
            exported = list(csv.DictReader(io.StringIO(client.get("/api/batches/1/report.csv").text)))
            row = next(item for item in exported if item["inspection_id"] == ids[0])
            self.assertEqual(row["automated_decision"], "REJECT")
            self.assertEqual(row["review_disposition"], "false_rejection")
            self.assertEqual(row["review_notes"], "'=checked")


if __name__ == "__main__":
    unittest.main()
