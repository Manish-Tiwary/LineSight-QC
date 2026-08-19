"""Append-only defect reviews, queue selection, and batch reporting."""
import csv
from hashlib import sha256
import io
from math import ceil
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from station.storage import inspection_view
from station.station_auth import audit, require_account, require_role

router = APIRouter(prefix="/api", dependencies=[Depends(require_account)])
MAX_MANUAL_LOG = 1024 * 1024
DISPOSITIONS = {
    True: {"confirmed_defect", "false_rejection"},
    False: {"missed_defect", "acceptable"},
}
QUEUE = """
WITH numbered AS (
    SELECT i.*, b.number,
           ROW_NUMBER() OVER (PARTITION BY i.batch_id, i.reject ORDER BY i.created, i.rowid) AS sample_number,
           r.disposition AS review_disposition, r.defect_label AS review_defect,
           r.reviewer, r.notes, r.created AS reviewed_utc, t.snapshot_to_result_ms
    FROM inspections i JOIN batches b ON i.batch_id=b.id
    LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE inspection_id=i.id)
    LEFT JOIN camera_timings t ON t.inspection_id=i.id
    WHERE (? IS NULL OR i.batch_id=?)
), candidates AS (
    SELECT *,
           ABS(json_extract(metadata, '$.score') / json_extract(metadata, '$.threshold') - 1) <= 0.1 AS borderline,
           NOT reject AND (sample_number - 1) % 5 = 0 AS sampled
    FROM numbered
)
"""


class ReviewInput(BaseModel):
    reviewer: str = Field(min_length=1, max_length=80, pattern=r"\S")
    disposition: Literal["confirmed_defect", "false_rejection", "missed_defect", "acceptable"]
    defect_label: Literal["Scratch", "Crack", "Dent", "Inclusion", "Other"] | None = None
    notes: str = Field(default="", max_length=2000)


@router.post("/inspections/{inspection_id}/reviews", status_code=201)
def review(inspection_id: UUID, data: ReviewInput, request: Request):
    actor = require_role(request, "reviewer")
    with request.app.state.store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT reject FROM inspections WHERE id=?", (inspection_id.hex,)).fetchone()
        if row is None:
            raise HTTPException(404, "Inspection not found.")
        if data.disposition not in DISPOSITIONS[bool(row["reject"])]:
            raise HTTPException(422, "Disposition does not match the automated decision.")
        requires_label = data.disposition in {"confirmed_defect", "missed_defect"}
        if bool(data.defect_label) != requires_label:
            raise HTTPException(422, "Select a defect type only when reporting a defect.")
        inserted = conn.execute(
            "INSERT INTO reviews(inspection_id,reviewer,disposition,defect_label,notes) VALUES (?,?,?,?,?)",
            (inspection_id.hex, actor["username"] if actor else data.reviewer.strip(),
             data.disposition, data.defect_label, data.notes.strip()))
        audit(conn, actor, "inspection.reviewed", inspection_id.hex)
        return dict(conn.execute("SELECT * FROM reviews WHERE id=?", (inserted.lastrowid,)).fetchone())


@router.get("/review-queue")
def queue(request: Request, batch_id: int | None = None,
          group: Literal["priority", "samples", "all"] = "priority",
          status: Literal["pending", "reviewed", "all"] = "pending",
          offset: int = Query(0, ge=0)):
    with request.app.state.store.connect() as conn:
        rows = conn.execute(QUEUE + """
            SELECT * FROM candidates
            WHERE ((? = 'priority' AND (reject OR borderline)) OR
                   (? = 'samples' AND sampled) OR
                   (? = 'all' AND (reject OR borderline OR sampled)))
              AND (? = 'all' OR (? = 'pending' AND review_disposition IS NULL)
                              OR (? = 'reviewed' AND review_disposition IS NOT NULL))
            ORDER BY reject DESC, borderline DESC, created DESC, id DESC LIMIT 51 OFFSET ?
        """, (batch_id, batch_id, group, group, group, status, status, status, offset)).fetchall()
        return {"items": [{**inspection_view(row), "borderline": bool(row["borderline"]), "sampled": bool(row["sampled"])}
                          for row in rows[:50]], "has_more": len(rows) > 50}


def report_data(request, batch_id):
    store = request.app.state.store
    with store.connect() as conn:
        conn.execute("BEGIN")
        batch = store.batch(conn, batch_id)
        rows = conn.execute(QUEUE + "SELECT * FROM candidates ORDER BY created, id", (batch_id, batch_id)).fetchall()
    return batch, rows


@router.get("/batches/{batch_id}/report")
def report(batch_id: int, request: Request):
    batch, rows = report_data(request, batch_id)
    counts = dict(inspected=len(rows), automated_accepts=0, automated_rejects=0, confirmed_defects=0,
                  false_rejections=0, missed_defects=0, acceptable_parts=0, outstanding_reviews=0)
    buckets = {}
    dispositions = {"confirmed_defect": "confirmed_defects", "false_rejection": "false_rejections",
                    "missed_defect": "missed_defects", "acceptable": "acceptable_parts"}
    for row in rows:
        counts["automated_rejects" if row["reject"] else "automated_accepts"] += 1
        review = row["review_disposition"]
        if review:
            counts[dispositions[review]] += 1
        elif row["reject"] or row["borderline"] or row["sampled"]:
            counts["outstanding_reviews"] += 1
        bucket = review or ("pending_reject" if row["reject"] else "automated_accept")
        buckets.setdefault(bucket, row)
    sample_order = ["confirmed_defect", "false_rejection", "missed_defect", "pending_reject", "acceptable", "automated_accept"]
    timings = sorted(row["snapshot_to_result_ms"] for row in rows if row["snapshot_to_result_ms"] is not None)
    camera_timing = {"camera_captures": sum(row["source"] == "camera" for row in rows), "measured": len(timings),
                     "p95_ms": timings[ceil(.95 * len(timings)) - 1] if timings else None}
    return {"batch": batch, "counts": counts,
            "camera_timing": camera_timing,
            "examples": [inspection_view(buckets[key]) for key in sample_order if key in buckets][:4]}


def spreadsheet_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


@router.get("/batches/{batch_id}/report.csv")
def report_csv(batch_id: int, request: Request):
    batch, rows = report_data(request, batch_id)
    buffer = io.StringIO()
    table = csv.writer(buffer)
    table.writerow(["inspection_id", "batch", "captured_utc", "source", "automated_decision",
                    "score", "threshold", "model_version", "review_disposition", "defect_type", "review_status", "reviewer", "reviewed_utc", "review_notes", "video_time_seconds", "camera_snapshot_to_result_ms", "physical_part_id"])
    for row in rows:
        item = inspection_view(row)
        status = "reviewed" if row["review_disposition"] else (
            "pending" if row["reject"] or row["borderline"] or row["sampled"] else "optional")
        values = (item["id"], batch["number"], item["created"], item["source"],
                  "REJECT" if item["reject"] else "ACCEPT", item["score"], item["threshold"],
                  item["model_version"], item["review_disposition"], item["review_defect"] or item["defect"], status,
                  row["reviewer"], row["reviewed_utc"], row["notes"], item.get("video_time"), row["snapshot_to_result_ms"],
                  item.get("physical_part_id"))
        table.writerow(map(spreadsheet_cell, values))
    return Response(buffer.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="batch-{batch_id}.csv"'})


def manual_log(data):
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not {"physical_part_id", "manual_decision"} <= set(headers):
            raise ValueError("Use unique CSV columns including physical_part_id and manual_decision.")
        entries = {}
        for row in reader:
            line = reader.line_num
            part = (row["physical_part_id"] or "").strip()
            decision = (row["manual_decision"] or "").strip().lower()
            defect = (row.get("defect") or "").strip()
            if None in row or not part or len(part) > 80 or not part.isprintable():
                raise ValueError(f"Line {line} needs a printable physical part ID of at most 80 characters.")
            if part in entries:
                raise ValueError(f"Line {line} repeats part ID {part}.")
            if decision not in {"accept", "reject"}:
                raise ValueError(f"Line {line} needs a manual decision of accept or reject.")
            if defect and (decision != "reject" or len(defect) > 120 or not defect.isprintable()):
                raise ValueError(f"Line {line} can only name a defect for a manual reject.")
            entries[part] = (decision, defect or None)
    except (UnicodeDecodeError, csv.Error) as error:
        raise ValueError("Choose a valid UTF-8 CSV file.") from error
    if not entries:
        raise ValueError("The manual QC log has no part rows.")
    return entries


@router.post("/batches/{batch_id}/manual-qc")
def compare_manual_qc(batch_id: int, request: Request, log: UploadFile = File(...)):
    require_role(request, "reviewer")
    data = log.file.read(MAX_MANUAL_LOG + 1)
    if len(data) > MAX_MANUAL_LOG:
        raise HTTPException(413, "Choose a manual QC log of 1 MiB or less.")
    try:
        entries = manual_log(data)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error

    batch, inspections = report_data(request, batch_id)
    identified, results = {}, []
    non_camera_captures = 0
    counts = dict(manual=len(entries), matched=0, agreement=0, false_reject=0, missed_defect=0,
                  no_capture=0, defective_no_capture=0, no_manual_verdict=0, unidentified_capture=0)
    for row in inspections:
        if row["source"] != "camera":
            non_camera_captures += 1
            continue
        item = inspection_view(row)
        part = item.get("physical_part_id")
        capture = {"physical_part_id": part, "inspection_id": row["id"],
                   "automated_decision": "reject" if row["reject"] else "accept",
                   "review_disposition": row["review_disposition"],
                   "snapshot_to_result_ms": row["snapshot_to_result_ms"]}
        if part:
            identified[part] = capture
        else:
            counts["unidentified_capture"] += 1
            results.append({**capture, "status": "unidentified_capture"})

    for part, (decision, defect) in entries.items():
        capture = identified.pop(part, None)
        if capture is None:
            status = "no_capture"
            counts["defective_no_capture"] += decision == "reject"
        else:
            counts["matched"] += 1
            actual = capture["automated_decision"]
            status = "agreement" if actual == decision else "missed_defect" if decision == "reject" else "false_reject"
        counts[status] += 1
        results.append({**(capture or {}), "physical_part_id": part, "manual_decision": decision,
                        "defect": defect, "status": status})

    counts["no_manual_verdict"] = len(identified)
    results.extend({**item, "status": "no_manual_verdict"} for item in identified.values())
    return {"batch_id": batch_id, "batch_number": batch["number"], "batch_finished": batch["finished"], "recipe": batch["recipe"],
            "non_camera_captures": non_camera_captures,
            "log_sha256": sha256(data).hexdigest(), "counts": counts, "rows": results}
