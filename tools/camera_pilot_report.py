"""Check manual QC comparison exports against a camera-pilot protocol."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

from tools.pilot_report import check_protocol, check_targets, overall_result, p95, rate, read_json

RATE_TARGETS = ("missed_capture_rate", "unreconciled_capture_rate", "false_reject_rate", "defects_without_rejection_rate")
DECISIONS = {"accept", "reject"}
RECIPE_FIELDS = {"product", "model_version", "model_name", "threshold", "result_type", "view", "version",
                 "minimum_area", "region"}


def camera_scorecard(protocol, comparisons):
    check_protocol(protocol, RATE_TARGETS)
    timing = protocol["timing"]
    minimum_coverage, latency_limit = timing["minimum_coverage"], timing["max_p95_ms"]
    if (type(minimum_coverage) not in (int, float) or not 0 < minimum_coverage <= 1 or
            type(latency_limit) not in (int, float) or not math.isfinite(latency_limit) or latency_limit <= 0):
        raise ValueError("Set minimum timing coverage above zero and a positive finite p95 limit.")
    if not comparisons or not comparisons[0].get("recipe", {}).get("model_version"):
        raise ValueError("Provide manual QC comparisons with a model version and recipe snapshot.")
    recipe = comparisons[0]["recipe"]
    locked = "frozen_recipe" in protocol
    if locked:
        frozen = protocol["frozen_recipe"]
        if not isinstance(frozen, dict) or not RECIPE_FIELDS <= frozen.keys():
            raise ValueError("Copy the complete frozen recipe snapshot from the station batch.")
        if (type(frozen["threshold"]) not in (int, float) or not math.isfinite(frozen["threshold"])
                or type(frozen["version"]) is not int or frozen["version"] < 1):
            raise ValueError("The frozen recipe needs a finite threshold and a positive version.")
        if (protocol["source"] != "recorded" or frozen["result_type"] != "classification"
                or frozen["view"] not in ("head", "thread")):
            raise ValueError("A frozen screw pilot requires recorded camera data and a head or thread classifier recipe.")
        if recipe != frozen:
            raise ValueError("The batch recipe does not match the protocol's frozen recipe snapshot.")
    seen_batches, seen_logs, seen_parts, seen_inspections = set(), set(), set(), set()
    counts = dict(good=0, defective=0, matched=0, agreement=0, captured_good=0, camera_captures=0, no_capture=0,
                  defective_no_capture=0, false_reject=0, missed_defect=0, no_manual_verdict=0,
                  unidentified_capture=0, reviewed=0, review_status_known=0)
    defects = defaultdict(lambda: dict(parts=0, rejected=0, accepted=0, uncaptured=0))
    batches, issues, latencies = [], [], []

    for comparison in comparisons:
        if comparison["recipe"] != recipe:
            raise ValueError("Combine only batches using the same recipe snapshot.")
        if locked and (type(comparison.get("non_camera_captures")) is not int or comparison["non_camera_captures"] != 0):
            raise ValueError("Export a current manual QC comparison from a camera-only batch.")
        batch_id, checksum = comparison["batch_id"], comparison["log_sha256"]
        if type(batch_id) is not int or batch_id <= 0 or batch_id in seen_batches:
            raise ValueError("Provide one comparison per batch from the same station.")
        if not re.fullmatch(r"[a-f0-9]{64}", checksum) or checksum in seen_logs:
            raise ValueError("Provide a distinct manual QC log for each batch.")
        seen_batches.add(batch_id)
        seen_logs.add(checksum)
        batch = {"batch_id": batch_id, "batch_number": comparison["batch_number"], "log_sha256": checksum,
                 "finished": comparison.get("batch_finished")}
        batches.append(batch)
        for row in comparison["rows"]:
            part, inspection = row.get("physical_part_id"), row.get("inspection_id")
            manual, automated = row.get("manual_decision"), row.get("automated_decision")
            if part is not None:
                if not isinstance(part, str) or not part.strip() or part in seen_parts:
                    raise ValueError(f"Part IDs must be nonempty and unique across batches: {part}")
                seen_parts.add(part)
            if inspection is not None:
                if not re.fullmatch(r"[a-f0-9]{32}", inspection) or inspection in seen_inspections or automated not in DECISIONS:
                    raise ValueError(f"Invalid or repeated saved inspection: {inspection}")
                seen_inspections.add(inspection)
                counts["camera_captures"] += 1
                counts["review_status_known"] += "review_disposition" in row
                counts["reviewed"] += bool(row.get("review_disposition"))
                latency = row.get("snapshot_to_result_ms")
                if latency is not None:
                    if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
                        raise ValueError(f"Invalid camera timing for inspection {inspection}.")
                    latencies.append(latency)
            elif automated is not None:
                raise ValueError("An automated decision must have a saved inspection ID.")

            if manual is None and inspection:
                status = "no_manual_verdict" if part else "unidentified_capture"
            else:
                if not part or manual not in DECISIONS:
                    raise ValueError("A manual verdict must have a part ID and an accept or reject decision.")
                defective = manual == "reject"
                counts["defective" if defective else "good"] += 1
                counts["matched"] += bool(inspection)
                counts["captured_good"] += bool(inspection) and not defective
                counts["defective_no_capture"] += defective and not inspection
                if defective:
                    group = defects[row.get("defect") or "Unspecified"]
                    group["parts"] += 1
                    group[{"accept": "accepted", "reject": "rejected"}.get(automated, "uncaptured")] += 1
                if not inspection:
                    status = "no_capture"
                elif manual == automated:
                    status = "agreement"
                else:
                    status = "missed_defect" if defective else "false_reject"
            if row["status"] != status:
                raise ValueError(f"Comparison status does not match the decisions for {part or inspection}.")
            counts[status] += 1
            if status != "agreement":
                issues.append({**row, "batch_id": batch_id})

    parts = counts["good"] + counts["defective"]
    total_captures = counts["camera_captures"]
    metrics = {
        "missed_capture_rate": rate(counts["no_capture"], parts),
        "unreconciled_capture_rate": rate(counts["no_manual_verdict"] + counts["unidentified_capture"], total_captures),
        "false_reject_rate": rate(counts["false_reject"], counts["captured_good"]),
        "defects_without_rejection_rate": rate(counts["missed_defect"] + counts["defective_no_capture"], counts["defective"]),
    }
    checks = check_targets(protocol, metrics, counts)
    coverage = rate(len(latencies), total_captures)
    peak = p95(latencies)
    checks["finished_batches"] = {"status": "pass" if all(batch["finished"] for batch in batches) else "insufficient"}
    checks["timing_coverage"] = {"minimum": minimum_coverage,
                                 "status": "pass" if (coverage["rate"] or 0) >= minimum_coverage else "insufficient"}
    checks["snapshot_to_result_p95"] = {"limit_ms": latency_limit, "status":
                                        "insufficient" if peak is None else "pass" if peak <= latency_limit else "fail"}
    return {"result": overall_result(checks), "protocol": protocol, "recipe": recipe, "batches": batches,
            "counts": counts, "metrics": metrics, "checks": checks, "defects": dict(defects), "issues": issues,
            "camera_timing": {"coverage": coverage, "p95_ms": peak},
            "review_rate": rate(counts["reviewed"], counts["review_status_known"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("comparisons", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = camera_scorecard(read_json(args.protocol), [read_json(path) for path in args.comparisons])
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Could not build camera pilot scorecard: {error}\n")
    print(f"Camera pilot targets {report['result']}. Scorecard saved to {args.output}.")


if __name__ == "__main__":
    main()
