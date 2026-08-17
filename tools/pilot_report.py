"""Aggregate labeled conveyor replay comparisons against a pilot protocol."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re


RATE_TARGETS = (
    "missed_capture_rate", "duplicate_capture_rate", "unexpected_capture_rate",
    "false_reject_rate", "defects_without_rejection_rate",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_protocol(protocol, rate_targets=RATE_TARGETS):
    if protocol["source"] not in {"recorded", "simulated"} or not protocol["conditions"].strip():
        raise ValueError("Supply the footage source and describe the capture conditions.")
    for key in ("minimum_good_parts", "minimum_defective_parts"):
        if type(protocol[key]) is not int or protocol[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in rate_targets:
        value = protocol["limits"][key]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be between zero and one.")


def rate(count, total):
    return {"count": count, "total": total, "rate": count / total if total else None}


def check_targets(protocol, metrics, counts):
    checks = {}
    for key, metric in metrics.items():
        limit = protocol["limits"][key]
        value = metric["rate"]
        status = "insufficient" if value is None else "pass" if value <= limit else "fail"
        checks[key] = {"limit": limit, "status": status}
    for kind in ("good", "defective"):
        key = f"minimum_{kind}_parts"
        checks[key] = {"minimum": protocol[key], "observed": counts[kind],
                       "status": "pass" if counts[kind] >= protocol[key] else "insufficient"}
    return checks


def overall_result(checks):
    statuses = {check["status"] for check in checks.values()}
    return "fail" if "fail" in statuses else "insufficient" if "insufficient" in statuses else "pass"


def p95(samples):
    return sorted(samples)[math.ceil(.95 * len(samples)) - 1] if samples else None


def captures(observations, seen):
    saved = []
    for item in observations:
        inspection = item["inspectionId"]
        if inspection is None:
            continue
        if not re.fullmatch(r"[a-f0-9]{32}", inspection) or inspection in seen:
            raise ValueError(f"Invalid or repeated saved inspection ID: {inspection}")
        if item["decision"] not in {"accept", "reject"}:
            raise ValueError(f"Invalid decision for inspection {inspection}.")
        seen.add(inspection)
        saved.append(item)
    return saved


def scorecard(protocol, comparisons):
    check_protocol(protocol)
    seen_clips, seen_parts, seen_inspections = set(), set(), set()
    recipe = comparisons[0].get("recipe") if comparisons else None
    if not comparisons:
        raise ValueError("Provide at least one replay comparison.")
    counts = dict(good=0, defective=0, captured_good=0, captured=0, missed=0,
                  duplicate=0, unexpected=0, false_reject=0, missed_defect=0, defective_uncaptured=0)
    breakdown = defaultdict(lambda: dict(parts=0, rejected=0, accepted=0, uncaptured=0))
    inference, issues, clips = [], [], []
    for comparison in comparisons:
        checksum = comparison["videoSha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", checksum) or checksum in seen_clips:
            raise ValueError("Each comparison must have a distinct clip checksum.")
        if comparison.get("recipe") != recipe:
            raise ValueError("Combine only comparisons using the same recipe snapshot.")
        if not comparison["rows"]:
            raise ValueError("Each comparison must contain expected parts.")
        seen_clips.add(checksum)
        clip = {key: comparison[key] for key in ("video", "videoSha256", "batch")}
        clips.append(clip)
        for row in comparison["rows"]:
            part = row["id"]
            if not isinstance(part, str) or not part.strip() or part in seen_parts:
                raise ValueError(f"Part IDs must be nonempty and unique across clips: {part}")
            if row["expected"] not in {"accept", "reject"}:
                raise ValueError(f"Invalid expected decision for part {part}.")
            seen_parts.add(part)
            saved = captures(row["observations"], seen_inspections)
            primary = saved[0] if saved else None
            if row["primary"] != primary:
                raise ValueError(f"Saved observations and primary capture disagree for {part}.")
            defective = row["expected"] == "reject"
            counts["defective" if defective else "good"] += 1
            counts["captured"] += bool(primary)
            counts["captured_good"] += bool(primary) and not defective
            counts["missed"] += primary is None
            counts["duplicate"] += max(0, len(saved) - 1)
            decision = primary["decision"] if primary else "uncaptured"
            counts["false_reject"] += not defective and decision == "reject"
            counts["missed_defect"] += defective and decision == "accept"
            counts["defective_uncaptured"] += defective and primary is None
            if defective:
                label = row.get("defect", "Unspecified")
                breakdown[label]["parts"] += 1
                breakdown[label][{"reject": "rejected", "accept": "accepted", "uncaptured": "uncaptured"}[decision]] += 1
            latency = primary.get("inferenceMs") if primary else None
            if type(latency) in (int, float) and math.isfinite(latency) and latency >= 0:
                inference.append(latency)
            if not primary or decision != row["expected"] or len(saved) > 1:
                issues.append({**clip, "part": part, "expected": row["expected"], "actual": decision,
                               "captures": [item["inspectionId"] for item in saved]})
        for item in captures(comparison["unexpected"], seen_inspections):
            counts["unexpected"] += 1
            issues.append({**clip, "issue": "Unexpected capture", "capture": item["inspectionId"]})

    parts = counts["good"] + counts["defective"]
    metrics = {
        "missed_capture_rate": rate(counts["missed"], parts),
        "duplicate_capture_rate": rate(counts["duplicate"], parts),
        "unexpected_capture_rate": rate(counts["unexpected"], parts),
        "false_reject_rate": rate(counts["false_reject"], counts["captured_good"]),
        "defects_without_rejection_rate": rate(counts["missed_defect"] + counts["defective_uncaptured"], counts["defective"]),
    }
    checks = check_targets(protocol, metrics, counts)
    if protocol["source"] == "recorded":
        checks["recipe_snapshot"] = {"status": "pass" if recipe else "insufficient"}
    return {"result": overall_result(checks), "protocol": protocol, "recipe": recipe, "clips": clips, "counts": counts,
            "metrics": metrics, "checks": checks, "defects": dict(breakdown),
            "inference": {"samples": len(inference), "p95_ms": p95(inference)}, "issues": issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("comparisons", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = scorecard(read_json(args.protocol), [read_json(path) for path in args.comparisons])
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Could not build pilot report: {error}\n")
    print(f"Replay targets {report['result']}. Scorecard saved to {args.output}.")


if __name__ == "__main__":
    main()
