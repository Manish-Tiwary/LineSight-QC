"""Read published offline evaluation reports from station data."""
import json
import re
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from station.station_auth import require_account

router = APIRouter(prefix="/api/evaluations", dependencies=[Depends(require_account)])
PREVIEW = re.compile(r"model-\d+-(?:missed_defect|false_reject|low_overlap)-\d+-(?:image|truth|prediction)\.png")


def root(request):
    return request.app.state.store.folder / "evaluations"


def report_path(request, run_id):
    path = root(request) / run_id.hex / "report.json"
    if not path.is_file():
        raise HTTPException(404, "Evaluation run not found.")
    return path


@router.get("")
def evaluations(request: Request):
    runs = []
    for path in root(request).glob("*/report.json"):
        try:
            UUID(hex=path.parent.name)
            report = json.loads(path.read_text(encoding="utf-8"))
            runs.append({key: report[key] for key in ("id", "dataset", "category", "created", "split_id")})
        except (ValueError, OSError, KeyError):
            continue
    return sorted(runs, key=lambda run: run["created"], reverse=True)


@router.get("/{run_id}")
def evaluation(run_id: UUID, request: Request):
    return FileResponse(report_path(request, run_id), media_type="application/json")


@router.get("/{run_id}/manifest")
def manifest(run_id: UUID, request: Request):
    path = report_path(request, run_id).with_name("manifest.json")
    if not path.is_file():
        raise HTTPException(404, "Dataset manifest not found.")
    return FileResponse(path, media_type="application/json", filename="manifest.json")


@router.get("/{run_id}/images/{name}")
def image(run_id: UUID, name: str, request: Request):
    path = report_path(request, run_id).parent / name
    if not PREVIEW.fullmatch(name) or not path.is_file():
        raise HTTPException(404, "Evaluation image not found.")
    return FileResponse(path, media_type="image/png")
