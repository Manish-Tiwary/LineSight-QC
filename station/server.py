"""LineSight QC station and ONNX inspection API."""
import base64
from contextlib import asynccontextmanager
from dataclasses import dataclass
import errno
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from threading import Lock
import time
from typing import Literal
from uuid import UUID

import cv2
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field

from station.evaluation_api import router as evaluation_router
from station.reviews import router as review_router
from station.station_auth import audit, managed, require_account, require_role, router as auth_router
from station.storage import ARTIFACTS, Recipe, create_store, model_matches, router, validate_recipe

WIDTH, HEIGHT = 256, 160
PREVIEW_LIMIT = 50
SHAPE = (1, 1, HEIGHT, WIDTH)
MAX_UPLOAD = 10 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DEMO_MODEL = ROOT / "demo" / "panel-reference.onnx"
log = logging.getLogger("uvicorn.error")
CHECKPOINT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.onnx", re.IGNORECASE)


@dataclass(frozen=True)
class RuntimeModel:
    session: ort.InferenceSession | None
    health: dict
    settings: dict | None = None
    path: Path | None = None


class Deployment(BaseModel):
    checkpoint: str = Field(min_length=1, max_length=133)
    threshold: float | None = Field(default=None, allow_inf_nan=False)


def score_map(session, data):
    scores = session.run(None, {session.get_inputs()[0].name: data})[0]
    if scores.shape != SHAPE or not np.isfinite(scores).all():
        raise ValueError("Expected a finite NCHW score map")
    return scores[0, 0]


def classification_score(session, data):
    score = session.run(None, {session.get_inputs()[0].name: data})[0]
    if score.shape != (1, 1) or not np.isfinite(score).all():
        raise ValueError("Expected one finite classification score")
    return float(score.item())


def load_checkpoint(path, name=None, threshold=None, version=None, is_demo=False, checksum=None):
    contents = path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if checksum and checksum != actual:
        raise ValueError("Checkpoint checksum changed")
    session = ort.InferenceSession(contents, providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError("Expected one input and one output")
    metadata = session.get_modelmeta().custom_metadata_map
    result_type = metadata.get("result_type", "map")
    view = None
    sample = np.zeros(SHAPE, dtype=np.float32)
    if result_type == "classification":
        view = metadata.get("view")
        if (is_demo or view not in ("head", "thread") or session.get_inputs()[0].shape != list(SHAPE)
                or session.get_outputs()[0].type != "tensor(float)"):
            raise ValueError("Expected a fixed-size head or thread classifier")
        if threshold is None:
            threshold = float(metadata["threshold"])
        classification_score(session, sample)
    elif result_type == "map":
        if threshold is not None and threshold <= 0:
            raise ValueError("Map thresholds must be positive")
        score_map(session, sample)
    else:
        raise ValueError("Unknown checkpoint result type")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("Expected a finite threshold")
    model_name = name or path.stem
    model_version = version or actual[:12]
    settings = dict(name=model_name, threshold=threshold, version=model_version, is_demo=is_demo, checksum=actual)
    health = dict(ready=True, model_name=model_name, model_version=model_version, recommended_threshold=threshold,
                  result_type=result_type, view=view)
    return RuntimeModel(session, health, settings, path)


def archive_path(store, settings):
    checksum = settings["checksum"]
    if not re.fullmatch(r"[a-f0-9]{64}", checksum):
        raise ValueError("Invalid checkpoint checksum")
    return store.folder / "checkpoints" / (checksum + ".onnx")


def saved_deployment(db, slot):
    row = db.execute("SELECT settings FROM model_deployments WHERE slot=?", (slot,)).fetchone()
    return json.loads(row[0]) if row else None


def seed_demo(store, runtime):
    if runtime.settings and runtime.settings["is_demo"]:
        health = {**runtime.health, "recommended_threshold": runtime.health["recommended_threshold"] or .10}
        health["demo_recipe_id"] = store.seed_demo_recipe(health)
        return RuntimeModel(runtime.session, health, runtime.settings, runtime.path)
    directory = screw_demo_directory()
    if directory and runtime.settings and runtime.health["recommended_threshold"]:
        try:
            provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
            if (provenance["modelSha256"] == runtime.settings["checksum"] and
                    provenance["threshold"] == runtime.health["recommended_threshold"] and
                    all((directory / name).is_file() for name in ("clip.mp4", "labels.json"))):
                health = {**runtime.health}
                health["screw_demo_recipe_id"] = store.seed_demo_recipe(health, "MVTec Screw (Replay Benchmark)")
                return RuntimeModel(runtime.session, health, runtime.settings, runtime.path)
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("Screw replay package could not be read", exc_info=True)
    return runtime


def screw_demo_directory():
    path = os.getenv("LINESIGHT_SCREW_DEMO_DIR")
    return Path(path) if path else None


@asynccontextmanager
async def lifespan(app):
    app.state.store = create_store()
    app.state.auth_required = managed(app.state.store)
    app.state.model_lock = Lock()
    runtime = RuntimeModel(None, {"ready": False, "message": "Set MODEL_PATH or deploy a checkpoint."})
    with app.state.store.connect() as db:
        configured = saved_deployment(db, "active")
    try:
        if configured:
            runtime = load_checkpoint(archive_path(app.state.store, configured), **configured)
        elif path := os.getenv("MODEL_PATH"):
            is_demo = Path(path).resolve() == DEMO_MODEL.resolve()
            threshold = float(os.getenv("MODEL_THRESHOLD") or (".10" if is_demo else "nan"))
            runtime = load_checkpoint(Path(path), name=os.getenv("MODEL_NAME"), version=os.getenv("MODEL_VERSION"),
                                      threshold=threshold if math.isfinite(threshold) else None,
                                      is_demo=is_demo)
        runtime = seed_demo(app.state.store, runtime)
    except Exception:
        log.exception("ONNX model startup failed")
        runtime = RuntimeModel(None, {"ready": False, "message": "ONNX model could not be loaded. Check the service logs."})
    app.state.model = runtime
    yield


app = FastAPI(title="LineSight QC", lifespan=lifespan)
app.include_router(router)
app.include_router(review_router)
app.include_router(evaluation_router)
app.include_router(auth_router)


@app.middleware("http")
async def no_private_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/") or request.url.path == "/inspect":
        response.headers["Cache-Control"] = "no-store"
    return response


def png(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return base64.b64encode(encoded).decode("ascii")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", **request.app.state.model.health}


@app.get("/api/demo/screws/{asset}", dependencies=[Depends(require_account)])
def screw_demo_asset(asset: Literal["clip.mp4", "labels.json"], request: Request):
    directory = screw_demo_directory()
    if directory is None or not request.app.state.model.health.get("screw_demo_recipe_id"):
        raise HTTPException(404, "Screw replay package is unavailable.")
    path = directory / asset
    if not path.is_file():
        raise HTTPException(404, "Screw replay file is unavailable.")
    return FileResponse(path, media_type="video/mp4" if asset == "clip.mp4" else "application/json")


@app.get("/api/diagnostics", dependencies=[Depends(require_account)])
def diagnostics(request: Request):
    state = request.app.state
    try:
        volume = shutil.disk_usage(state.store.folder)
        storage = {"total_bytes": volume.total, "free_bytes": volume.free}
    except OSError:
        log.exception("Could not read station storage capacity")
        storage = None
    try:
        with state.store.connect() as db:
            row = db.execute("""SELECT id, batch_id, source, created, reject FROM inspections
                                ORDER BY created DESC, rowid DESC LIMIT 1""").fetchone()
        database_ready = True
    except sqlite3.Error:
        log.exception("Could not read station diagnostics")
        database_ready, row = False, None
    return {"model": state.model.health, "storage": storage, "database_ready": database_ready,
            "last_saved_inspection": dict(row) if row else None}


def require_deployment_admin(request):
    actor = require_role(request, "admin")
    if actor is None:
        raise HTTPException(403, "Model deployment requires a managed administrator account.")
    return actor


def model_directory():
    return Path(os.getenv("LINESIGHT_MODEL_DIR", ROOT / "models"))


@app.get("/api/models")
def model_inventory(request: Request):
    require_deployment_admin(request)
    state = request.app.state
    checkpoints = sorted(path.name for path in model_directory().glob("*")
                         if CHECKPOINT_NAME.fullmatch(path.name) and path.is_file() and not path.is_symlink())
    with state.model_lock, state.store.connect() as db:
        previous = saved_deployment(db, "previous")
        open_batches = db.execute("SELECT COUNT(*) FROM batches WHERE finished IS NULL").fetchone()[0]
        active = state.model.health
    return {"active": active, "previous": {"name": previous["name"], "version": previous["version"]} if previous else None,
            "open_batches": open_batches, "checkpoints": checkpoints}


def archive_checkpoint(store, runtime):
    target = archive_path(store, runtime.settings)
    if target == runtime.path and target.is_file():
        return
    data = runtime.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != runtime.settings["checksum"]:
        raise ValueError("Source checkpoint changed")
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = NamedTemporaryFile(dir=target.parent, delete=False)
    try:
        with scratch:
            scratch.write(data)
        os.replace(scratch.name, target)
    finally:
        Path(scratch.name).unlink(missing_ok=True)


def activate(state, candidate, actor, action):
    with state.store.connect() as db:
        if db.execute("SELECT 1 FROM batches WHERE finished IS NULL LIMIT 1").fetchone():
            raise HTTPException(409, "Finish all open batches before switching the station model.")
    current = state.model
    if candidate.settings == current.settings:
        return current.health
    try:
        if current.settings:
            archive_checkpoint(state.store, current)
        archive_checkpoint(state.store, candidate)
    except (OSError, ValueError) as error:
        log.exception("Could not archive deployment checkpoint")
        raise HTTPException(500, "Could not preserve the checkpoints. Check the model files and station storage.") from error
    candidate = seed_demo(state.store, candidate)
    with state.store.connect() as db:
        if current.settings:
            db.execute("INSERT OR REPLACE INTO model_deployments VALUES ('previous',?)", (json.dumps(current.settings),))
        elif action == "model.rolled_back":
            db.execute("DELETE FROM model_deployments WHERE slot='previous'")
        db.execute("INSERT OR REPLACE INTO model_deployments VALUES ('active',?)", (json.dumps(candidate.settings),))
        audit(db, actor, action, candidate.health["model_version"])
    state.model = RuntimeModel(candidate.session, candidate.health, candidate.settings, archive_path(state.store, candidate.settings))
    return state.model.health


@app.post("/api/models/deploy")
def deploy_model(data: Deployment, request: Request):
    actor = require_deployment_admin(request)
    if not CHECKPOINT_NAME.fullmatch(data.checkpoint):
        raise HTTPException(422, "Select an ONNX file from the station model directory.")
    path = model_directory() / data.checkpoint
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "Checkpoint is unavailable.")
    try:
        candidate = load_checkpoint(path, threshold=data.threshold)
    except Exception as error:
        log.exception("Incompatible deployment checkpoint")
        raise HTTPException(422, "Checkpoint must match the station's map or classification model format.") from error
    state = request.app.state
    with state.model_lock:
        return activate(state, candidate, actor, "model.deployed")


@app.post("/api/models/rollback")
def rollback_model(request: Request):
    actor = require_deployment_admin(request)
    state = request.app.state
    with state.model_lock:
        with state.store.connect() as db:
            previous = saved_deployment(db, "previous")
        if not previous:
            raise HTTPException(409, "No previous model deployment is available.")
        try:
            candidate = load_checkpoint(archive_path(state.store, previous), **previous)
        except Exception as error:
            log.exception("Could not load previous checkpoint")
            raise HTTPException(409, "The previous checkpoint is unavailable or incompatible.") from error
        return activate(state, candidate, actor, "model.rolled_back")


@app.post("/inspect")
def inspect(request: Request, image: UploadFile = File(...),
            threshold: float | None = Query(None, allow_inf_nan=False),
            batch_id: int | None = Query(None, gt=0), capture_id: UUID | None = None,
            source: Literal["upload", "replay", "camera", "video"] = "upload",
            video_time: float | None = Query(None, ge=0, allow_inf_nan=False),
            physical_part_id: str | None = Query(None, max_length=80)):
    require_role(request, "operator")
    state = request.app.state
    recipe = None
    if physical_part_id is not None:
        physical_part_id = physical_part_id.strip()
        if source != "camera" or batch_id is None or not physical_part_id or not physical_part_id.isprintable():
            raise HTTPException(422, "Provide a printable physical part ID only for a saved camera capture.")
    if (source == "video") != (video_time is not None) or (source == "video" and batch_id is None):
        raise HTTPException(422, "Video captures require a batch and a source timestamp.")
    if (batch_id is None) != (capture_id is None):
        raise HTTPException(422, "Batch and capture identifiers must be provided together.")
    if batch_id is not None:
        with state.store.connect() as conn:
            previous = state.store.previous(conn, batch_id, capture_id.hex, physical_part_id)
            if previous is not None:
                return previous
            batch = state.store.batch(conn, batch_id)
        if batch["finished"]:
            raise HTTPException(409, "This batch is finished.")
        recipe = batch["recipe"]
        threshold = recipe["threshold"]
    elif threshold is None:
        raise HTTPException(422, "Provide a threshold for a standalone inspection.")
    runtime = state.model
    if runtime.session is None:
        raise HTTPException(503, runtime.health["message"])
    if recipe and not model_matches(recipe, runtime.health):
        raise HTTPException(409, "The batch model version is unavailable.")
    classification = runtime.health["result_type"] == "classification"
    if not classification and threshold <= 0:
        raise HTTPException(422, "Map thresholds must be positive.")
    data = image.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Upload an image smaller than 10 MiB.")
    try:
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    except cv2.error:
        gray = None
    if gray is None:
        raise HTTPException(422, "Unreadable image.")
    frame = cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    prepared = frame[None, None].astype(np.float32) / 255
    try:
        start = time.perf_counter()
        if classification:
            score = classification_score(runtime.session, prepared)
            latency = (time.perf_counter() - start) * 1000
            result = dict(reject=score >= threshold, score=score, result_type="classification", view=runtime.health["view"])
        else:
            scores = score_map(runtime.session, prepared)
            latency = (time.perf_counter() - start) * 1000
            result = map_result(scores, threshold, recipe)
        result.update(inference_ms=latency, frame_png=png(frame), width=WIDTH, height=HEIGHT,
                      threshold=threshold, model_name=runtime.health["model_name"],
                      model_version=runtime.health["model_version"])
    except Exception:
        log.exception("Inspection failed")
        raise HTTPException(500, "Inspection failed. Check the service logs.")
    if batch_id is not None:
        if physical_part_id is not None:
            result["physical_part_id"] = physical_part_id
        if video_time is not None:
            result["video_time"] = video_time
        try:
            return state.store.persist(batch_id, capture_id.hex, source, data, result)
        except (OSError, sqlite3.Error) as error:
            log.exception("Could not save inspection")
            if (getattr(error, "errno", None) in {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)} or
                    getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL):
                raise HTTPException(507, "Station storage is full. Free space and retry the capture.") from error
            raise HTTPException(500, "Could not save the inspection. Check station storage and retry.") from error
    return result


def map_result(scores, threshold, recipe):
    intensity = np.clip(scores.astype(np.float64) / threshold, 0, 2) * 127.5
    if recipe:
        region = recipe["region"]
        ys = slice(region["y"], region["y"] + region["height"])
        xs = slice(region["x"], region["x"] + region["width"])
        region_scores = scores[ys, xs]
        mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        mask[ys, xs] = region_scores >= threshold
        region_heat = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        region_heat[ys, xs] = intensity[ys, xs]
        intensity = region_heat
    else:
        region_scores = scores
        mask = scores >= threshold
    pixels = int(mask.sum())
    return dict(reject=pixels >= (recipe["minimum_area"] if recipe else 8), pixels=pixels,
                score=float(region_scores.max()), mask_png=png((mask * 255).astype(np.uint8)),
                heatmap_png=png(intensity.astype(np.uint8)))


@app.post("/api/batches/{batch_id}/recipe-preview")
def recipe_preview(batch_id: int, recipe: Recipe, request: Request):
    require_role(request, "reviewer")
    state = request.app.state
    runtime = state.model
    validate_recipe(recipe, runtime.health)
    with state.store.connect() as conn:
        batch = state.store.batch(conn, batch_id)
        if batch["recipe"]["product"] != recipe.product.strip():
            raise HTTPException(422, "Choose a batch for the same product as the draft recipe.")
        if recipe.result_type == "classification" and batch["recipe"].get("view") != recipe.view:
            raise HTTPException(422, "Choose a batch captured with the same screw view as the draft recipe.")
        rows = conn.execute("""
            SELECT i.id, i.reject, r.disposition, r.defect_label
            FROM inspections i
            LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE inspection_id=i.id)
            WHERE i.batch_id=? ORDER BY i.created DESC, i.rowid DESC LIMIT ?
        """, (batch_id, PREVIEW_LIMIT + 1)).fetchall()

    region = recipe.region
    ys = slice(region.y, region.y + region.height)
    xs = slice(region.x, region.x + region.width)
    changes, unavailable = [], 0
    for row in rows[:PREVIEW_LIMIT]:
        path = state.store.folder / row["id"] / ARTIFACTS["frame"]
        try:
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        except (OSError, cv2.error):
            frame = None
        if frame is None or frame.shape != (HEIGHT, WIDTH):
            unavailable += 1
            continue
        try:
            prepared = frame[None, None].astype(np.float32) / 255
            if recipe.result_type == "classification":
                pixels = None
                score = classification_score(runtime.session, prepared)
                reject = score >= recipe.threshold
            else:
                scores = score_map(runtime.session, prepared)[ys, xs]
                pixels = int(np.count_nonzero(scores >= recipe.threshold))
                reject = pixels >= recipe.minimum_area
        except Exception:
            log.exception("Recipe preview inference failed")
            raise HTTPException(500, "Preview inference failed. Check the service logs.")
        if reject != bool(row["reject"]):
            change = dict(inspection_id=row["id"], original_reject=bool(row["reject"]), candidate_reject=reject,
                          review_disposition=row["disposition"], review_defect=row["defect_label"])
            if recipe.result_type == "classification":
                change["score"] = score
            else:
                change["pixels"] = pixels
            changes.append(change)
    return dict(evaluated=min(len(rows), PREVIEW_LIMIT) - unavailable, unavailable=unavailable,
                truncated=len(rows) > PREVIEW_LIMIT, changes=changes)


@app.get("/")
@app.get("/index.html", include_in_schema=False)
def dashboard():
    return FileResponse(WEB / "index.html")


@app.get("/{asset}")
def asset_file(asset: str):
    if asset not in {"engine.js", "app.js", "style.css", "batches.js", "evaluations.js", "video-replay.js"}:
        raise HTTPException(404)
    return FileResponse(WEB / asset)
