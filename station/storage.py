"""Persistent product recipes, batches, and ONNX inspection records."""
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from station.station_auth import audit, require_account, require_role

router = APIRouter(prefix="/api", dependencies=[Depends(require_account)])
ARTIFACTS = {"original": "original.image", "frame": "frame.png", "mask": "mask.png", "heatmap": "heatmap.png"}


def artifact_kinds(result):
    return ("original", "frame") if result.get("result_type") == "classification" else tuple(ARTIFACTS)


def model_matches(recipe, model):
    return (model["ready"] and recipe["model_version"] == model["model_version"] and
            recipe.get("result_type", "map") == model.get("result_type", "map") and
            recipe.get("view") == model.get("view"))


SCHEMA_MIGRATIONS = (
    """
                CREATE TABLE IF NOT EXISTS recipes (
                    id INTEGER PRIMARY KEY, product TEXT NOT NULL,
                    version INTEGER NOT NULL, settings TEXT NOT NULL,
                    UNIQUE(product, version)
                );
                CREATE TABLE IF NOT EXISTS batches (
                    id INTEGER PRIMARY KEY, number TEXT NOT NULL UNIQUE,
                    recipe_id INTEGER NOT NULL REFERENCES recipes(id), recipe TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    started TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    finished TEXT
                );
                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY, batch_id INTEGER NOT NULL REFERENCES batches(id),
                    capture_id TEXT NOT NULL, source TEXT NOT NULL, defect TEXT NOT NULL,
                    reject INTEGER NOT NULL, metadata TEXT NOT NULL,
                    created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    UNIQUE(batch_id, capture_id)
                );
                CREATE INDEX IF NOT EXISTS inspection_created ON inspections(created);
    """,
    """
                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY,
                    inspection_id TEXT NOT NULL REFERENCES inspections(id),
                    reviewer TEXT NOT NULL, disposition TEXT NOT NULL,
                    defect_label TEXT, notes TEXT NOT NULL,
                    created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE INDEX IF NOT EXISTS review_inspection ON reviews(inspection_id, id DESC);
    """,
    """
                CREATE TABLE station_users (
                    username TEXT PRIMARY KEY, role TEXT NOT NULL,
                    salt TEXT NOT NULL, verifier TEXT NOT NULL
                );
                CREATE TABLE station_sessions (
                    token_hash TEXT PRIMARY KEY, username TEXT NOT NULL REFERENCES station_users(username),
                    expires INTEGER NOT NULL
                );
                CREATE TABLE login_limits (
                    client TEXT PRIMARY KEY, started INTEGER NOT NULL, attempts INTEGER NOT NULL
                );
                CREATE TABLE audit_events (
                    id INTEGER PRIMARY KEY, actor TEXT NOT NULL, action TEXT NOT NULL, target TEXT NOT NULL,
                    created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
    """,
    """
                CREATE TABLE model_deployments (
                    slot TEXT PRIMARY KEY CHECK(slot IN ('active', 'previous')),
                    settings TEXT NOT NULL
                );
    """,
    """
                CREATE TABLE camera_timings (
                    inspection_id TEXT PRIMARY KEY REFERENCES inspections(id),
                    snapshot_to_result_ms REAL NOT NULL CHECK(snapshot_to_result_ms > 0)
                );
    """,
    """
                CREATE UNIQUE INDEX inspection_physical_part ON inspections(
                    batch_id, json_extract(metadata, '$.physical_part_id'))
                WHERE json_extract(metadata, '$.physical_part_id') IS NOT NULL;
    """,
)

class Region(BaseModel):
    x: int = Field(default=0, ge=0)
    y: int = Field(default=0, ge=0)
    width: int = Field(default=256, gt=0)
    height: int = Field(default=160, gt=0)


class Recipe(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    product: str = Field(min_length=1, max_length=120, pattern=r"\S")
    model_version: str = Field(min_length=1, max_length=120)
    threshold: float = Field(allow_inf_nan=False)
    result_type: Literal["map", "classification"] = "map"
    view: Literal["head", "thread"] | None = None
    minimum_area: int = Field(default=8, ge=1, le=40960)
    region: Region = Field(default_factory=Region)


class BatchStart(BaseModel):
    number: str = Field(min_length=1, max_length=80, pattern=r"\S")
    recipe_id: int = Field(gt=0)
    operator: str = Field(min_length=1, max_length=80, pattern=r"\S")


class CameraTiming(BaseModel):
    snapshot_to_result_ms: float = Field(gt=0, le=60000, allow_inf_nan=False)


class Store:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute("PRAGMA user_version").fetchone()[0]
            if current > len(SCHEMA_MIGRATIONS):
                raise RuntimeError("This station database requires a newer app version.")
            for schema in SCHEMA_MIGRATIONS[current:]:
                for statement in schema.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                current += 1
                conn.execute(f"PRAGMA user_version = {current}")

    def seed_demo_recipe(self, model, product="Rolled Metal Panel (Demo)"):
        settings = Recipe(product=product, model_version=model["model_version"],
                          threshold=model["recommended_threshold"]).model_dump(exclude={"result_type", "view"})
        settings["model_name"] = model["model_name"]
        payload = json.dumps(settings)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            matching = conn.execute(
                "SELECT id FROM recipes WHERE product=? AND settings=? ORDER BY version DESC",
                (settings["product"], payload)).fetchone()
            if matching:
                return matching["id"]
            version = conn.execute("SELECT COALESCE(MAX(version),0)+1 FROM recipes WHERE product=?",
                                   (settings["product"],)).fetchone()[0]
            created = conn.execute("INSERT INTO recipes(product,version,settings) VALUES (?,?,?)",
                                   (settings["product"], version, payload))
            return created.lastrowid

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.folder / "station.sqlite3", timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def batch(self, conn, batch_id):
        row = conn.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Batch not found.")
        return {**dict(row), "recipe": json.loads(row["recipe"])}

    def previous(self, conn, batch_id, capture_id, physical_part_id=None):
        row = conn.execute("SELECT * FROM inspections WHERE batch_id=? AND capture_id=?",
                           (batch_id, capture_id)).fetchone()
        if row is None:
            return None
        result = json.loads(row["metadata"])
        if result.get("physical_part_id") != physical_part_id:
            raise HTTPException(409, "This capture ID is already associated with different part information.")
        for kind in artifact_kinds(result)[1:]:
            result[kind + "_png"] = base64.b64encode(
                (self.folder / row["id"] / ARTIFACTS[kind]).read_bytes()).decode("ascii")
        return result

    def persist(self, batch_id, capture_id, source, original, result):
        folder = None
        try:
            with self.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                part = result.get("physical_part_id")
                previous = self.previous(conn, batch_id, capture_id, part)
                if previous is not None:
                    return previous
                batch = self.batch(conn, batch_id)
                if batch["finished"]:
                    raise HTTPException(409, "This batch is finished.")
                if part and conn.execute("""SELECT 1 FROM inspections WHERE batch_id=?
                                            AND json_extract(metadata, '$.physical_part_id')=?""",
                                         (batch_id, part)).fetchone():
                    raise HTTPException(409, "This physical part ID already has an inspection in this batch.")
                inspection_id = uuid4().hex
                folder = self.folder / inspection_id
                folder.mkdir()
                (folder / ARTIFACTS["original"]).write_bytes(original)
                for kind in artifact_kinds(result)[1:]:
                    (folder / ARTIFACTS[kind]).write_bytes(base64.b64decode(result[kind + "_png"]))
                result = {**result, "inspection_id": inspection_id, "batch_id": batch_id}
                metadata = {key: value for key, value in result.items() if not key.endswith("_png")}
                defect = "Unclassified anomaly" if result["reject"] else "Within tolerance"
                conn.execute(
                    "INSERT INTO inspections (id,batch_id,capture_id,source,defect,reject,metadata) VALUES (?,?,?,?,?,?,?)",
                    (inspection_id, batch_id, capture_id, source, defect, result["reject"], json.dumps(metadata)))
            return result
        except Exception:
            if folder and folder.is_dir():
                for path in folder.iterdir():
                    path.unlink()
                folder.rmdir()
            raise


def create_store():
    return Store(Path(os.getenv("LINESIGHT_DATA_DIR", "data/station")))


@router.get("/recipes")
def recipes(request: Request):
    with request.app.state.store.connect() as conn:
        return [{**json.loads(row["settings"]), "id": row["id"], "version": row["version"]}
                for row in conn.execute("SELECT * FROM recipes ORDER BY product, version DESC")]


def validate_recipe(recipe: Recipe, model):
    region = recipe.region
    if region.x + region.width > 256 or region.y + region.height > 160:
        raise HTTPException(422, "Inspection region must fit inside the 256 × 160 frame.")
    if recipe.result_type == "map" and recipe.threshold <= 0:
        raise HTTPException(422, "Map thresholds must be positive.")
    if recipe.result_type == "map" and recipe.minimum_area > region.width * region.height:
        raise HTTPException(422, "Minimum area exceeds the inspection region.")
    if not model_matches(recipe.model_dump(), model):
        raise HTTPException(409, "Select the currently deployed model, result type, and view.")


@router.post("/recipes", status_code=201)
def create_recipe(recipe: Recipe, request: Request):
    actor = require_role(request, "reviewer")
    state = request.app.state
    recipe.product = recipe.product.strip()
    with state.model_lock, state.store.connect() as conn:
        model = state.model.health
        validate_recipe(recipe, model)
        settings = {**recipe.model_dump(), "model_name": model["model_name"]}
        conn.execute("BEGIN IMMEDIATE")
        version = conn.execute("SELECT COALESCE(MAX(version),0)+1 FROM recipes WHERE product=?",
                               (recipe.product,)).fetchone()[0]
        row = conn.execute("INSERT INTO recipes(product,version,settings) VALUES (?,?,?)",
                           (recipe.product, version, json.dumps(settings)))
        audit(conn, actor, "recipe.published", str(row.lastrowid))
        return {**settings, "id": row.lastrowid, "version": version}


@router.get("/batches")
def batches(request: Request):
    with request.app.state.store.connect() as conn:
        return [request.app.state.store.batch(conn, row["id"])
                for row in conn.execute("SELECT id FROM batches ORDER BY id DESC")]


@router.post("/batches", status_code=201)
def start_batch(data: BatchStart, request: Request):
    actor = require_role(request, "operator")
    state = request.app.state
    store = state.store
    with state.model_lock, store.connect() as conn:
        row = conn.execute("SELECT * FROM recipes WHERE id=?", (data.recipe_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Recipe not found.")
        snapshot = {**json.loads(row["settings"]), "version": row["version"]}
        model = state.model.health
        if not model_matches(snapshot, model):
            raise HTTPException(409, "Deploy this recipe's model version before starting the batch.")
        try:
            inserted = conn.execute("INSERT INTO batches (number, recipe_id, recipe, operator) VALUES (?,?,?,?)",
                                    (data.number.strip(), data.recipe_id, json.dumps(snapshot),
                                     actor["username"] if actor else data.operator.strip()))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "This batch number already exists.")
        audit(conn, actor, "batch.started", str(inserted.lastrowid))
        return store.batch(conn, inserted.lastrowid)


@router.get("/batches/{batch_id}")
def batch_detail(batch_id: int, request: Request):
    store = request.app.state.store
    with store.connect() as conn:
        return store.batch(conn, batch_id)


@router.post("/batches/{batch_id}/finish")
def finish_batch(batch_id: int, request: Request):
    actor = require_role(request, "operator")
    store = request.app.state.store
    with store.connect() as conn:
        updated = conn.execute("UPDATE batches SET finished=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=? AND finished IS NULL",
                               (batch_id,))
        if updated.rowcount:
            audit(conn, actor, "batch.finished", str(batch_id))
        return store.batch(conn, batch_id)


def inspection_view(row):
    return {**json.loads(row["metadata"]), **{key: row[key] for key in
            ("id", "batch_id", "capture_id", "source", "defect", "created", "number", "review_disposition", "review_defect")}}


@router.get("/inspections")
def inspections(request: Request, batch_id: int | None = None,
                decision: Literal["accept", "reject"] | None = None,
                defect: str | None = None, date: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
                product: str | None = Query(None, max_length=120),
                review_status: Literal["reviewed", "unreviewed"] | None = None,
                physical_part_id: str | None = Query(None, max_length=80),
                offset: int = Query(0, ge=0)):
    with request.app.state.store.connect() as conn:
        rows = conn.execute("""
            SELECT i.*, b.number, r.disposition AS review_disposition, r.defect_label AS review_defect
            FROM inspections i JOIN batches b ON i.batch_id=b.id
            LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE inspection_id=i.id)
            WHERE (? IS NULL OR i.batch_id=?) AND (? IS NULL OR i.reject=?)
               AND (? IS NULL OR COALESCE(r.defect_label,i.defect)=?) AND (? IS NULL OR substr(i.created,1,10)=?)
               AND (? IS NULL OR json_extract(b.recipe, '$.product')=?)
               AND (? IS NULL OR (r.id IS NOT NULL)=?)
               AND (? IS NULL OR json_extract(i.metadata, '$.physical_part_id')=?)
            ORDER BY i.created DESC, i.id DESC LIMIT 51 OFFSET ?
        """, (batch_id, batch_id, decision, int(decision == "reject"), defect, defect, date, date,
              product, product, review_status, int(review_status == "reviewed"),
              physical_part_id, physical_part_id, offset)).fetchall()
    return {"items": [inspection_view(row) for row in rows[:50]], "has_more": len(rows) > 50}


@router.get("/inspections/{inspection_id}")
def inspection_detail(inspection_id: UUID, request: Request):
    store = request.app.state.store
    with store.connect() as conn:
        row = conn.execute("""SELECT i.*, b.number, r.disposition AS review_disposition, r.defect_label AS review_defect,
            t.snapshot_to_result_ms
            FROM inspections i JOIN batches b ON i.batch_id=b.id
            LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE inspection_id=i.id)
            LEFT JOIN camera_timings t ON t.inspection_id=i.id
                              WHERE i.id=?""", (inspection_id.hex,)).fetchone()
        if row is None:
            raise HTTPException(404, "Inspection not found.")
        reviews = conn.execute("SELECT * FROM reviews WHERE inspection_id=? ORDER BY id DESC", (row["id"],))
        return {**inspection_view(row), "snapshot_to_result_ms": row["snapshot_to_result_ms"],
                "recipe": store.batch(conn, row["batch_id"])["recipe"],
                "reviews": [dict(review) for review in reviews]}


@router.post("/inspections/{inspection_id}/camera-timing")
def record_camera_timing(inspection_id: UUID, data: CameraTiming, request: Request):
    require_role(request, "operator")
    with request.app.state.store.connect() as conn:
        row = conn.execute("SELECT source FROM inspections WHERE id=?", (inspection_id.hex,)).fetchone()
        if row is None:
            raise HTTPException(404, "Inspection not found.")
        if row["source"] != "camera":
            raise HTTPException(422, "Camera timing is only available for saved camera captures.")
        conn.execute("""INSERT INTO camera_timings VALUES (?,?) ON CONFLICT(inspection_id) DO NOTHING""",
                     (inspection_id.hex, data.snapshot_to_result_ms))
        timing = conn.execute("SELECT snapshot_to_result_ms FROM camera_timings WHERE inspection_id=?",
                              (inspection_id.hex,)).fetchone()
        return dict(timing)


@router.get("/inspections/{inspection_id}/{kind}")
def artifact(inspection_id: UUID, kind: Literal["original", "frame", "mask", "heatmap"], request: Request):
    inspection_detail(inspection_id, request)
    path = request.app.state.store.folder / inspection_id.hex / ARTIFACTS[kind]
    if not path.is_file():
        raise HTTPException(404, "Image file not found.")
    if kind == "original":
        return FileResponse(path, media_type="application/octet-stream", filename="original-image")
    return FileResponse(path, media_type="image/png")
