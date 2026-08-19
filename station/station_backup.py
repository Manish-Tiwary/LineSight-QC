"""Create a portable station backup or restore one into a fresh data directory."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from station.evaluation_api import PREVIEW
from station.storage import ARTIFACTS, SCHEMA_MIGRATIONS, artifact_kinds

DATABASE = "station.sqlite3"
MANIFEST = "backup.json"
HEX_ID = re.compile(r"[a-f0-9]{32}")
MODEL_FILE = re.compile(r"[a-f0-9]{64}\.onnx")
CHUNK = 1024 * 1024


def read_database(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def inventory(path):
    with read_database(path) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > len(SCHEMA_MIGRATIONS) or db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Database is damaged or requires a newer LineSight version.")
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("Database contains broken references.")
        inspections = set()
        for inspection_id, metadata in db.execute("SELECT id, metadata FROM inspections"):
            if not HEX_ID.fullmatch(inspection_id):
                raise ValueError("Database contains an invalid inspection ID.")
            inspections.update(f"{inspection_id}/{ARTIFACTS[kind]}" for kind in artifact_kinds(json.loads(metadata)))
        versions = set()
        for table, column in (("recipes", "settings"), ("batches", "recipe"), ("inspections", "metadata")):
            for (record,) in db.execute(f"SELECT {column} FROM {table}"):
                version = json.loads(record).get("model_version")
                if version:
                    versions.add(version)
        versions.update(model["version"] for model in deployment_settings(db))
        return inspections, sorted(versions)


def copy_and_hash(source, destination=None):
    digest = sha256()
    while block := source.read(CHUNK):
        digest.update(block)
        if destination is not None:
            destination.write(block)
    return digest.hexdigest()


def deployment_settings(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='model_deployments'").fetchone():
        for (settings,) in db.execute("SELECT settings FROM model_deployments"):
            yield json.loads(settings)


def model_versions(database, files):
    versions = {name.split("/")[1][:12] for name in files if name.startswith("checkpoints/")}
    with read_database(database) as db:
        for model in deployment_settings(db):
            if f"checkpoints/{model['checksum']}.onnx" in files:
                versions.add(model["version"])
    return versions


def allowed_file(name):
    parts = name.split("/")
    if parts == [DATABASE]:
        return True
    if len(parts) == 2:
        folder, leaf = parts
        return ((HEX_ID.fullmatch(folder) and leaf in ARTIFACTS.values()) or
                (folder == "checkpoints" and MODEL_FILE.fullmatch(leaf)))
    if len(parts) == 3 and parts[0] == "evaluations" and HEX_ID.fullmatch(parts[1]):
        return parts[2] in {"report.json", "manifest.json"} or PREVIEW.fullmatch(parts[2])
    return False


def backup(data, destination, models=()):
    with TemporaryDirectory() as temp:
        snapshot = Path(temp) / DATABASE
        with read_database(data / DATABASE) as source, closing(sqlite3.connect(snapshot)) as target:
            source.backup(target)
            target.execute("PRAGMA secure_delete = ON")
            with target:
                for table in ("station_sessions", "login_limits"):
                    if target.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                        target.execute(f"DELETE FROM {table}")
        artifacts, referenced = inventory(snapshot)
        files = {DATABASE: snapshot, **{name: data / name for name in sorted(artifacts)}}
        for report in sorted((data / "evaluations").glob("*/report.json")):
            for file in sorted(report.parent.iterdir()):
                name = file.relative_to(data).as_posix()
                if file.is_file() and allowed_file(name):
                    files[name] = file

        for model in sorted((data / "checkpoints").glob("*.onnx")):
            if model.is_file() and MODEL_FILE.fullmatch(model.name):
                files[f"checkpoints/{model.name}"] = model
        for model in models:
            with model.open("rb") as source:
                digest = copy_and_hash(source)
            name = f"checkpoints/{digest}.onnx"
            files[name] = model
        included = model_versions(snapshot, files)
        missing = sorted(set(referenced) - included)
        manifest = {"format": 1, "modelVersions": sorted(included), "missingModelVersions": missing, "files": {}}
        with destination.open("xb") as output:
            try:
                with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=3) as archive:
                    for name, file in files.items():
                        with file.open("rb") as source, archive.open(name, "w", force_zip64=True) as target:
                            digest = copy_and_hash(source, target)
                        if name.startswith("checkpoints/") and name != f"checkpoints/{digest}.onnx":
                            raise ValueError(f"Model changed while the backup ran: {file.name}")
                        manifest["files"][name] = digest
                    archive.writestr(MANIFEST, json.dumps(manifest, indent=2))
            except BaseException:
                output.close()
                destination.unlink()
                raise
    return manifest


def restore(source, output):
    if output.exists():
        raise FileExistsError("Choose a fresh restore directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as archive, TemporaryDirectory(dir=output.parent) as temp:
        members = archive.namelist()
        if len(members) != len(set(members)) or MANIFEST not in members:
            raise ValueError("Backup contains duplicate members or is missing its manifest.")
        if archive.getinfo(MANIFEST).file_size > 32 * 1024 * 1024:
            raise ValueError("Backup manifest exceeds the supported size.")
        manifest = json.loads(archive.read(MANIFEST))
        if not isinstance(manifest, dict):
            raise ValueError("Invalid station backup manifest.")
        files = manifest.get("files")
        if (manifest.get("format") != 1 or not isinstance(files, dict) or DATABASE not in files or
                (set(files) | {MANIFEST}) != set(members) or not all(map(allowed_file, files))):
            raise ValueError("Invalid station backup manifest or archive paths.")
        staging = Path(temp) / "station"
        staging.mkdir()
        for name, expected in files.items():
            if name.startswith("checkpoints/") and name != f"checkpoints/{expected}.onnx":
                raise ValueError("Invalid checkpoint identity.")
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as archived, path.open("xb") as target:
                if copy_and_hash(archived, target) != expected:
                    raise ValueError(f"Checksum mismatch: {name}")
        artifacts, referenced = inventory(staging / DATABASE)
        versions = sorted(model_versions(staging / DATABASE, files))
        if artifacts != {name for name in files if HEX_ID.fullmatch(name.split("/")[0])}:
            raise ValueError("Inspection images and database records do not match.")
        if output.exists():
            raise FileExistsError("Choose a fresh restore directory.")
        staging.rename(output)
    manifest["modelVersions"] = versions
    manifest["missingModelVersions"] = sorted(set(referenced) - set(versions))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("backup")
    create.add_argument("archive", type=Path)
    create.add_argument("--data-dir", type=Path, default=Path(os.getenv("LINESIGHT_DATA_DIR", "data/station")))
    create.add_argument("--model", type=Path, action="append", default=[])
    load = commands.add_parser("restore")
    load.add_argument("archive", type=Path)
    load.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "backup":
            configured = os.getenv("MODEL_PATH")
            models = [*args.model, *([Path(configured)] if configured else [])]
            manifest = backup(args.data_dir, args.archive, dict.fromkeys(models))
        else:
            manifest = restore(args.archive, args.destination)
    except (ValueError, OSError, sqlite3.Error, BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.command.capitalize()} verified {len(manifest['files'])} files.")
    if manifest["missingModelVersions"]:
        print("Referenced checkpoints absent: " + ", ".join(manifest["missingModelVersions"]))


if __name__ == "__main__":
    main()
