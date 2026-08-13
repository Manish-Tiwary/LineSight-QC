"""Single-station inspection API. MODEL_PATH points at an exported segmentation model."""
import base64
import os
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query
from fastapi.responses import FileResponse

app = FastAPI(title="VisionInspect AI")
model = os.getenv("MODEL_PATH")
session = ort.InferenceSession(model, providers=["CPUExecutionProvider"]) if model else None
root = Path(__file__).parent


@app.post("/inspect")
def inspect(image: bytes = File(...), threshold: float = Query(..., gt=0)):
    if session is None:
        raise HTTPException(503, "Set MODEL_PATH and restart the service")
    gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE) if image else None
    if gray is None:
        raise HTTPException(422, "Unreadable image")
    frame = cv2.resize(gray, (256, 160), interpolation=cv2.INTER_AREA)
    start = time.perf_counter()
    scores = session.run(None, {session.get_inputs()[0].name: frame[None, None].astype("float32") / 255})[0].reshape(160, 256)
    latency = (time.perf_counter() - start) * 1000
    mask = (scores >= threshold).astype("uint8")
    ok, png = cv2.imencode(".png", mask * 255)
    if not ok:
        raise HTTPException(500, "Mask encoding failed")
    return dict(reject=int(mask.sum()) >= 8, pixels=int(mask.sum()), score=float(scores.max()),
                inference_ms=latency, mask_png=base64.b64encode(png).decode())


@app.get("/")
def dashboard():
    return FileResponse(root / "index.html")


@app.get("/{asset}")
def asset_file(asset: str):
    if asset not in {"engine.js", "app.js", "style.css"}:
        raise HTTPException(404)
    return FileResponse(root / asset)
