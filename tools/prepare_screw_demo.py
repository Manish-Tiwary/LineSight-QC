"""Package a simulated belt replay from held-out MVTec AD screw photographs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import numpy as np

from tools.evaluate import HEIGHT, WIDTH
from tools.prepare_conveyorad import read

FPS = 20
BELT = 200
SAMPLES = ("good/000.png", "scratch_head/000.png", "manipulated_front/000.png")


def cutout(path):
    image = read(path, cv2.IMREAD_GRAYSCALE)
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    foreground = (np.abs(image.astype(np.float32) - np.median(border)) >= 24).astype(np.uint8)
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea, default=None)
    if contour is None or cv2.contourArea(contour) < image.size * .05:
        raise ValueError(f"Could not isolate screw in {path.name}.")
    mask = cv2.drawContours(np.zeros_like(foreground), [contour], -1, 1, cv2.FILLED)
    x, y, width, height = cv2.boundingRect(contour)
    scale = min(110 / width, 105 / height)
    dimensions = (round(width * scale), round(height * scale))
    return (cv2.resize(image[y:y+height, x:x+width], dimensions, interpolation=cv2.INTER_AREA),
            cv2.resize(mask[y:y+height, x:x+width], dimensions, interpolation=cv2.INTER_NEAREST).astype(bool))


def render_clip(category, output):
    labels = []
    parts = [cutout(category / "test" / sample) for sample in SAMPLES]
    writer = imageio_ffmpeg.write_frames(str(output), (WIDTH, HEIGHT), fps=FPS, codec="libx264",
                                         macro_block_size=1, output_params=["-movflags", "+faststart"])
    count = 0

    def write(frame):
        nonlocal count
        writer.send(cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB))
        count += 1

    blank = np.full((HEIGHT, WIDTH), BELT, dtype=np.uint8)
    writer.send(None)
    try:
        for _ in range(10):
            write(blank)
        for sample, (image, mask) in zip(SAMPLES, parts):
            start = count / FPS
            height, width = image.shape
            top = (HEIGHT - height) // 2
            for left in range(1 - width, WIDTH, 8):
                first, last = max(0, left), min(WIDTH, left + width)
                frame = blank.copy()
                np.copyto(frame[top:top+height, first:last], image[:, first-left:last-left],
                          where=mask[:, first-left:last-left])
                write(frame)
            defect = sample.split("/")[0]
            label = dict(id=sample, start=start, end=count / FPS, expected="accept" if defect == "good" else "reject")
            if defect != "good":
                label["defect"] = defect
            labels.append(label)
            for _ in range(10):
                write(blank)
    finally:
        writer.close()
    return labels


def prepare(category, model, report, output):
    evaluation = json.loads(report.read_text(encoding="utf-8"))
    contents = model.read_bytes()
    digest = sha256(contents).hexdigest()
    benchmark = next((item for item in evaluation["models"] if item["version"] == digest), None)
    if evaluation.get("category") != "screw" or not benchmark or benchmark.get("kind") != "ONNX Runtime CPU":
        raise ValueError("Choose a screw evaluation report containing the exact ONNX checkpoint.")
    threshold = float(benchmark["threshold"])
    if not np.isfinite(threshold) or threshold <= 0 or evaluation["frame"] != {
            "width": WIDTH, "height": HEIGHT, "minimum_defect_pixels": 8}:
        raise ValueError("The evaluation settings are incompatible with the screw demo recipe.")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        package = Path(temp) / "screw-demo"
        package.mkdir()
        for name in ("license.txt", "readme.txt"):
            shutil.copyfile(category / name, package / name)
        labels = render_clip(category, package / "clip.mp4")
        (package / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
        (package / "model.onnx").write_bytes(contents)
        (package / "demo.env").write_text(f"SCREW_DEMO_THRESHOLD={threshold}\n", encoding="utf-8")
        provenance = {"dataset": "MVTec AD Screw", "source": evaluation["source"], "license": "CC BY-NC-SA 4.0",
                      "media": "Simulated translation of cutouts from recorded still images", "fps": FPS,
                      "heldOutPhotos": [f"test/{sample}" for sample in SAMPLES],
                      "evaluationRun": evaluation["id"], "modelSha256": digest, "threshold": threshold}
        (package / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        package.rename(output)
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.category, args.model, args.report, args.output), indent=2))
