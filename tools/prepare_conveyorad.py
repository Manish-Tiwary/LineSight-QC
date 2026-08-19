"""Convert one ConveyorAD camera passage into a LineSight replay package."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np

from tools.evaluate import HEIGHT, WIDTH

SOURCE = "https://huggingface.co/datasets/ALeclerc/ConveyorAD"
FPS = 15
BOOKEND_FRAMES = 4


def read(path, flag):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flag)
    if image is None:
        raise ValueError(f"Could not decode {path.name}.")
    return image


def region_mask(path, zone):
    image = read(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
    x, y, width, height = zone
    return mask[y:y + height, x:x + width]


def prepare(view, output, zone):
    x, y, width, height = zone
    if min(x, y) < 0 or min(width, height) < 1 or x + width > WIDTH or y + height > HEIGHT:
        raise ValueError(f"The inspection zone must fit within {WIDTH} × {HEIGHT} pixels.")
    frames = sorted((p for p in view.glob("*.jpg") if p.stem.isdecimal()), key=lambda p: int(p.stem))
    indices = [int(frame.stem) for frame in frames]
    if len(indices) < 3 or any(b != a + 1 for a, b in zip(indices, indices[1:])):
        raise ValueError("Provide a complete camera view with consecutive recorded frame numbers.")
    present = []
    centered = []
    for i, frame in enumerate(frames):
        mask = region_mask(frame.with_name(frame.stem + "_bg.png"), zone)
        if mask.any():
            present.append(i)
            if not mask[[0, -1], :].any() and not mask[:, [0, -1]].any():
                centered.append(indices[i])
    if not present or present[0] == 0 or present[-1] == len(frames) - 1:
        raise ValueError("Choose a zone with the object visible during the passage and clear at both ends.")
    if not centered:
        raise ValueError("The object never fits fully inside the inspection zone.")

    defect_frames = []
    for i in range(present[0], present[-1] + 1):
        mask = frames[i].with_suffix(".png")
        if mask.is_file() and region_mask(mask, zone).any():
            defect_frames.append(indices[i])
    part_id = f"{view.parent.name}/{view.name}"
    labels = [{"id": part_id, "start": (present[0] + BOOKEND_FRAMES) / FPS,
               "end": (present[-1] + BOOKEND_FRAMES + 1) / FPS,
               "expected": "reject" if defect_frames else "accept"}]
    provenance = {"dataset": "ConveyorAD", "source": SOURCE, "license": "CC BY 4.0",
                  "view": view.as_posix(), "sourceFrames": indices, "fps": FPS,
                  "repeatedBookendFramesPerSide": BOOKEND_FRAMES,
                  "fullyVisibleSourceFrames": centered,
                  "zone": dict(x=x, y=y, width=width, height=height), "visibleDefectFrames": defect_frames}

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        package = Path(temp) / "replay"
        package.mkdir()
        writer = imageio_ffmpeg.write_frames(str(package / "clip.mp4"), (WIDTH, HEIGHT), fps=FPS,
                                             codec="libx264", macro_block_size=1,
                                             output_params=["-movflags", "+faststart"])
        writer.send(None)
        try:
            for frame in [frames[0]] * BOOKEND_FRAMES + frames + [frames[-1]] * BOOKEND_FRAMES:
                image = read(frame, cv2.IMREAD_COLOR)
                resized = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                writer.send(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        finally:
            writer.close()
        (package / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
        (package / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        package.rename(output)
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", type=Path, help="A camera directory with frames and object masks")
    parser.add_argument("output", type=Path, help="New output directory for clip and labels")
    parser.add_argument("--zone", nargs=4, type=int, required=True, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.view, args.output, args.zone), indent=2))
