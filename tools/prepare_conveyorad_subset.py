"""Download and prepare the pinned ConveyorAD capture subset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.request import urlopen

from tools.prepare_conveyorad import SOURCE, prepare

REVISION = "a8cd1244a37ad4bd9c70a01d5d2eccb8da8ddaf4"
API = "https://huggingface.co/api/datasets/ALeclerc/ConveyorAD"
SELECTION = (
    ("development", None, "connector/OK/nominal/exp_20250812_151743/camera_0"),
    ("holdout", "1", "connector/NOK/nominal/1/exp_20250812_152819/camera_0"),
    ("holdout", "4", "connector/NOK/closed_shutter/4/exp_20250812_154421/camera_0"),
    ("holdout", "7/8", "connector/NOK/inc_speed/8/exp_20250812_155511/camera_0"),
)
DEVELOPMENT = (
    SELECTION[0],
    ("development", None, "connector/OK/closed_shutter/exp_20250812_154203/camera_0"),
    ("development", None, "connector/OK/inc_speed/exp_20250812_155644/camera_0"),
)
FOLLOWUP = (
    ("holdout", "5", "connector/NOK/nominal/5/exp_20250812_153210/camera_0"),
    ("holdout", "2", "connector/NOK/closed_shutter/2/exp_20250812_154632/camera_0"),
)
FRAME_FILE = re.compile(r"\d+(?:\.jpg|\.png|_bg\.png)")


def fetch(root, entry):
    relative = entry["path"]
    destination = root / relative
    if destination.is_file() and destination.stat().st_size == entry["size"]:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{SOURCE}/resolve/{REVISION}/{relative}", timeout=45) as response:
        data = response.read()
    if len(data) != entry["size"]:
        raise ValueError(f"Incomplete download: {relative}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(destination)


def build(root, output, zone, download, selection=SELECTION):
    output.mkdir(parents=True)
    entries = []
    for split, part_id, relative in selection:
        view = root / relative
        condition = relative.split("/")[2]
        clip = output / f"{view.parent.name}-{view.name}"
        entry = {"split": split, "physicalPartId": part_id, "condition": condition,
                 "passage": view.parent.name, "camera": view.name, "sourceView": relative}
        print(f"Preparing {entry['passage']} ({condition})", flush=True)
        try:
            if download:
                with urlopen(f"{API}/tree/{REVISION}/{relative}", timeout=45) as response:
                    files = json.load(response)
                frames = [item for item in files if FRAME_FILE.fullmatch(Path(item["path"]).name)]
                if not frames:
                    raise ValueError("The pinned view contains no supported frame files.")
                with ThreadPoolExecutor(max_workers=8) as executor:
                    list(executor.map(lambda item: fetch(root, item), frames))
            entry["sourceFrames"] = sorted(int(p.stem) for p in view.glob("*.jpg") if p.stem.isdecimal())
            entry["expectedPassages"] = prepare(view, clip, zone)
            entry["package"] = clip.name
        except (OSError, ValueError) as error:
            entry["exclusion"] = str(error)
        entries.append(entry)
    manifest = {"dataset": "ConveyorAD", "source": SOURCE, "revision": REVISION,
                "license": "CC BY 4.0", "zone": list(zone), "views": entries}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return sum("package" in entry for entry in entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Source frame download/cache directory")
    parser.add_argument("output", type=Path, help="New output directory for replay packages and manifest")
    parser.add_argument("--zone", nargs=4, type=int, default=(90, 35, 80, 90), metavar=("X", "Y", "W", "H"))
    parser.add_argument("--download", action="store_true", help="Fetch the selected views from the pinned revision")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--development", action="store_true", help="Use nominal, low-light, and fast development clips")
    subset.add_argument("--followup", action="store_true", help="Use the fresh nominal and low-light holdout clips")
    args = parser.parse_args()
    selection = DEVELOPMENT if args.development else SELECTION
    if args.followup:
        selection = FOLLOWUP
    count = build(args.root, args.output, args.zone, args.download, selection)
    print(f"Prepared {count}/{len(selection)} views. See {args.output / 'manifest.json'} for coverage.")
    raise SystemExit(0 if count == len(selection) else 1)
