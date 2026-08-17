# LineSight QC

## Project layout

| Folder | Contents |
|---|---|
| [`station/`](station/) | FastAPI routes, ONNX inference, SQLite storage, authentication, and backup. |
| [`web/`](web/) | Browser UI, inspection viewer, and conveyor replay. |
| [`tools/`](tools/) | Dataset adapters, model training, evaluation, and demo preparation. |
| [`tests/`](tests/) | Python integration tests and JavaScript replay tests. |
| [`docs/`](docs/) | [Current roadmap](docs/complete-app-plan.md), [original plan](docs/plan.md), [Phase 1 map](docs/phase-1-map.md), and [project brief](docs/project.md). |
| `data/` and `models/` | Local datasets, reports, demo media, backups, and checkpoints. These directories are ignored by Git. |

Run the commands in this README from the repository root. The hosted station serves the browser UI and API together. Open [the default station](http://localhost:8000/) or [its API reference](http://localhost:8000/docs) after launching Compose.

## Quick start with Docker Compose

From the project directory, run:

    docker compose up --build -d

Open http://localhost:8000. The build creates a small ONNX model for the built-in synthetic panel samples. It needs no dataset, pretrained checkpoint, or Python installation on the host.

1. In **Station**, find **Batch controls**, then click **Start demo batch** and **Replay demo samples**. Eight repeatable samples go through the same inspection API as uploads.
2. Open **Review** and select a rejected item. Compare the frame and mask, enter a reviewer, and record a false rejection or confirmed defect.
3. Return to **Station** and click **Finish active batch**. Open **Batches**, load that batch in **Batch quality report**, and print or download its CSV.
4. Run **docker compose restart station**, reopen the station, and select the same batch to verify its records persisted.

Each demo batch has one capture ID per sample. Replaying a batch after a break fills unfinished captures without adding duplicate rows. Start a new demo batch to run a fresh inspection. The bundled model demonstrates the station workflow on generated panels. Real-image evaluation and its limitations are documented below.

To compare inspection settings, open **Recipes**, load a saved recipe, adjust the threshold or region, and select a batch of the same product. **Preview draft** re-evaluates up to 50 recent captures and lists the changed decisions, their saved images, and any human reviews. Click **Save recipe version** when you want to publish the draft for use in a new batch.

The Compose volume **station-data** holds the SQLite database, inspection images and masks, and any evaluation reports you import. Database schema migrations run automatically at startup. Use **docker compose down** to stop the service and keep your records.

### Troubleshooting and custom models

- Use **docker compose ps** and **docker compose logs station** to check startup. **Refresh model** updates the detector readiness message. The station can load even when the model cannot.
- If port 8000 is occupied, set **LINESIGHT_PORT** in your shell or local .env file and open that port. The service binds to localhost.
- To replace the demo model, put an exported checkpoint in the project's models folder. Set **MODEL_PATH=/models/your-model.onnx** and **MODEL_THRESHOLD** to its calibrated threshold in .env, then run the same launch command. **MODEL_NAME** is an optional display name. Compose mounts the models folder read-only and keeps station data in the same volume. Create a recipe for the new model. An existing open batch still requires the model version it pinned when started.
- To run the complete automated release suite, install the development dependencies described below and run **python -m unittest discover**.

### Verify an isolated baseline

Use a new Compose project and a free port to avoid reusing existing station data. In PowerShell, run:

    $env:LINESIGHT_PORT = '18080'
    docker compose -p linesight-baseline up --build -d --wait
    Invoke-RestMethod http://127.0.0.1:18080/health

Expect `ready: true`, model name `panel-reference`, a model version, and a demo recipe ID. Run the demo workflow above at port 18080. Replay the same open batch a second time and verify its count stays at eight. Record the batch ID, model version, and report totals. Restart with `docker compose -p linesight-baseline restart station`, then reopen the report and verify that the original images, masks, and review are still available. Stop the isolated project with `docker compose -p linesight-baseline down` to retain its data volume.

## Back up and restore a station

The backup command snapshots SQLite and includes the original images, frames, masks, heatmaps, published evaluations, and the active ONNX checkpoint. Pass `--model` for any older checkpoints you want to include. The command lists referenced model versions it could not include. Finished batches remain readable with their original model metadata even if a checkpoint is unavailable.

From the project directory in PowerShell, back up the running station to a new archive. Add `-p <project>` to the Compose commands if the station uses a custom project name.

    New-Item -ItemType Directory -Force data/backups | Out-Null
    docker compose exec -T station python -m station.station_backup backup /station-data/station-backup.zip
    docker compose cp station:/station-data/station-backup.zip data/backups/station-backup.zip

Restore into a separate Compose project and fresh directory. Choose a different local port from the source station. The command checks file paths, checksums, database integrity, and inspection artifacts before publishing the restored directory.

    $archive = (Resolve-Path data/backups/station-backup.zip).Path
    docker compose -p linesight-recovered run --rm --no-deps -v "${archive}:/backup.zip:ro" station python -m station.station_backup restore /backup.zip /station-data/restored
    $env:LINESIGHT_DATA_DIR = '/station-data/restored'
    $env:LINESIGHT_PORT = '18082'
    docker compose -p linesight-recovered up -d --wait

Use **Batches** at the restored station to verify a report and its linked evidence. For a custom model, set `MODEL_PATH` to `/station-data/restored/checkpoints/<full-sha256>.onnx` or the original mounted model path. Set `MODEL_THRESHOLD` from the calibrated recipe if standalone inference is needed. Keep the archive outside the source volume so it remains available if that volume is lost.

## Browser-only preview

Open [web/index.html](web/index.html) in a desktop browser. The inspection console runs locally without installation. The first panel contains a scratch. Switch between Original, Heatmap and Segmentation to see which pixels triggered rejection. Start the conveyor, watch the pass rate change, pause, and export the session CSV. Run comparison to measure both detectors on your machine.

## Run a managed station

The local demo starts without accounts. To enable managed access, build the station, create an administrator from the machine that runs Docker, and launch with sign-in enabled. Enter a password of at least 15 characters when prompted. The commands below use a separate Compose project and port.

    $env:LINESIGHT_AUTH = '1'
    $env:LINESIGHT_PORT = '18083'
    docker compose -p linesight-managed build
    docker compose -p linesight-managed run --rm --no-deps station python -m station.station_auth station-admin admin
    docker compose -p linesight-managed up -d --wait

Provision other users with the same account command and the `operator` or `reviewer` role. Use `--reset` to change an existing account's role or password and revoke its sessions. A station with accounts requires sign-in on subsequent starts. Docker Compose binds the app to localhost.

| Role | Access |
|---|---|
| Operator | Run and finish batches, inspect parts, and read reports and saved evidence. |
| Reviewer | Read results, submit defect reviews, preview draft recipes, and publish recipe versions. |
| Admin | Perform both workflows and open the Audit view. Account provisioning runs from the station command line. |

Managed writes use the signed-in account as the operator or reviewer identity. The Audit view shows the most recent account changes, batch starts and finishes, recipe publications, and review submissions. Restore preserves accounts and audit history and requires a fresh sign-in.

### Deploy or roll back a model

Put a self-contained ONNX checkpoint in `models/` and open **Models** as an administrator. Finish any open batches, select the checkpoint, and enter its calibrated threshold if available. **Deploy model** checks the station input and score-map output before switching. Publish a recipe for that version before starting a new batch.

**Roll back** reactivates the previous checkpoint and its recorded threshold. Both operations are audited. A managed deployment takes precedence over the initial `MODEL_PATH` on later starts. The station keeps copies of the deployed checkpoints in its data volume, and station backups include those copies and the active and previous selections. A single station serves one active model at a time, so finish open batches before switching. Finished batches retain their original recipes and results.

## Check station diagnostics

Open **Diagnostics** in the served app to check the deployed model, free space on the station volume, database readability, and the most recent saved inspection. Camera and replay status and the last capture error refer to the current browser tab. If a save reports full storage, free space and retry the capture from Station.

## Inspecting real products

Fixture the camera and keep framing, focus, illumination and part orientation consistent. For browser detectors, select defect-free reference photos of the same part. Upload a test photo or start the live camera after granting permission. In a saved batch, use **Capture part** once per physical part. Outside a batch, live camera mode samples roughly once per second and records the results in session history. Those counts represent frames. The browser shows the latest 30 session records. Export them before closing.

Both browser detectors resize to 256 × 160 grayscale and compare each pixel against its normal-reference mean. One normalizes by local training variation, the other uses a fixed scale. A five-pixel neighborhood suppresses noise. Eight pixels above threshold trigger rejection. The displayed anomaly score is the eighth-highest pixel score. The heatmap shows residual strength and the segmentation view shows the decision mask. Shape and intensity heuristics assign scratch-like, crack-like and dent-like signatures. Other deviations can be rejected without a known class. Adjusting the detector or threshold affects subsequent inspections.

### Conveyor video replay

Start a saved batch with a ready ONNX recipe. Under **Station → Conveyor video replay**, choose a browser-supported MP4 or WebM clip under 100 MiB. Use a fixed camera and lighting, an empty first frame, one fully visible part at a time in the recipe's inspection region, and at least two empty samples between parts. Replay samples the clip at 10 Hz. Leave enough empty belt at the end to close the last passage.

The station selects a sharp frame from each completed passage and stores its video timestamp in the inspection details and batch CSV. Pause and resume keep the current position. Restarting the same clip in the same batch reuses capture IDs. The progress line counts accepted-for-inspection passages and passages without a usable frame. View the model's accept or reject decisions in the batch report.

To validate a labeled clip, choose its JSON file in **Expected passages** before starting replay. Each entry describes the time window in which one physical part is visible in the inspection zone. Times are seconds from the beginning of the clip. IDs must be unique, windows cannot overlap, and the end time is excluded from the window.

```json
[
  {"id": "part-1", "start": 0.6, "end": 1.85, "expected": "accept"},
  {"id": "part-2", "start": 2.65, "end": 3.9, "expected": "reject"}
]
```

When replay finishes, the comparison matches each expected part with the first saved capture in its window. It lists missed passages, extra captures, duplicate captures, false rejects, and missed defects separately. A skipped passage counts as missed when its window has no saved capture. Download the comparison JSON to retain the expected windows, all observed captures, and the clip checksum. Batch reports continue to use saved inspections and human reviews.

### Produce a pilot replay scorecard

Before collecting pilot clips, record the camera setup, lighting, part lots, belt speeds, and defect coverage in a copy of the [example protocol](docs/pilot-protocol.example.json). Set sample minimums and error limits with the quality team. The example thresholds exercise the simulated demo. Use `source: recorded` for footage from a physical conveyor.

Label expected decisions from manual inspection before running the model. Give each physical part a unique ID across the clips. Add an optional `defect` field to an expected reject to get a breakdown by defect type. Replay each clip with the same published recipe and download its comparison JSON.

    python -m tools.pilot_report docs/pilot-protocol.example.json data/screw-demo/observed.json --output data/screw-demo/pilot-scorecard.json

List multiple comparison JSON files to combine distinct clips. The scorecard recomputes its counts and includes the inspection IDs behind mismatches. It counts accepted defective parts and uncaptured defective parts separately and includes both in **defects without rejection**. The p95 value is model inference time and includes its sample count. Verify live capture-to-decision timing separately on the intended hardware.

### Measure live camera timing

Start a saved batch, start the live camera, and use **Capture part** once per physical part. The app measures from the browser snapshot through rendering the result, including encoding, the inspection request, and decoding the returned images. **Batch quality report** shows timing coverage and p95. The inspection detail and CSV contain the measurement for each timed capture. Retried captures and older records can have blank timing fields.

Use this measurement to check inspection response times on the intended station. Hardware trigger timing and downstream sorting delays require separate measurements.

To match the automated result with manual QC, enter the sticker or scanner ID in **Physical part ID** before clicking **Capture part**. The station allows each ID once per batch, trims surrounding whitespace, and matches IDs case-sensitively. Use the same ID in the manual pilot log. The saved inspection and batch CSV include the ID, and **Batches** can search for an exact ID. The field is optional for routine captures.

### Compare a manual QC log

In **Batches → Manual QC comparison**, choose the batch and upload a UTF-8 CSV. Use `accept` or `reject` for the manual verdict. The optional `defect` column describes manual rejects. Each ID can appear once in the log.

```csv
physical_part_id,manual_decision,defect
PILOT-PART-001,accept,
PILOT-PART-002,reject,Thread damage
```

The comparison uses the original automated decisions from saved camera captures. It reports disagreements and missing matches separately, including camera captures without part IDs. Open the linked inspection to view its evidence and download the comparison JSON for the pilot record. The comparison itself leaves the batch and its reviews unchanged. Managed stations give this workflow to reviewers and administrators.

### Produce a camera pilot scorecard

Set sample minimums, allowed error rates, minimum timing coverage, and a snapshot-to-result p95 limit before collecting pilot data. Start with a copy of the [example camera protocol](docs/camera-pilot-protocol.example.json). Its thresholds are for software verification with a simulated camera.

Finish each camera batch, compare its independent manual log, and download the comparison JSON. Use one comparison per batch from the same station and unique physical part IDs across the pilot. Combine only batches with the same recipe snapshot.

    python -m tools.camera_pilot_report docs/camera-pilot-protocol.example.json data/camera-pilot-comparison-batch-9.json --output data/camera-pilot-scorecard-run.json

The scorecard checks missed captures, unreconciled captures, false rejects, defective parts without an automated reject, sample counts, and timing. It distinguishes a failed target from insufficient evidence. Export comparisons again after finishing older batches if their files lack the batch completion timestamp. The timing check uses browser snapshot-to-result measurements. Measure physical trigger and sorting delays separately on the conveyor.

### Replay a public ConveyorAD passage

Download one camera directory from [ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD), including the numbered JPEGs, `_bg.png` object masks, and any anomaly masks. Install `imageio-ffmpeg` alongside the normal Python runtime dependencies. Choose a zone that is clear on the first and last frame and fully contains the connector during the passage. The following zone fits the nominal `exp_20250812_151743` passage from camera 0.

    python -m tools.prepare_conveyorad data/conveyorad/connector/OK/nominal/exp_20250812_151743/camera_0 data/conveyorad/nominal-camera-0 --zone 90 35 80 90

The adapter writes `clip.mp4`, `labels.json`, and `provenance.json`. It keeps the 15 fps recording order and repeats four recorded bookend frames per side so replay has time to establish the background and close the passage. The expected decision uses anomalies visible in the selected view and zone. Configure a benchmark recipe with the same inspection zone, then load both output files in **Conveyor video replay**. ConveyorAD contains connectors. This check validates the capture and reporting workflow with real belt motion, while screw defect performance requires labeled screw footage.

Use a fresh batch when comparing replays made before and after a tracker revision. Replay capture IDs are stable for the same clip and tracker revision. The connected-region tracker ignores isolated foreground noise and skips passages where it finds two similarly sized foreground objects.

## Benchmark

The offline comparison uses separate seeds for training and evaluation. It evaluates 30 clean and 30 defective synthetic panels, covering scratches, cracks, dents and irregular inclusions. AUROC ranks defective versus normal panels, IoU measures foreground overlap, pixel accuracy includes background, and false rejection measures rejected clean panels. Latency times the detector on the local device. These measurements characterize the generator only.

## Learned models and ONNX inference

For model development use Python 3.11 in a virtual environment. Install the runtime and training dependencies:

    pip install -r requirements.txt
    pip install torch==2.7.1 onnx==1.18.0

Train a nearest-neighbor patch detector with **only normal training images**, or a compact U-Net with annotated training images:

    python -m tools.train patch data/train/good patch.onnx
    python -m tools.train unet data/train/images unet.onnx --masks data/train/masks --epochs 20

For U-Net, masks mirror the image tree with .png extensions. Foreground is nonzero. Normal images need all-zero masks. Split by physical part or acquisition batch before training. MVTec AD provides category-specific normal training images and defect masks for evaluation. Preserve its test split. For supervised experiments prepare a separate labeled training split. With VisA use its image labels and available pixel annotations. NEU classification images require separate mask annotation for U-Net. Datasets and pretrained weights are supplied by the operator.

The patch model uses pooled grayscale patch descriptors and a sampled normal memory bank. It is a lightweight nearest-neighbor baseline. The U-Net learns supervised binary masks. Each exports a fixed-shape ONNX score map. Select a model-specific threshold on validation data and freeze it before testing. Threshold units differ between the browser detectors, patch distances and U-Net outputs.

### Serving a model

PowerShell:

    $env:MODEL_PATH=(Resolve-Path patch.onnx).Path
    $env:MODEL_THRESHOLD="0.12"
    python -m uvicorn station.server:app --host 127.0.0.1 --port 8000

Visit http://localhost:8000 for the offline-capable dashboard or http://localhost:8000/docs for interactive model inspection. POST an image to the model API. Replace the example threshold with the value selected during calibration.

    curl.exe -F "image=@panel.png" "http://localhost:8000/inspect?threshold=0.12"

Select **Deployed ONNX model** in the station. Model health displays its name and version. Enter the threshold you calibrated or set MODEL_THRESHOLD before launch. Upload a panel, replay the conveyor, or capture camera frames through the same ONNX inspection API. Switch overlays to compare the inspected grayscale image, score heatmap, and decision mask. Browser residual detectors remain available offline.

GET /health reports model readiness. POST /inspect returns the decision, model identity, applied threshold, peak score, pixel count, latency, and base64 PNGs for the exact input frame, mask, and heatmap. Uploads are limited to 10 MiB. Failed inputs can be retried in the station. MODEL_NAME and MODEL_VERSION optionally override the model filename and artifact hash. For Docker, place the model in a local models folder:

    docker build -t linesight-qc .
    docker run --rm -p 127.0.0.1:8000:8000 -v "${PWD}/models:/models:ro" -e MODEL_PATH=/models/patch.onnx -e LINESIGHT_MODEL_DIR=/models linesight-qc

## Deployment scope

The delivered reject signal is a software decision. Factory integration requires validation on representative lots, part triggering, PLC communication, reject timing, and confirmation that the correct physical part was removed. The repository includes the two browser baselines, patch-distance training, and U-Net training. YOLO, full PatchCore, EfficientAD, TensorRT and C++ are additional implementation options from the original brief.

## Phase 1 integration tests

With the runtime dependencies installed, install onnx and httpx, then run:

    python -m unittest tests.test_phase1

The test creates a temporary identity model to verify ONNX execution, the decision rule, exact mask alignment, model health, and invalid upload handling. It does not measure defect-detection accuracy.

## Phase 2 · Recipes, batches, and saved inspections

Start the station with a deployed ONNX model. In **Recipes and batches**, enter a product, select the installed model, and save a threshold, minimum defect area, and region in 256 × 160 frame coordinates. Select an existing recipe to load its settings into the editor. Saving under the same product creates a new version.

Start a batch with a unique number and an operator identifier. The batch pins its recipe version and model. Upload a test image or run conveyor replay to save inspections. For a live camera, click **Capture part** once per part. Outside a batch, timed camera sampling and browser detectors remain available for previews. **Return to standalone** leaves the batch open for later resumption. **Finish active batch** closes it to new captures.

Use **Inspection explorer** to search by batch, UTC date, decision, and defect type. Open a record to see the inspected frame, mask, recipe version, and model settings, or download the original capture. Inference returns an unclassified anomaly for rejected parts because the deployed models output a score map. Batch retries reuse the same capture ID.

The database and image files live in data/station by default. Back up that whole directory together while the service is stopped. For Docker, persist both using a named volume:

    docker run --rm -p 127.0.0.1:8000:8000 -v "${PWD}/models:/models:ro" -v linesight-data:/station-data -e LINESIGHT_DATA_DIR=/station-data -e MODEL_PATH=/models/patch.onnx -e LINESIGHT_MODEL_DIR=/models linesight-qc

Run the restart, region, and duplicate capture checks alongside the Phase 1 tests:

    python -m unittest tests.test_phase1 tests.test_phase2

## Phase 3 · Defect review and quality reports

Use **Defect review queue** to find rejected inspections and borderline scores within 10% of the inspection threshold. **Sampled accepts** selects the first accepted part and every fifth accepted part after it in each batch. The queue defaults to pending items. Use the status filter to revisit reviewed items.

Open an inspection from the queue or explorer. Use **Zoom** and **Show mask** to inspect the saved images. Select a disposition and enter a reviewer name. An automated reject can be confirmed or marked as a false rejection. An automated accept can be marked acceptable or as a missed defect. Select a defect type when confirming or finding a defect. Corrections append to review history, and the latest disposition drives the report.

Open **Batch quality report** and select a batch. It shows automated decisions separately from review outcomes and includes representative images. Outstanding reviews count unreviewed rejects, borderline cases, and sampled accepts, with overlaps counted once. Use **Print report** to print or save a PDF with your browser. **Download CSV** exports each original automated decision with its latest review.

Run the review and report checks with the inspection and batch tests:

    python -m unittest tests.test_phase1 tests.test_phase2 tests.test_phase3

## Phase 4 · Evaluate on labeled product images

Install the Python runtime and training dependencies above and make Node.js available. For MVTec AD, download and extract one category with train, test, and ground_truth folders. The [official MVTec AD dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) documents the dataset and its CC BY-NC-SA 4.0 terms. Keep the dataset, trained model, and image-bearing evaluation results in the ignored local directories.

    python -m tools.prepare_mvtec data/mvtec/metal_nut --validation-count 20
    python -m tools.train patch data/mvtec/metal_nut models/metal-nut-patch.onnx --manifest data/mvtec/metal_nut/manifest.json
    python -m tools.evaluate data/mvtec/metal_nut/manifest.json --model models/metal-nut-patch.onnx

The manifest stores dataset name, category, source, split ID, and image rows. Each row uses paths relative to the manifest and has a split (train, validation, or test), a defect label (good for normal images), and a mask path for defective images. Supply a group ID for captures of the same physical part or acquisition batch. A group or an identical image cannot cross splits. The MVTec adapter holds out normal training images for calibration and preserves the provided test split. For an optional supervised comparison, train U-Net using labeled train images and corresponding masks, then pass its checkpoint as a second --model argument.

Calibration uses only validation normals and targets a 5% false-reject rate by default. The evaluator freezes that threshold and uses the eighth-highest pixel score for each detector so AUROC and the eight-pixel decision rule use the same ranking. The browser engine is executed under Node.js on the same 256 × 160 grayscale frames as the ONNX models. Mask IoU is pooled across test pixels. Reports include mean and p95 detector latency, sample counts, checkpoint hashes, manifest and data fingerprint, and up to four examples per failure group per detector.

Open **Dataset evaluation** in the served station to compare saved runs and view input, ground truth, and predicted masks. Results default to data/station/evaluations. With custom station storage, pass its evaluations subdirectory via --output. With Docker, place the run directory under evaluations in the mounted station data directory.

### MVTec AD screw benchmark

Extract the dedicated Screw category into `data/mvtec/screw`, with `train`, `test`, and `ground_truth` directly below it. The local benchmark used the [public MVTec AD mirror](https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/screw) and retained the original dataset license. Use Node.js and the project runtime dependencies plus the Python `onnx` package. The NumPy patch exporter uses a fixed random seed and needs no PyTorch install.

    python -m tools.prepare_mvtec data/mvtec/screw --validation-count 40
    python -m tools.train_patch data/mvtec/screw/manifest.json models/screw-patch.onnx
    python -m tools.evaluate data/mvtec/screw/manifest.json --model models/screw-patch.onnx

The report compares the patch model and both browser methods on the same official test split. It shows missed defects by type and representative annotated images. When checking inference through the station, use the ONNX threshold from the saved report, the full 256 × 160 inspection region, and eight minimum defect pixels.

The local run `6d0b2f94d5d541d981daef5947184d0b` used 280 normal training images, 40 calibration normals, and 41 normal and 119 defective test images. The 5% false-reject target was applied only to calibration images. ONNX inference ran on the Docker CPU runtime.

| Detector | AUROC | Mask IoU | False rejects / 41 | Missed defects / 119 |
|---|---:|---:|---:|---:|
| Standardized residual | 0.472 | 0.0097 | 8 | 98 |
| Absolute residual | 0.150 | 0.0008 | 9 | 112 |
| ONNX patch distance | 0.959 | 0.0000 | 0 | 119 |

The patch model showed stronger image ranking. Its calibrated threshold of `0.9441983103752136` missed every test defect, so the checkpoint is for benchmark use.

### Compare a pretrained feature detector

Download the [SqueezeNet 1.1 ONNX Model Zoo checkpoint](https://huggingface.co/onnxmodelzoo/squeezenet1.1-7/blob/main/squeezenet1.1-7.onnx) to `models/squeezenet1.1-7.onnx`. Its SHA-256 is `1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088`. The trainer uses the second Fire module as a frozen feature extractor and fits its patch bank on the same normal training images. The exported ONNX model accepts the station's grayscale input and embeds preprocessing and the fitted bank.

    python -m tools.train_features data/mvtec/screw/manifest.json models/squeezenet1.1-7.onnx models/screw-squeezenet.onnx
    python -m tools.evaluate data/mvtec/screw/manifest.json --model models/screw-patch.onnx --model models/screw-squeezenet.onnx

Comparison run `a52165a4d73944c1bc38bdc39a2b143c` used the same split and calibrated each model on the 40 normal validation images. Both ONNX candidates rejected 2 of those 40 images. On the official test set, SqueezeNet reached AUROC 0.476 and mask IoU 0.00036. It detected 10 of 119 defects at threshold `0.8265760540962219`, with 1 false reject out of 41 good screws. The grayscale patch model ranked defects better but detected zero at its frozen threshold. Collect representative labeled validation images and investigate screw alignment and the visibility of small defects before selecting a conveyor recipe.

### Run the camera-free screw demo

Prepare the local demo package from the Screw category, a trained checkpoint, and the report that evaluated that exact checkpoint. Use the Python runtime dependencies plus `imageio-ffmpeg`. The example uses the SqueezeNet comparison run above. Substitute your own report path if you reran the comparison.

    python -m tools.prepare_screw_demo data/mvtec/screw models/screw-squeezenet.onnx data/station/evaluations/a52165a4d73944c1bc38bdc39a2b143c/report.json data/screw-demo

The package contains a simulated belt clip made from three held-out screw photographs, expected labels, the checkpoint, its calibrated threshold, and attribution. The MVTec license applies to the source material. Use this demo to exercise the workflow and examine model errors. Production validation requires footage from the intended station.

    $env:LINESIGHT_PORT = '18085'
    docker compose --env-file data/screw-demo/demo.env -f compose.yaml -f compose.screw-demo.yaml -p linesight-screw-demo up --build -d --wait

Open **Station** at `http://localhost:18085` and click **Run screw replay demo**. The station creates a batch and loads the clip and labels. When replay finishes, download the expected-versus-actual JSON and open a saved inspection. Submit a review if desired, then finish the batch and export its report under **Batches**. The screw demo uses its own Compose volume.

### Local MVTec AD metal nut result

This run used 40 normal images for training, 20 for normal-only calibration, and the full official test split of 22 normal and 93 defective images. The training count is a local subset. The reported operating points are unsuitable for production given the missed-defect counts.

| Detector | AUROC | Mask IoU | False rejects / 22 | Missed defects / 93 |
|---|---:|---:|---:|---:|
| Standardized residual | 0.556 | 0.0220 | 4 | 58 |
| Absolute residual | 0.381 | 0.0002 | 6 | 76 |
| ONNX patch distance | 0.317 | 0.0004 | 11 | 74 |

Run the full Python and browser replay test suites with:

    python -m unittest discover
    node --test tests/test_video_replay.cjs
