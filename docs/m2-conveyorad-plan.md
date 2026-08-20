# M2 screw detection and ConveyorAD replay plan

Train the screw defect models on M2 images and validate the capture workflow on ConveyorAD. Bring the two workflows together on independently labeled footage from the intended screw station. Until that final test, report image classification and conveyor capture as separate results.

| Source | Input | Workstream |
|---|---|---|
| [M2 Screw Defect Detection](https://data.mendeley.com/datasets/2y6mcsyrpy/1) | 5,536 still images, split by head or body and labeled `OK` or `NG`. CC BY 4.0. | Train and compare separate head and thread classifiers. |
| [ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD) | Annotated moving-belt connector sequences with synchronized views and object masks. CC BY 4.0. | Test part detection, capture timing, frame selection, and duplicates on real conveyor motion. |

## Phase 1 · Prepare reproducible datasets

- Download M2 into `data/m2-screw/`. Record the DOI, dataset version, attribution, file inventory, and checksums. Check that the source `Body` and `Head` train and test folders match the published counts. Check that images decode and that labels map consistently from `OK` and `NG` to accept and reject.
- Build an M2 classification manifest with image path, view, label, and split. Take validation images from the supplied training folders and keep the supplied test folders held out. Group images by physical screw where identifiers exist. Check for exact duplicate files across splits and document any limits on verifying physical identities.
- Download a small, documented ConveyorAD subset into `data/conveyorad/`. Include nominal clips and representative speed or lighting variations. Use the existing nominal camera-0 clip for development. Reserve different physical connectors for the final replay benchmark. Record each passage, camera, recording condition, and all source frame IDs.

**Done when**  Two reproducible manifests identify every example used, which split it belongs to, and its source. Dataset files and trained weights stay in the local data and model directories.

## Phase 2 · Train and compare M2 classifiers

- Train a simple baseline per view and a pretrained-feature classifier per view. Start with separate models for head and thread because the defect cues and crops differ. Use the same split for both approaches and save the preprocessing, random seed, model version, and training configuration.
- Choose a threshold per view using validation data. Record validation sample counts and the tradeoff between missed defects and false rejects. Freeze the architecture, preprocessing, and thresholds before running the supplied test sets. If a candidate underperforms, record the failure and reserve fresh data to verify subsequent changes.
- Report a confusion matrix for each view, including missed defects, false rejects, the denominators for both, and representative errors. Measure latency on the hardware used. Report head and thread performances independently unless the dataset supplies reliable matches between the two views of the same screw.
- Export the selected candidates to ONNX. Use the same input normalization and geometry in the evaluator and station. Compare the exported scores and threshold decisions against the training runtime on the same images.

**Done when**  A repeatable training command produces an evaluated ONNX artifact for each view. The saved report shows whether each candidate meets the validation criteria and where it fails.

## Phase 3 · Benchmark ConveyorAD capture

- Extend the existing `tools/prepare_conveyorad.py` workflow from one clip to the selected subset. Preserve source frame times and derive expected passage windows from the annotated object masks. Keep generated clip provenance and record any skipped views or limits imposed by the adapter, such as the need for clear bookends. Include those exclusions when reporting benchmark coverage.
- Use the nominal development clip to choose the capture zone and tune the tracker. Freeze the tracker settings before replaying the held-out passages. Record the camera view and recording condition for each result. Flag overlapped or unusable captures for follow-up when the tracker has no clean view.
- Check for exactly one saved inspection per expected passage. Measure missed passages, duplicate captures, unexpected captures, unusable frames, and capture timing by condition. Replay a clip twice in the same batch to verify that stable capture IDs prevent duplicate records. Use the existing expected-versus-actual replay export for traceability. Judge the connector benchmark by capture behavior.

**Done when**  A saved replay report covers several held-out connector passages and separates capture errors from defect decisions. The benchmark can be rerun from the recorded inputs and tracker settings.

## Phase 4 · Integrate the screw models and run a supervised pilot

- Add a recipe type for classification. The current station expects a grayscale input with a dense anomaly map, so validate the classifier's input and scalar score separately. Show the view, score, threshold, and decision without inventing a defect overlay. Keep the existing map-based inspection workflow available through its own recipe type. Verify that model deployment, rollback, and batch recipe snapshots work with both result types.
- Start with single-view inspection to verify station integration. If both views are required, associate head and thread captures with the same physical screw. Validate the combined rule on paired captures. Route missing views or uncertain results to manual review.
- Record good and defective screws on the intended camera and belt. Include representative lots, orientations, speeds, lighting, and required views. Pair each physical part ID with an independent manual QC verdict. Keep repeated passes of one screw in the same split, and collect a final holdout after freezing the recipe.
- Set sample minimums and targets for defect misses, false rejects, missed and extra captures, measurement coverage, and p95 response time before testing. Run the station alongside manual QC and use the camera pilot scorecard to evaluate the frozen settings. Measure equipment trigger and response timing on the intended line if automated sorting is planned.

**Done when**  The packaged station reproduces the evaluator's decisions for the same images, and the pilot on the intended screw conveyor meets the agreed targets with traceable inspection evidence.

## Implementation order

1. Implement the M2 importer and inspect the official split, then train and evaluate the first head and thread baselines.
2. Expand the ConveyorAD replay set in parallel with model training. Existing replay and report tools can run this track independently.
3. Integrate the selected classifier artifacts into the station and exercise them with sample images and a camera-free workflow.
4. Collect and evaluate the on-station screw pilot. Use the result to decide whether more training, camera changes, or a revised capture workflow is needed.

## Dataset preparation and capture benchmark commands

Download `BODY.rar` and `HEAD.rar` from Mendeley into `data/m2-screw/`. Verify the archives against the publisher's SHA-256 values and extract them so the dataset root contains `Body` and `Head`. Folder matching is case-insensitive.

| Archive | SHA-256 |
|---|---|
| `BODY.rar` | `e660e1865310715451687db9657af26fd00da1f2fa69f91b10f5de80e17c4022` |
| `HEAD.rar` | `66c9cb4c5f4d19ebe59e634eb716ce85bac6c01a782866e8cb1e3d6469da3416` |

```sh
python -m tools.prepare_m2 data/m2-screw --validation-fraction 0.2 --seed 42
```

The importer writes `manifest.json` in the dataset root. It validates the eight published class counts, decodes images, inventories dimensions and hashes, and checks for duplicates across the official splits. Supply `--part-ids` with a JSON mapping from every relative image path to a verified physical screw ID when that information is available.

The ConveyorAD subset uses camera 0 for the existing nominal development clip and three holdout passages. The holdout contains nominal connector 1, closed-shutter connector 4, and increased-speed connector 8. The dataset identifies connectors 7 and 8 as the same physical object, so they share a physical ID in the manifest. Camera 1 and camera 2 are outside the selected subset. The adapter records any selected view that fails the clear-bookend or full-visibility checks as an exclusion.

```sh
python -m pip install imageio-ffmpeg
python -m tools.prepare_conveyorad_subset data/conveyorad data/conveyorad/m2-capture-subset --download
node tools/benchmark_conveyorad.cjs data/conveyorad/m2-capture-subset data/conveyorad/m2-tracker-report.json
```

Pass the FFmpeg executable as the third argument to the Node command if it is outside `PATH`. The report records capture counts, exclusions, and capture times relative to the mask-derived windows. It runs the station tracker with FFmpeg-decoded frames at 10 samples per second. To verify browser decoding and saved inspections, replay the generated clips in the station with the same zone and export the comparison. Repeat the same clip in the same batch to verify that its saved inspection count stays stable.

### Initial run

All four selected camera views produced replay packages. With the existing tracker and zone, the offline benchmark found one usable capture in both the nominal development clip and the nominal holdout. The closed-shutter and increased-speed holdouts each produced a passage without a usable frame. There were zero duplicate or unexpected captures across the four views. The report is saved locally at `data/conveyorad/m2-tracker-report.json`. Keep these results as the first holdout result. Use separate development clips to investigate the two failures and reserve fresh passages for any subsequent holdout.

The initial M2 archive downloads returned HTTP 403. Before the archives became available, the importer was checked against generated images for deterministic validation and rejection of duplicates spanning official splits. See the official evaluation below for the completed dataset run.

### Train the head and thread classifiers

Install `onnx` alongside the normal Python requirements. Use the same manifest for both candidates and a new output directory for each run.

```sh
python -m tools.train_m2 data/m2-screw/manifest.json models/m2-v1 --backbone models/squeezenet1.1-7.onnx
```

Both candidates fit a class-balanced ridge classifier per view. The baseline uses pooled grayscale intensity. The pretrained candidate uses pooled features from the second SqueezeNet Fire module. Omit `--backbone` for a baseline-only run. Each ONNX artifact takes one `1 × 1 × 160 × 256` grayscale tensor scaled to `[0, 1]` and returns one scalar score. The classifier rejects at or above its saved threshold.

The command writes `validation.json` with the validation tradeoff and candidate selection for each view before evaluating either selected model on test images. Use `--validation-only` during development. The full `report.json` adds per-view test confusion counts, representative errors, CPU inference latency, and the largest ONNX score difference. The run checks score agreement and threshold decisions against the reference calculation. Both candidates passed a generated-image check, including verification that validation-only mode leaves test images unopened.

### Verify capture and deduplication in the browser

Install `playwright-core` and use a disposable local station with an ONNX model loaded and a fresh `LINESIGHT_DATA_DIR`. The verifier uses Edge by default. Set `LINESIGHT_BROWSER_CHANNEL` to another installed Playwright Chromium channel if needed.

```sh
node tools/check_conveyorad_browser.cjs http://127.0.0.1:8767 data/conveyorad/m2-capture-subset data/conveyorad/m2-browser-report.json
```

The verifier creates a batch per replay package and saves the browser's expected-versus-actual comparisons with the station inspection IDs. The two development runs saved the same single inspection in the same batch. On the holdout, the browser saved one nominal inspection and recorded one passage without a usable frame in each of the closed-shutter and increased-speed clips. No duplicate or unexpected captures occurred. These results evaluate connector capture. The deployed screw anomaly model used for this browser check does not supply M2 classifier evidence.

### Diagnose edge rejections and verify a wider camera-0 zone

The development subset reuses the initial nominal clip and adds separate normal passages recorded with the closed shutter and increased belt speed. The diagnostic report compares the station's 10 Hz replay with the 15 fps source rate. It records the ground-truth fully visible frame IDs and the tracker's component size, edge contact, ambiguity, and sharpness for each sampled frame.

```sh
python -m tools.prepare_conveyorad_subset data/conveyorad data/conveyorad/m2-development-diagnostics --development --download
node tools/benchmark_conveyorad.cjs data/conveyorad/m2-development-diagnostics data/conveyorad/m2-development-report.json --diagnostics
python -m tools.prepare_conveyorad_subset data/conveyorad data/conveyorad/m2-development-wide --development --zone 84 29 92 102
node tools/benchmark_conveyorad.cjs data/conveyorad/m2-development-wide data/conveyorad/m2-development-wide-report.json --diagnostics
```

With the original zone, the reduced-lighting and increased-speed passages were detected, but the foreground component touched a zone edge even on frames where the annotation mask fit fully inside. Both cases reproduced at 10 Hz and 15 fps. The wider zone `(84, 29, 92, 102)` produced one usable capture per development clip at both rates. The nominal clip also captured once in both zones. The station tracker and its 10 Hz replay behavior are unchanged.

Freeze the wider zone before running the follow-up subset. It uses nominal connector 5 and closed-shutter connector 2, which are separate from the initial holdout connectors. ConveyorAD's labeled fast defective passages all use connector 8, already in the initial holdout. The normal fast passage is development data, so the follow-up has no independently held-out fast result.

```sh
python -m tools.prepare_conveyorad_subset data/conveyorad data/conveyorad/m2-followup --followup --download --zone 84 29 92 102
node tools/benchmark_conveyorad.cjs data/conveyorad/m2-followup data/conveyorad/m2-followup-tracker-report.json
node tools/check_conveyorad_browser.cjs http://127.0.0.1:8767 data/conveyorad/m2-followup data/conveyorad/m2-followup-browser-report.json
```

The wider zone saved one inspection per development clip in Edge. Each same-batch repeat returned its original inspection ID. On the fresh holdout, Edge and the offline tracker captured both passages, with captures at 1.5 s for nominal and 1.4 s for closed shutter. Both runs had zero missed, duplicate, or unexpected captures. The original offline benchmark also reproduced byte-for-byte when run with the original zone. Keep the original and wider-zone results as separate benchmark runs.

### Run a single screw view in the station

After evaluating the official images, copy the selected `head` or `thread` ONNX artifact into the station model directory. Deploy it from **Models** with a managed administrator account, or set `MODEL_PATH` when starting a disposable station. The artifact declares its result type, screw view, and validation threshold. The station uses that threshold by default and publishes it in model health. A recipe snapshots the view, model version, and threshold for each new batch. Finish open batches before changing or rolling back the model.

In **Recipes**, save a recipe for the deployed classifier and the intended screw view. The capture zone controls passage tracking in video replay. The classifier scores the entire prepared grayscale frame, so align the camera or supply the intended view image before scoring. Upload a sample from **Station**, then verify the score, threshold, decision, and screw view in the saved inspection. Classification stores the original image and prepared frame. The review UI shows only that frame for these results. The preview can compare draft thresholds against saved images from the same screw view.

Generated-image classifiers from the training tool were loaded in a disposable station. Edge published a recipe and saved one accept and one reject. The station regression test checks signed thresholds, view matching, idempotent capture, preview, backup and restore, and rollback to a map model. Edge also replayed the three wider-zone ConveyorAD development clips with the existing map model and verified one saved inspection per clip across same-batch repeats. The official evaluation below includes a separate station score check on real M2 images.

### Prepare the supervised camera pilot

1. Copy the [M2 camera pilot protocol template](m2-camera-pilot-protocol.template.json) into `data/m2-pilot/`. Fill in the sample minimums, allowed error rates, timing coverage, and p95 limit agreed with QC. Describe the station and camera, lens, working distance, exposure, lighting, screw lots, orientations, belt speeds, and defects covered. Leave automated sorting disabled during the supervised pilot. If sorting is planned, record physical trigger-to-actuator timing separately from browser snapshot-to-result latency.
2. Use development screws to align one camera view and establish the recipe. Deploy the selected classifier, publish the recipe, and open a dedicated final camera batch before collecting its samples. Copy the `recipe` object from `GET /api/batches/{batch_id}` verbatim into `frozen_recipe`. Save the completed protocol before collection. Use the same snapshot for every final batch in that run.
3. Reserve new physical screws after the freeze. Give each screw a unique ID across the run and record that ID in the station and manual QC log. Keep repeat passes of the same screw with its original split. Count each physical screw once in the final scorecard. Keep a run ledger with part ID, lot, orientation, belt speed, lighting, required view, and footage reference so coverage can be checked. Have a QC reviewer record an `accept` or `reject` verdict independently of the station decision, including for parts that pass the camera without a saved capture.
4. Finish each batch and export its **Manual QC comparison** using the matching CSV. Preserve the protocol, manual logs, comparison exports, footage references, and scorecard in `data/m2-pilot/`. For the locked protocol, the scorer requires the exact frozen recipe and a current comparison export from a camera-only batch. Missing observations and insufficient sample or timing coverage are reported separately from threshold failures.

```sh
python -m tools.camera_pilot_report data/m2-pilot/protocol.json data/m2-pilot/batch-1-comparison.json --output data/m2-pilot/scorecard.json
```

This procedure covers one head or thread view. A station that needs both views requires paired captures and validation of the combined decision on the same physical screw before using that decision in the pilot.

### First official M2 evaluation

On December 19, 2026, both supplied RAR archives matched the version 1 publisher checksums. All 5,536 extracted images decoded, all eight source folders matched the published counts, and there were zero exact file duplicates. The split used seed 42 and reserved 200 good and 200 defective training images per view for validation. Head images were 640 × 640 and thread images were 1024 × 1280 across the official splits. Filenames repeat across source folders, so the run does not establish physical screw identity or paired views.

| View | Pooled intensity validation balanced error | SqueezeNet validation balanced error | Selected candidate | Frozen threshold |
|---|---:|---:|---|---:|
| Head | 5.00% | 32.75% | Pooled intensity | 0.3814897537 |
| Thread | 20.25% | 18.75% | SqueezeNet | 0.5344123542 |

| View | Correct accepts | False rejects | Correct rejects | Missed defects | ONNX CPU p95 |
|---|---:|---:|---:|---:|---:|
| Head | 253/257 | 4/257 (1.56%) | 245/279 | 34/279 (12.19%) | 0.061 ms |
| Thread | 1/500 | 499/500 (99.8%) | 500/500 | 0/500 (0.0%) | 1.785 ms |

The evaluator tested the selected models only, using the thresholds set on validation. The maximum ONNX score differences were `8.35 × 10⁻⁷` for head and `1.20 × 10⁻⁷` for thread. There were zero threshold decision disagreements. The station also matched the exported evaluation on 12 official test images per view, including representative errors. Latencies measure ONNX inference on the local Windows AMD64 CPU using ONNX Runtime 1.21.1 with two threads. They exclude image preparation and station turnaround.

The head candidate missed nearly one in eight defects. The thread candidate rejected nearly every good screw. In a post-test diagnostic of 40 randomly sampled images per thread class and split, the median good-screw score rose from `0.4623` in validation to `0.5629` in test, above the frozen `0.5344` threshold. The median defect score in the test sample was `0.5581`. Median normalized brightness was also lower in both test classes. The sample shows a score shift and class overlap, while its cause remains unverified.

Keep this official result as the baseline. Use development data to investigate the thread shift and independently held-out data to assess any changes. The supervised pilot still requires agreed acceptance targets and independently labeled footage from the intended screw station.

The local run artifacts are `data/m2-screw/manifest.json` and `models/m2-official-v1/`, which contains the ONNX candidates, `validation.json`, `report.json`, `station-parity.json`, and `thread-shift-diagnostics.json`.

### Collect screw-station development images

Copy the [capture ledger template](m2-development-capture.template.csv) into a local data directory. Start with thread views from the intended camera and belt. Capture independently judged good screws and representative thread defects across the lots, orientations, speeds, and lighting expected at the station. Keep the view framing and camera settings traceable with a capture session ID. Record the manual `accept` or `reject` verdict and defect description before reviewing model results.

Use one row per image and one stable `physical_part_id` per screw. Repeat captures and paired views share the same physical ID and split. Assign development captures to `train` or `validation`. Reserve `test` for new physical screws collected independently after models and recipes are frozen. Keep these images, labels, and any footage references with the local pilot data. The ledger is for development evidence. The station's manual QC comparison still uses its separate per-batch CSV.

Put image paths relative to the ledger directory. The importer checks image decoding, conflicting verdicts, exact-file reuse across different part identities, and physical screw overlap across splits. Train the thread view on its own when the station setup covers that view. Supply both verdicts in each development split.

```sh
python -m tools.prepare_m2_station data/m2-station/captures.csv
python -m tools.train_m2 data/m2-station/manifest.json models/m2-station-thread-development --view thread --validation-only --compare-edges
```

### Compare pooled edge features on M2 development images

The optional Sobel candidate pools horizontal and vertical edge magnitudes into 16 × 16 pixel cells and fits the same class-balanced ridge classifier. Zero-sum derivative kernels reduce sensitivity to a uniform brightness offset before clipping. The candidate keeps local edge information and exports the existing scalar station contract.

```sh
python -m tools.train_m2 data/m2-screw/manifest.json models/m2-edge-development --backbone models/squeezenet1.1-7.onnx --compare-edges --validation-only
```

This run reused the first evaluation's training and validation split and produced no official test report. Each row below has 200 good and 200 defective validation images.

| View | Sobel missed defects | Sobel false rejects | Sobel balanced error | Best prior balanced error |
|---|---:|---:|---:|---:|
| Head | 43 | 2 | 11.25% | 5.00% (pooled intensity) |
| Thread | 28 | 9 | 9.25% | 18.75% (SqueezeNet) |

The head choice stays with pooled intensity. The thread Sobel candidate is worth testing on independently labeled screw-station images. Its validation threshold was `0.4442245960`, the largest score difference between training and exported runtimes was `4.48 × 10⁻⁷`, and there were zero decision disagreements. The validation comparison does not establish performance on new screws or resolve the previously observed thread test shift. The local report is `models/m2-edge-development/validation.json`.

### Freeze classifiers for an independent station image holdout

Create `frozen.json` beside the validation report after choosing the candidates and before collecting the holdout. The file records the freeze time, model hashes, selected views, thresholds, and development manifest hash. Keep it with the ONNX files and the original manifest used to train. The existing M2 development run freezes pooled intensity for the head and Sobel for the thread.

```sh
python -m tools.evaluate_m2_holdout freeze models/m2-edge-development/validation.json data/m2-screw/manifest.json
```

Set up a separate ledger under `data/m2-station-holdout/` using the capture template. Record independently labeled screws using the `test` split and one image per physical screw per evaluated view. Include good and defective screws for each view. Keep the same physical ID across paired views and use unique IDs across development and holdout capture sessions. Save the collection evidence with the ledger so QC can verify when and where the parts were captured.

```sh
python -m tools.prepare_m2_station data/m2-station-holdout/captures.csv
python -m tools.evaluate_m2_holdout evaluate models/m2-edge-development/frozen.json data/m2-screw/manifest.json data/m2-station-holdout/manifest.json --output data/m2-station-holdout/scorecard.json
```

The evaluator checks the frozen model and development hashes before scoring. It rejects reused part IDs, byte-identical development images, non-test rows, and repeated images for a screw view. Physical independence still depends on accurate IDs and collection records. The report preserves per-part scores and decisions, per-view confusion counts, inference latency, and any frozen views missing from the holdout. This image evaluation is separate from the camera pilot, which measures capture reliability and snapshot-to-result latency.

### MVTec AD cross-dataset thread benchmark

The supplied `data/mvtec_anomaly_detection/screw` test split matched all 160 test images in the earlier `data/mvtec/screw` copy by relative path and SHA-256. The thread check used 41 good screws, 23 `thread_side` defects, and 23 `thread_top` defects. It excluded the `scratch_head`, `scratch_neck`, and `manipulated_front` categories so their labels would not be interpreted as thread defects. The M2 classifier scored whole MVTec screw images using the same grayscale resize and frozen threshold as the station.

```sh
python -m tools.benchmark_m2_mvtec models/m2-edge-development/frozen.json data/m2-screw/manifest.json data/mvtec_anomaly_detection/screw --previous data/mvtec/screw --output models/m2-edge-development/mvtec-thread-benchmark.json
```

| MVTec test group | Rejected | Accepted |
|---|---:|---:|
| Good | 39 | 2 |
| Thread side | 22 | 1 |
| Thread top | 23 | 0 |

At the frozen `0.4442245960` threshold, the model missed 1/46 thread defects (2.17%) and falsely rejected 39/41 good screws (95.12%). The model therefore transfers poorly at this operating point. The run is a non-commercial cross-dataset benchmark with whole-screw framing, separate from the independent station holdout. It provides no new evidence about camera capture timing or performance on the intended belt. Keep the threshold frozen and record the local report separately from the official M2 results.
