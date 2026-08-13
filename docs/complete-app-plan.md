# LineSight QC complete application plan

## Product goal

LineSight QC is a single-station inspection app for manufactured parts. An operator runs a batch from uploaded images, a recorded conveyor clip, or a live camera. Each part receives an inspection outcome, and a quality engineer can review the evidence and improve the recipe. A supervisor can recover and export the full batch record.

Keep rolled metal panels as the existing workflow. Use screws as the first real conveyor example. Support new products by collecting representative images and validating a recipe for each product and camera setup. Define the smallest visible defect the station must catch for each recipe, along with the required views and allowable error rates.

## What the app includes

| Screen | Main workflow |
|---|---|
| Station | Select a product and recipe, start a batch, choose upload, replay, or camera, and inspect parts. Show camera and model health, the latest result, a defect overlay, and counts. |
| Batches | Search past batches by product, date, or outcome. Open individual inspections and export CSV or a printable summary. |
| Review | Filter suspected defects, uncertain results, and sampled accepts. Zoom and toggle the mask, record a disposition and notes, and see the original machine decision. |
| Products and recipes | Configure product, camera views, region of interest, model, threshold, and minimum defect area. Preview changes on saved parts and publish a version. |
| Models and evaluation | Import dataset manifests, see training and evaluation status, compare runs and failure examples, and register evaluated ONNX models. Start with training scripts and add a job interface after the workflow is repeatable. |
| Settings | Manage users and roles, station diagnostics, backup and restore, and storage retention. |

Operators run batches. Quality engineers review parts and publish recipes. Administrators manage users, storage, and station configuration. Enforce these permissions in the API. Record who published a recipe, changed a disposition, or deployed a model.

## Architecture and inspection flow

Keep the existing browser frontend, FastAPI, ONNX Runtime, SQLite, and local artifact storage for the single-station release. Use Docker Compose with a persistent volume. Reuse the current inspection, batch, review, and evaluation paths. The repo already includes these workflows, training and evaluation scripts, and packaging. Verify them as the first milestone. [Repository README](../README.md)

1. Start a batch and snapshot its published recipe, model version, threshold, and camera settings.
2. For video and live camera, detect a part crossing the inspection zone, assign a capture ID, and select the sharpest eligible frame for each required view. Start with spaced parts and one fixed camera. Send overlapping parts or missing views to review when an inspection cannot be completed confidently.
3. Crop and align the part. Run the recipe's ONNX model and map the predicted region back to the saved image. Return **Accept**, **Defect**, or **Needs review**. A failed inspection stays visible as a failure and can be retried with the same capture ID.
4. Save one record per capture with the input frames, mask, scores, timestamps, and applied settings. Open it from the station or batch history. Append human reviews so reports retain both the machine decision and final disposition.

Persist products, recipe versions, model versions, datasets and splits, evaluation runs, batches, capture events, inspections, review history, users, and audit events. Deduplicate retries by batch and capture ID. Back up the database and its image artifacts together and verify restoration on a clean installation.

## Real-world demo and data

The next implementation uses M2 for head and thread classification and ConveyorAD for capture testing. [M2 and ConveyorAD implementation plan](m2-conveyorad-plan.md)

| Source | Role |
|---|---|
| [MVTec AD Screw](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | Noncommercial image benchmark. Train the anomaly detector on good screws, calibrate on validation images, and evaluate on the held-out good and defective images and their masks. |
| [ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD) | Annotated moving-belt sequences of connectors for developing and testing arrival detection, frame selection, tracking, and part-level reporting. |
| [SensoVision screw sorting demo](https://www.youtube.com/watch?v=_zDDLLp29dQ) | Visual reference for a real fastener inspection workflow. |
| Locally recorded screws | Record labeled good screws and screws with visible thread or head damage. Capture several orientations, belt speeds, and lighting conditions. Use one set of physical screws for training and calibration and a separate set for final replay and live testing. |

Build a demo package with setup instructions, a screw recipe, a short labeled replay clip, and an expected-results file keyed by part ID or passage time. Use locally recorded or appropriately licensed assets for the package. The demo should let someone complete a batch and see its results without a camera.

## Model training and validation

1. Register each dataset with its source, license, product, part IDs, view, defect labels, and available masks. Group every image, view, and pass of the same physical part in one split. Preserve the official MVTec test split for the image benchmark. Capture a separate production-like test set for the screw camera.
2. Benchmark the existing ONNX patch model first. Compare it with a pretrained feature-based anomaly detector if it misses required defects. Train a supervised classifier or segmentation model when there are enough labeled examples to identify named defect types reliably. Show a generic anomaly label when the model can localize a defect without assigning a reliable type.
3. Choose thresholds on validation data and freeze the full recipe before testing. Store preprocessing, input size, threshold, model hash, dataset fingerprint, and metrics with each run. Preview a candidate recipe on saved parts and publish it only after review. Allow rollback to a previous recipe for new batches.
4. Evaluate held-out images and video separately. Report missed defects and false rejects with counts and denominators, breakdowns by defect type, mask IoU where ground truth exists, review rate, missed and duplicate captures, and p95 time from capture to decision. Agree on release targets for the intended part, belt speed, and hardware before the live pilot.

## Build order and acceptance

| Milestone | Deliverable | Acceptance check |
|---|---|---|
| 1. Reproduce the baseline | Verify Docker launch, upload inspection, batch persistence, reviews, reports, and the evaluation workflow. | A clean installation runs a batch, saves a review, and recovers its report after restart. |
| 2. Complete the operator workflow | Build Station, Batches, Review, and recipe screens around the existing APIs. Add empty, loading, failed, and recovery states. | An operator runs and finishes a sample batch. An engineer opens a result, compares its image and mask, and submits a review. |
| 3. Train the screw image model | Prepare MVTec Screw, train an ONNX baseline, save threshold calibration and held-out results, and expose the model version in the app. | The evaluation page shows predictions, masks, metrics, and failure examples. A screw upload uses the published recipe and saves its exact model and settings. |
| 4. Build conveyor replay | Add recorded video input, part detection, frame selection, and one record per passage. Exercise this with ConveyorAD and a labeled screw clip. | The screw replay shows expected and actual decisions per part. The demo produces one saved outcome per labeled passage and reports any capture or decision errors. |
| 5. Ship the single-station app | Finish role enforcement, audit history, model and recipe deployment, diagnostics, backup and restore, and the packaged demo. | A fresh installation runs the full demo. Restoring a backup recovers the batch, images, masks, model metadata, and review history. Existing panel and upload workflows pass regression checks. |
| 6. Pilot the live station | Run the screw recipe alongside manual inspection under representative lighting, speeds, lots, and orientations. | The pilot meets agreed capture, defect, and timing targets. Automated sorting is a separate integration after the pilot, with verification that a decision is applied to the correct physical part. |

## Phase 1 · Verify and document the existing application

**Goal**  Establish a repeatable baseline before changing the operator workflow.

1. Launch Docker Compose from a clean checkout with a fresh volume. Verify station startup, model readiness, the seeded recipe, and the bundled sample workflow. Record the launch commands and expected output in the README.
2. Trace one uploaded inspection through the API, model inference, image and mask storage, inspection explorer, review, and report. Record which modules own each step and which behaviors the interface depends on.
3. Run the existing phase test suites. Exercise missing models, corrupt uploads, repeated capture IDs, restarting during an open batch, and reopening completed batches. Record reproducible failures and resolve any that block the sample workflow.
4. Save a reference run with the batch ID, inspection IDs, report totals, model version, and a representative overlay. Use it for comparison after frontend and storage changes.

**Exit checks**

- A clean installation completes one sample batch and reopens it after a restart with its images, settings, reviews, and export intact.
- A retry with the same capture ID produces one inspection. Failed requests leave batch counts unchanged.
- The README lists the exact launch and verification steps. Any remaining defects have a reproducible test and an assigned later phase.

**Baseline verification**

- Verified an isolated Compose launch on port 18080 with the bundled `panel-reference` model, version `9fbab7988b61`. Phase 1 through Phase 5 integration tests passed in a disposable Linux container.
- Reference API run used batch `1`. It recovered two inspections after restart, including one reject reviewed as a false rejection. The original, mask, and CSV export were readable. A corrupt upload returned HTTP 422, and retrying a successful capture returned its existing inspection ID.
- The reference run exercised the packaged HTTP service. Browser button interactions and the eight-sample replay remain the manual checks in the README.

## Phase 2 · Build the operator and reviewer workflow

**Depends on**  Phase 1 baseline and verified API behavior.

1. Give Station, Batches, Review, and Products and recipes separate views with persistent navigation. Opening a saved inspection directly should show its parent batch and a way back to the filtered list.
2. Guide the operator through selecting a published recipe, opening a batch, choosing an input, inspecting parts, and closing the batch. Display model readiness, input status, active recipe version, the latest overlay, and batch totals. Show upload progress and actionable retry messages.
3. Build batch search and inspection details. Filter by product, date, decision, and review status. Preserve filters when returning from a detail screen. Show the source image, mask, score, applied threshold, and model version. Provide CSV and a printable report.
4. Add review filters for flagged results, uncertain results, and sampled accepts. Provide zoom, synchronized image and mask views, keyboard navigation, notes, and dispositions. Record the automated decision and append human review events independently.
5. Add recipe drafts and a threshold preview over saved scores when the model and preprocessing match. Re-run inference for changes that affect the scores, such as a new model or crop. Publish a new version and apply it when the next batch starts.

**Exit checks**

- An operator completes a batch using the station screen and recovers from a failed upload through the normal controls.
- A reviewer marks an automated reject as acceptable. The report retains the reject and counts the reviewed result as a false reject.
- Publishing a recipe leaves the open batch on its original settings. A new batch records the newly published version.

**Implemented first**  Added addressable Station, Batches, Review, Recipes, and Evaluation views. Station owns batch controls. Batches owns the inspection explorer and report. Review and Batches share the inspection detail panel. The recipe workspace can load a saved version into the editor. Direct-file mode offers Station and Evaluation.

**Draft preview**  Compare a draft recipe with up to 50 saved captures from a batch of the same product. The preview reruns inference on the saved inspection frames with the deployed model, applies the draft region and minimum defect area, and shows changed decisions with the existing human review. It leaves the batch and recipe versions untouched.

**Explorer and version checks**  The explorer filters by product and review status. Inspection links reopen a saved result directly in Batches or Review. The integration suite checks that an open batch keeps its pinned recipe when a new version is published and that a subsequent batch can use the new version.

**Review navigation**  Move between inspections on the current review page with the previous and next links or the left and right arrows while focused on the inspection heading or those links. The review form retains its normal keyboard behavior.

## Phase 3 · Train and validate the screw image model

**Depends on**  Phase 1 training baseline. This work can run alongside Phase 2.

1. Import the MVTec AD Screw category with the existing preparation script. Record dataset source, license, split, and mask paths. Hold out calibration images from the normal training pool and preserve the official test images for evaluation.
2. Run the current patch detector as a baseline. Inspect overlays for misses on the head and threads. Compare a pretrained feature-based detector if the baseline fails to localize required defects. Check whether crop alignment or image resizing removes small details before changing the model.
3. Calibrate the decision threshold on validation data. If the recipe uses a review band, document the score range and how review counts enter the evaluation. Freeze preprocessing, threshold, and minimum area before testing.
4. Evaluate image decisions and masks. Save false rejects, missed defects, and examples of lighting or pose errors. Record test counts by defect type and the hardware used for latency measurements.
5. Export the selected model to ONNX and register its hash, input dimensions, preprocessing, evaluation run, and compatible product recipe. Verify that an uploaded test image produces the same decision and aligned mask through the station and offline evaluator.

**Exit checks**

- Another developer can reproduce the evaluation from documented commands and a saved manifest.
- The station can inspect a screw image with the registered model and open the corresponding evaluation report.
- The benchmark records missed defects, false rejects, and localization quality. Any model below the agreed targets stays available for evaluation while the team improves it.

**Screw image benchmarks**  The grayscale patch and pretrained SqueezeNet exporters produced deployable ONNX checkpoints. The comparison used 280 training normals, 40 calibration normals, and the full 160-image official test split. At frozen thresholds, the grayscale model detected 0 of 119 defective screws and SqueezeNet detected 10. Localization was close to zero for both. Keep both checkpoints for evaluation. Collect representative labeled validation images and check alignment and smallest visible defects before approving a screw recipe. Conveyor replay development can use a benchmark recipe to verify capture and reporting independently of inspection accuracy. [Screw benchmark](../README.md#mvtec-ad-screw-benchmark)

## Phase 4 · Build and verify conveyor replay

**Depends on**  Phase 2 inspection workflow and Phase 3 screw recipe.

1. Add a recorded video source and a frame sequence adapter for ConveyorAD. Feed them into the same capture and inspection logic as the live camera. Preserve source timestamps across replay speeds. Give the operator start, pause, stop, and restart controls.
2. Define a capture zone. Start with one part in the zone at a time. Track a part until it leaves the zone, choose a sharp frame while it is fully visible, and assign a stable capture ID. Record uncertainty for overlap, blur, or a missing view. Ignore late results from a stopped run.
3. Use ConveyorAD connector sequences to exercise arrival detection and frame selection across movement and lighting conditions. Keep all frames and repeat passages of a physical part in one split if training a detector on those sequences.
4. Record own screw clips under the intended camera and lighting. Label entry and exit times, physical part IDs, and visible defects. Create a development set and a held-out demo clip using different physical screws. Capture additional views when an inspection requirement covers hidden surfaces.
5. Compare replay results with expected passages. Count captures with no matching part, missed passages, duplicate captures, incorrect decisions, and reviewed cases. Link each mismatch to its frame and saved result. Exercise an interrupted replay and retry using the same capture IDs.

**Exit checks**

- The held-out demo produces one saved result per labeled screw passage and shows expected versus actual outcomes.
- Repeated or interrupted processing of one capture does not create a second inspection. The app exposes any missing result or uncertain view.
- The report separates capture errors from inspection errors so the team can tell whether to improve the camera workflow or the model.

**First replay implementation**  A station operator can load a clip, pause, resume, stop, or restart replay. A fixed-zone background comparison groups spaced parts into passages and picks a sharp frame fully inside the zone. The batch stores one idempotent capture per usable passage with its source time. A passage with only edge views or an unfinished passage is reported as skipped.

**Labeled comparison**  Operators can upload expected passage windows with part IDs and expected decisions. The station lists matches, missed passages, extra and duplicate captures, and incorrect decisions. The downloadable comparison links each observed decision to its saved inspection and the source clip checksum.

**Public footage validation**  `prepare_conveyorad.py` produces a replay clip, labels from the object and anomaly masks, and a provenance file. A real nominal camera 0 passage initially failed against the pixel-difference tracker. Grouping foreground pixels removed the belt noise that kept the passage open. The revised tracker saved one capture at 1.4 seconds and replaying it produced no duplicate. The panel demo model falsely rejected the normal connector, which verified that the report separates detection from classification. Real screw footage and a tracker that can handle overlapping parts are still pending.

## Phase 5 · Package and operate the single-station release

**Depends on**  Phases 1 through 4.

1. Add sign-in and enforce operator, reviewer, and administrator permissions server-side. Test checks through the API for recipe publication, review submission, reports, and configuration changes. Record the actor, timestamp, and affected record in audit history.
2. Add model and recipe deployment controls with compatibility checks, rollback for future batches, and clear model readiness messages. Expose camera state, capture errors, disk usage, and last successful inspection in diagnostics.
3. Implement backup and restore for the database, images, masks, and model artifacts required to reproduce the recorded recipe. Verify restoration into a fresh installation. Define retention settings and surface storage errors before the station accepts more work than it can save.
4. Package the app, dependencies, seeded demo recipe, licensed replay assets, and expected-results file. Document configuration, upgrades, backup, restore, and how to reproduce the demo from a fresh installation.
5. Verify the release with end-to-end scenarios covering upload, video replay, camera permission denial, restart, review, export, role enforcement, model rollback, and backup restoration. Re-run existing panel workflows.

**Exit checks**

- A clean installation can complete and export the screw demo without camera hardware.
- An administrator restores a completed batch, including its evidence, reviews, audit history, and exact model and recipe versions.
- API tests verify that each role can perform only its permitted operations. Model, camera, and storage failures are visible to the operator.

**Backup and restore**  The packaged station can snapshot its database, inspection artifacts, published evaluations, and available checkpoints into a portable ZIP archive. Restore verifies checksums and database references and publishes into a fresh directory. The Docker recovery test restored a finished eight-inspection demo batch to a separate volume and verified the report, CSV, inspection details, original, mask, heatmap, and evaluation list against the source station. [Recovery commands](../README.md#back-up-and-restore-a-station)

**Managed access**  Administrators provision accounts from the station command line. Managed stations enforce operator, reviewer, and admin permissions in the API and preserve the signed-in actor for batch, recipe, and review changes. The Audit view shows these events and account changes. Backups preserve account records and omit active sessions. [Managed station setup](../README.md#run-a-managed-station)

**Station diagnostics**  The served app reports model readiness, available storage, database readability, and a link to the latest saved inspection. The browser shows its camera and replay state and last capture issue. A full volume produces a retryable save error without counting an inspection.

**Deployment and rollback**  The administrator can deploy a local checkpoint after the station verifies its input and score map. The single-model station requires open batches to finish before switching. Active and previous checkpoints are retained across restart and backup, and deployments and rollbacks appear in Audit. [Deployment commands and behavior](../README.md#deploy-or-roll-back-a-model)

**Packaged screw demo**  An optional Compose configuration runs a camera-free screw workflow using three held-out photos composited onto a simulated belt. The local package includes the clip, labels, provenance, and the exact evaluated checkpoint and threshold. Chrome verified one saved inspection per passage, with two missed defects reported separately from capture success. The demo supports reviewing a mismatch and exporting the finished batch. Real screw footage and a validated model remain prerequisites for the live pilot. [Run the screw demo](../README.md#run-the-camera-free-screw-demo)

## Phase 6 · Run a live conveyor pilot

**Depends on**  Phase 5 release and access to representative parts and the intended station.

**Pilot replay tooling**  The scorecard can aggregate multiple labeled comparison exports against one protocol. It checks capture errors, false rejects, defects accepted by the model, defective parts with no saved capture, and sample minimums. It groups failures by defect type, records inference latency where available, and rejects duplicate clips and mixed recipes. Run the live pilot with representative screw footage and measure capture-to-decision timing on that station. [Pilot replay scorecard](../README.md#produce-a-pilot-replay-scorecard)

**Live camera response measurements**  Saved camera captures can record snapshot-to-render latency from the browser. The batch report shows measurement coverage and p95, and each measurement is linked to its saved inspection and included in the CSV. Real conveyor measurements and hardware trigger timing remain part of the pilot. [Camera timing](../README.md#measure-live-camera-timing)

**Physical part traceability**  Operators can enter or scan a physical part ID at camera capture. Each ID can appear once per batch. The explorer, inspection detail, and CSV expose the ID for matching automated outcomes with manual pilot records.

**Manual QC comparison**  Reviewers can compare a batch's saved camera results with independent manual verdicts uploaded as CSV. The downloadable comparison separates false rejects, missed defects, manual entries without a capture, and captures without a matching verdict or part ID. The on-line pilot on the intended screw conveyor remains pending. [Manual QC comparison](../README.md#compare-a-manual-qc-log)

**Camera pilot scorecard**  Finished manual comparisons from one recipe can be checked together against configured sample minimums and rate limits. The scorecard reports timing coverage and p95 browser response time, review coverage, defect types, and saved inspection IDs for failures. It distinguishes target failures from missing evidence. [Camera pilot scorecard](../README.md#produce-a-camera-pilot-scorecard)

1. Document the camera positions, lighting, trigger, exposure, belt speed, and which defect types and sizes must be visible. Agree on sample sizes and acceptance targets with the quality team before collecting final pilot data.
2. Run alongside manual inspection. Keep the manual labels linked to physical part IDs and record a separate result from the station. Test representative lots and include variation in part orientation, speed, lighting, and part spacing.
3. Review errors by cause, including missed triggers, poor views, processing delays, and model misses. Adjust camera placement or recipes as needed, then validate changes on fresh parts. Record the model, recipe, hardware, and operating conditions approved by the pilot.
4. If the pilot meets the agreed targets, plan the downstream sorting integration. Verify that each decision arrives in time and is associated with the correct physical part. Define how operators handle failed captures, communication failures, and stopped equipment.

**Exit checks**

- The pilot report includes missed defects by type, false rejects, review rate, missed and duplicate captures, and p95 capture-to-decision time, with counts and test conditions.
- The quality team can trace every reviewed error to its image, recipe, and capture event and can reproduce the approved station configuration.
- The team records the production decision and any remaining prerequisites for automated sorting. The station can continue in supervised inspection mode while those are addressed.

## Release demo

1. Launch LineSight QC and start a batch using the published screw recipe.
2. Replay a labeled clip containing good and visibly defective screws. Watch the station attach a result and overlay to each part.
3. Open a suspected defect, review the original image and mask, and record a disposition.
4. Finish the batch and export the report. Compare the saved results against the expected outcomes and inspect any errors.
5. Restart the app and reopen the batch with its original evidence and review history.

The packaged release is complete when this demo and the restore test pass on a clean installation. Production readiness depends on the live pilot results. Desktop installers and multi-station dashboards can follow when the deployment needs them.
