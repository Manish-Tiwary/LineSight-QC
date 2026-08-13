# VisionInspect AI implementation plan

## Product goal

Build a single-station quality inspection application for rolled metal panels. An operator runs a batch, a quality engineer reviews inspection results, and a supervisor can trace every decision to the source image, model version, and settings. The application should support a repeatable portfolio demo and evaluation on real product images.

The current prototype includes a browser inspection console, synthetic conveyor, residual detectors, heatmaps and masks, session CSV, and model training and inference scripts. The first priority is connecting the ONNX inference service to the dashboard and making results durable.

## Architecture and records

Use FastAPI for inspection and application APIs, ONNX Runtime for learned-model inference, SQLite for application records, and local disk for original images and masks. Extend the existing frontend for the first two milestones. Revisit React and TypeScript when the explorer, review queue, and recipe editor justify shared components and typed API contracts.

| Record | Fields and purpose |
|---|---|
| Product | ID, name, description, and active recipe |
| Recipe version | Product ID, detector, model version, threshold, minimum defect area, and inspection region |
| Batch | Batch number, product, immutable recipe snapshot, operator identifier, start time, end time, and status |
| Inspection | Permanent ID, batch ID, unique capture event, source, UTC timestamp, original image and mask paths, model version, score, latency, and automated decision |
| Review | Inspection ID, reviewer identifier, timestamp, disposition, defect label, and notes |
| Evaluation run | Dataset and split identifiers, model version, threshold, metrics, and links to failure examples |

Store image and mask files under the inspection ID. Insert a completed inspection only after both files are available, and clean up staged files on failure. Deduplicate retried capture requests using the batch and capture event ID. Preserve automated decisions and append review changes with timestamps.

## Phase 1 · Connect the station to ONNX

- Extend the inspection API to return the model version, score, decision, mask, threshold, and inference time. Add a health endpoint that reports model availability.
- Add a detector selector to the dashboard. Provide the browser baselines for offline use and the deployed ONNX model for server inference. Show which detector produced each result.
- Send uploaded images to FastAPI and align the returned mask with the displayed inspection image. Show running, success, invalid image, and unavailable-model states.
- Make replay and live capture use the same inspection request path when the ONNX detector is selected. Propagate errors to the operator and allow retries.

**Acceptance:** Upload a panel, see the returned ONNX mask and decision in the station view, and verify that an unavailable model produces a visible error.

## Phase 2 · Add recipes, batches, and persistent history

- Build a recipe editor with model selection, threshold, minimum mask area, and inspection region. Create a new recipe version whenever settings change.
- Add batch creation, start, and finish controls. Snapshot the recipe at batch start and validate eligible batch state on the server before storing inspections.
- Save inspection metadata in SQLite and artifacts on disk. Add endpoints for batch details, filtered inspection lists, and retrieval of original images and masks.
- Build an inspection explorer with filters for batch, date, decision, and defect type. Show the source image and mask together with model, threshold, timestamps, and latency.
- Use one capture event per physical part for camera input. Keep timed sampling available as a clearly labeled preview until a part trigger is integrated.

**Acceptance:** Inspect an uploaded panel with ONNX, restart the application, and retrieve its image, mask, and exact settings by batch and inspection ID. Retrying the same capture must create one record.

## Phase 3 · Add defect review and batch reporting

- Build a review queue for rejected and borderline results. Add a filter for sampled accepted parts so reviewers can identify missed defects.
- Provide zoom and mask controls, defect labels, and notes. Support dispositions for confirmed defect, false rejection, missed defect, and acceptable part.
- Preserve the machine decision alongside the reviewed disposition. Show review status and history in the explorer.
- Build a batch summary with inspected quantity, automated accepts and rejects, confirmed defects, false rejections, missed defects, and outstanding reviews. Export inspection rows as CSV and provide a printable summary with representative images.

**Acceptance:** Review a rejected panel as acceptable. The batch report must show the original reject decision and count the review as a false rejection.

## Phase 4 · Evaluate on real images

- Start with one product category. Record image provenance, ground-truth labels and masks, and the training, validation, and test split. Group captures of the same physical part or acquisition batch within a single split.
- Compare the browser reference detectors and ONNX patch-distance model on identical held-out images. Add the supervised U-Net as a comparison when annotated training masks are available.
- Select thresholds using validation images and freeze them before evaluation. Track AUROC, mask IoU, pixel accuracy, false rejection rate, missed-defect rate, and inference latency. Report sample counts and the hardware used.
- Save each evaluation run and expose representative false accepts, false rejects, and mask errors. Keep synthetic demo results and real-image evaluation results identifiable.

**Acceptance:** Open a saved evaluation report, compare detectors on the same split, and inspect failure examples with their ground truth and predicted masks.

## Phase 5 · Package the demonstrable application

- Provide one documented launch command, database initialization and migrations, a seeded product recipe, and a replayable sample batch that uses the upload API.
- Add an operator-visible model health indicator. Package the server, frontend, and demo assets together with a persistent Docker volume for records.
- Document setup, demo steps, data locations, troubleshooting, and model replacement. Test the full upload, inference, persistence, review, and report workflow, including duplicate capture requests and failure recovery.

**Acceptance:** On a fresh machine, follow the README to launch the app, run a sample batch, review a reject, restart the service, and recover and export the batch report.

## Three-minute demo

1. Select Rolled Metal Panel and start Batch 1042 using the seeded recipe.
2. Replay the sample panels and show decisions, mask overlays, and updated counts.
3. Open a rejected part in the explorer. Zoom in, toggle the mask, and submit a review.
4. Finish the batch and download the report.
5. Reopen the batch from history to verify that the saved settings and review still match the original inspection.

## First release and follow-on scope

Deliver the first vertical slice before broadening the interface. The slice is upload, ONNX inference, durable storage, and retrieval from history. Treat the demo-ready release as complete when all five phase acceptance checks pass.

Production rollout adds camera triggering, physical reject timing and verification, operator authentication, backup and restore, and validation on representative production lots. Additional detectors, accelerated runtimes, and multi-station support can follow once the single-station workflow and its evaluation are repeatable.

## Phase 6 · Train and validate conveyor inspection

Add a screw recipe as the first conveyor example. For each physical part, detect its arrival, select a sharp crop of the head and threads, and produce one **Accept**, **Defect**, or **Needs review** result. Show the affected region and store the frame, part ID, model version, and applied threshold. Route poor views and uncertain cases to review. Support additional products by training and validating a versioned recipe for each one. Coverage depends on the defects visible to the cameras and the conditions represented in validation.

| Source | How to use it |
|---|---|
| [MVTec AD Screw](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | Train on normal screw images and evaluate on held-out good and defective images with pixel masks. Research and portfolio use under the dataset's CC BY-NC-SA 4.0 terms. |
| [ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD) | Use ordered frames from annotated connector passages to develop and test triggering, tracking, and part-level decisions under motion and lighting changes. The dataset is CC BY 4.0. |
| [SensoVision screw sorting video](https://www.youtube.com/watch?v=_zDDLLp29dQ) | Use the public demo as a reference for how screw feeding and inspection work. |
| Locally recorded screw clips | Record good screws and visibly damaged examples using the intended camera and lighting. Label physical part IDs, passage times, and visible defects. Use these clips to train and validate the screw recipe on moving parts. |

1. Run the Screw category through the existing MVTec preparation, patch training, and evaluation scripts. Calibrate on validation images, freeze the threshold, and evaluate on the official test set. Compare the patch baseline with a pretrained feature-based anomaly detector if it misses too many defects. Add named defect classes once there are enough labeled examples. Flag other visible anomalies for review.
2. Add recorded video replay through the same capture path as live video. Start with one part entering a fixed inspection zone at a time. Associate frames with a stable part ID and save one decision per passage. Add other camera angles when a required defect can face away from the first camera.
3. Record labeled screw passages at representative speeds, orientations, and lighting levels. Keep every view and repeat pass of a physical screw in the same split. Freeze the recipe before replaying a held-out clip. Report missed defects by type, false rejects, review rate, missed and duplicate part triggers, and p95 time from capture to decision.

**Acceptance**

- **Image benchmark** records held-out decisions, mask overlays, and failure examples in Dataset evaluation.
- **Conveyor replay** produces exactly one saved outcome per labeled passage in the demo clip. It reports any missed or duplicate triggers and shows the expected versus actual decision for each part.
- **Live pilot** uses the same recipe on the intended camera and measures performance against agreed defect coverage, error-rate, and timing targets before connecting automated sorting.
