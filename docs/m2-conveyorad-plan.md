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
