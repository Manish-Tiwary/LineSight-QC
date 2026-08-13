# LineSight QC Phase 1 implementation map

## Outcome

Run an uploaded image, a synthetic replay frame, or a camera snapshot through the selected detector. Show the decision, aligned mask, score, threshold, latency, and detector version in the station. Keep the two browser detectors usable when opening web/index.html directly. Records remain session-based until Phase 2.

## Current entry points

- station/server.py serves the station and accepts multipart images at POST /inspect. Model loading happens during import and a bad model path can prevent startup.
- web/app.js calls browser detectors directly from upload, replay, and live camera handlers. Its renderer and defect-label heuristics expect browser-specific scores.
- tools/train.py exports both ONNX models with a single grayscale input and a 160 × 256 score map. Model output scales differ from the browser residual scale.
- Dockerfile packages the station and runtime. README.md covers launching a model and testing it through the API.

## Request flow

1. Capture the input as an uploaded file or an encoded replay/camera frame. Snapshot the source, detector, and threshold.
2. For a browser detector, decode the image and use the built-in synthetic reference or the operator's uploaded references. For ONNX, send multipart data to the same-origin API.
3. Normalize successful results to a shared station record. Render split views through the Original, Heatmap, and Segmentation controls. Append one history row and update counters.
4. On failure, show the affected source and error. Leave the last completed inspection visible with its detector and source. Allow the operator to retry the failed input.

## API contract

| Endpoint | Contract |
|---|---|
| GET /health | Return station status and model readiness, public model name and version, recommended threshold if configured, and an operator-facing message when unavailable. |
| POST /inspect?threshold=… | Accept multipart image data and a finite positive threshold. Preserve the existing response fields reject, pixels, score, inference_ms, and mask_png. Add model name, model version, applied threshold, frame width and height, and the normalized inspection frame and heatmap as PNGs. |
| GET / | Serve the station with same-origin API access. Keep direct-file use available for browser inference. |

- Load the configured model once at startup. Validate expected input and output with a startup probe. Derive a stable version from the model artifact unless an explicit version is configured. Keep the station and health route available if the model fails to load.
- Resize through one server-side preprocessing path and return the exact inspected grayscale frame alongside its overlays. This keeps the mask aligned even if browser decoding or resizing handles the original differently.
- Keep the eight-pixel minimum for ONNX rejection. Report peak ONNX score and document that browser scores use the eighth-highest pixel. Use separate threshold controls or settings per detector. Require a configured or operator-entered ONNX threshold before inspection.
- Return 413 for oversized uploads, 422 for unreadable input or invalid parameters, 503 for an unavailable model, and 500 for unexpected inference or encoding failures. Give errors actionable messages without exposing local paths. Count inference time separately from decoding and rendering.

## Frontend work

| Surface | Change |
|---|---|
| Detector controls | Offer standardized residual, absolute residual, and deployed ONNX. Show readiness, version, and the threshold for the selected detector. Keep the Offline indicator explicit for direct-file use. |
| Upload | Enable ONNX upload when the model and threshold are ready. Require normal reference images for browser inspection of uploaded products. Support retrying the same file. |
| Replay | Encode generated frames and route them through the selected detector. Schedule the next frame after the current inspection finishes. Pause on API failure and retain the failed frame for retry. |
| Camera | Use the same submit path as replay. Request camera permission in a supported secure context. In ONNX mode, allow capture without normal reference images. Release camera tracks when stopped or switching sources. Label timed samples as frames. |
| Result and history | Show model identity, applied threshold, score definition, mask, decision, area, and latency. Use an anomaly label for ONNX unless class output exists. Keep defect heuristics for browser results and include detector and model version in CSV. |
| Error and loading | Show pending state, handle timeout and network errors, and allow only one inspection request at a time. Cancel or discard outdated responses after stopping or switching modes. Never count a failed request as a part. |
| Benchmark | Keep the existing synthetic browser comparison and its results labeled by detector. Capture the browser threshold independently of the ONNX threshold. |

## Build sequence

1. Update station/server.py with startup model validation, health reporting, and the expanded inspection response. Verify it with a small deterministic ONNX model and representative image fixtures.
2. Refactor web/app.js around a shared inspect-and-commit flow. Update web/index.html and web/style.css for detector selection, model status, pending state, and error recovery.
3. Wire ONNX upload first, then replay and camera. Check overlay alignment and repeated input handling before proceeding.
4. Update README.md with the LineSight QC name, sample model export, threshold configuration, launch commands, offline demo steps, and expected model status. Verify Docker still serves the app and API.

## Verification and acceptance

| Scenario | Passing result |
|---|---|
| Valid ONNX upload | API returns a result and the dashboard shows its exact decision, model version, threshold, and aligned mask. One row appears in history and CSV. |
| Missing or invalid model | Station loads, health explains the unavailable state, and the browser detectors remain usable. |
| Corrupt or oversized image | API rejects the input, the UI reports the cause, and counters stay unchanged. A valid retry succeeds. |
| Slow replay and pause | Requests never overlap. Stopping prevents late responses from updating the station. |
| Camera capture | Frames use the selected backend. Stopping releases the camera. Permission denial produces a visible message. |
| Offline regression | Opening web/index.html supports simulated inspection, overlays, benchmark, and CSV with no server. |
| Clean packaged launch | Docker serves the station, reports model readiness, and completes a real ONNX request using a mounted model. |

Phase 1 is complete when the acceptance scenarios pass and the README reproduces the upload-to-result demo. Persistent records, recipes, review queues, real-image benchmarking, and physical reject control belong to later phases.
