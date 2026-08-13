# LineSight QC

Open **index.html** in a desktop browser. The inspection console runs locally without installation. The first panel contains a scratch. Switch between Original, Heatmap and Segmentation to see which pixels triggered rejection. Start the conveyor, watch the pass rate change, pause, and export the session CSV. Run comparison to measure both detectors on your machine.

## Inspecting real products

Fixture the camera and keep framing, focus, illumination and part orientation consistent. In Image inspection, select a batch of defect-free reference photos of the same part. Upload a test photo or start the live camera after granting permission. Live mode samples one frame per second. Each frame is logged as one inspection. For continuous moving parts, synchronize frame capture to a part-present trigger before using counts as production throughput. The browser keeps session records in memory and shows the latest 30. Export before closing.

Both browser detectors resize to 256 × 160 grayscale and compare each pixel against its normal-reference mean. One normalizes by local training variation, the other uses a fixed scale. A five-pixel neighborhood suppresses noise. Eight pixels above threshold trigger rejection. The displayed anomaly score is the eighth-highest pixel score. The heatmap shows residual strength and the segmentation view shows the decision mask. Shape and intensity heuristics assign scratch-like, crack-like and dent-like signatures. Other deviations can be rejected without a known class. Adjusting the detector or threshold affects subsequent inspections.

## Benchmark

The offline comparison uses separate seeds for training and evaluation. It evaluates 30 clean and 30 defective synthetic panels, covering scratches, cracks, dents and irregular inclusions. AUROC ranks defective versus normal panels, IoU measures foreground overlap, pixel accuracy includes background, and false rejection measures rejected clean panels. Latency times the detector on the local device. These measurements characterize the generator only.

## Learned models and ONNX inference

For model development use Python 3.11 in a virtual environment. Install the runtime and training dependencies:

    pip install -r requirements.txt
    pip install torch==2.7.1 onnx==1.18.0

Train a nearest-neighbor patch detector with **only normal training images**, or a compact U-Net with annotated training images:

    python train.py patch data/train/good patch.onnx
    python train.py unet data/train/images unet.onnx --masks data/train/masks --epochs 20

For U-Net, masks mirror the image tree with .png extensions. Foreground is nonzero. Normal images need all-zero masks. Split by physical part or acquisition batch before training. MVTec AD provides category-specific normal training images and defect masks for evaluation. Preserve its test split. For supervised experiments prepare a separate labeled training split. With VisA use its image labels and available pixel annotations. NEU classification images require separate mask annotation for U-Net. Datasets and pretrained weights are supplied by the operator.

The patch model uses pooled grayscale patch descriptors and a sampled normal memory bank. It is a lightweight nearest-neighbor baseline. The U-Net learns supervised binary masks. Each exports a fixed-shape ONNX score map. Select a model-specific threshold on validation data and freeze it before testing. Threshold units differ between the browser detectors, patch distances and U-Net outputs.

### Serving a model

PowerShell:

    $env:MODEL_PATH=(Resolve-Path patch.onnx).Path
    uvicorn server:app --host 127.0.0.1 --port 8000

Visit http://localhost:8000 for the offline-capable dashboard or http://localhost:8000/docs for interactive model inspection. POST an image to the model API. Replace the example threshold with the value selected during calibration.

    curl.exe -F "image=@panel.png" "http://localhost:8000/inspect?threshold=0.12"

The API returns the reject decision, anomalous pixel count, maximum model score, model latency and a base64-encoded PNG mask. The browser station runs its own reference detectors. The API runs the exported model with ONNX Runtime CPU. For Docker, place the model in a local models folder:

    docker build -t visioninspect .
    docker run --rm -p 127.0.0.1:8000:8000 -v "${PWD}/models:/models:ro" -e MODEL_PATH=/models/patch.onnx visioninspect

## Deployment scope

The delivered reject signal is a software decision. Factory integration requires validation on representative lots, part triggering, PLC communication, reject timing, and confirmation that the correct physical part was removed. The repository includes the two browser baselines, patch-distance training, and U-Net training. YOLO, full PatchCore, EfficientAD, TensorRT and C++ are additional implementation options from the original brief.
