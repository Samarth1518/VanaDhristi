# VanaDrishti Detector Stage Notes

## Chosen Option: Option B — MegaDetector V6 (`MDV6-yolov10n`) via ONNX Runtime

### Why Option B Instead of Option A (`PytorchWildlife`)
A dry-run check of `PytorchWildlife==1.3.1` showed that it pulls in `gradio<5`, `supervision`, `ultralytics`, `yolov5`, `roboflow`, `tensorboard`, `pytorch-lightning`, and `opencv-python` (non-headless), while downgrading `pillow` and `pandas`. On Streamlit Community Cloud (CPU-only, ~1 GB RAM, Python 3.11, no `libGL`), `opencv-python` and ~80+ transitive dependencies risk installation failures and memory exhaustion.

Instead, we exported the smallest official MegaDetector V6 compact model (`MDV6-yolov10n`, 2.27M parameters, 6.6 GFLOPs) to ONNX (`models/mdv6-yolov10n.onnx`) and run it directly with `onnxruntime` (`CPUExecutionProvider`) + `numpy` + `Pillow`.

### Measured Specifications (Local CPU Benchmark)
- **Inference package:** `onnxruntime==1.32.0` (`requirements.txt`: `onnxruntime>=1.16.0`, CPU-only)
- **Model:** `MDV6-yolov10n` (MegaDetector V6 compact YOLOv10n, classes: `0: animal`, `1: person`, `2: vehicle`)
- **Model file (`models/mdv6-yolov10n.onnx`):** `9.29 MB` (under 50 MB; committed directly without Git LFS)
- **RAM delta on load:** `21.41 MB` (total standalone detector process RSS: `129.99 MB`)
- **CPU inference time (640x640, 20 runs):** `44.27 ms/image` mean (`42.62 ms/image` median)
- **Input / Output:** `images` `(1, 3, 640, 640)` float32 RGB in `[0, 1]` -> `output0` `(1, 7, 8400)`

### Licences
- **`MDV6-yolov10n` weights (PyTorchWildlife / Ultralytics YOLOv10n):** `AGPL-3.0`
- **`onnxruntime`:** `MIT`
