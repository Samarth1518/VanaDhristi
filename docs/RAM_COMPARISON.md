# VanaDrishti Process RSS & Peak Memory Comparison

Measured on Windows (Python 3.11.9, PyTorch 2.15.0+cpu, ONNX Runtime 1.32.0, `psutil.Process.memory_info().rss` and `peak_wset`).
Demo images:
- Single-animal image: `assets/samples/sample_tiger.jpg` ("Tiger", 1 animal detected)
- Two-animal image: `assets/samples/sample_asian_elephant.jpg` ("Asian elephant", 2 animals detected)

## main (baseline)

### Direct Pipeline (`src.predict` + `src.detect` + `src.pipeline` + `src.gradcam`)

| Stage | RSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: |
| 0. Process start | 19.5 | 19.5 |
| 1. Imports (`torch`, `onnxruntime`, `src.*`) | 465.7 | 465.7 |
| 2. Classifier loaded (`convnext_tiny`) | 684.9 | 684.9 |
| 3. Detector loaded (`mdv6-yolov10n.onnx`) | 729.3 | 729.3 |
| 4. `analyze_image` (1 animal: `sample_tiger.jpg`) | 673.2 | 757.6 |
| 5. After Grad-CAM (1 animal) | 907.2 | 909.0 |

### Streamlit `AppTest` (`app/app.py`, Identify page)

| Stage | RSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: |
| 0. Process start | 17.9 | 17.9 |
| 1. Imports (`AppTest`) | 66.2 | 66.2 |
| 2. Home page (classifier + detector cached) | 773.1 | 773.2 |
| 3. Identify page | 776.1 | 776.2 |
| 4. After sample + Grad-CAM (`Tiger`, 1 animal) | 972.3 | 973.2 |

## fix/identify-polish (before optimization, commit b14e334)

### Direct Pipeline (`sample_tiger.jpg`, 1 animal)

| Stage | RSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: |
| 0. Process start | 19.5 | 19.5 |
| 1. Imports | 465.3 | 465.3 |
| 2. Classifier loaded | 684.4 | 684.4 |
| 3. Detector loaded | 730.0 | 730.0 |
| 4. `analyze_image` (1 animal) | 674.4 | 758.3 |
| 5. After Grad-CAM (1 animal) | 908.6 | 910.4 |

### Streamlit `AppTest` (`Tiger` 1 animal & `Asian elephant` 2 animals)

| Scenario / Stage | RSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: |
| `Tiger` (1 animal) after Grad-CAM | 972.8 | 973.7 |
| `Asian elephant` (2 animals) after eager grid Grad-CAM | 968.9 | 989.6 |

## fix/identify-polish (after optimization)

### Direct Pipeline (`sample_tiger.jpg` 1 animal & `sample_asian_elephant.jpg` 2 animals)

| Stage | RSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: |
| 0. Process start | 19.5 | 19.5 |
| 1. Imports | 465.9 | 465.9 |
| 2. Classifier loaded | 685.2 | 685.2 |
| 3. Detector loaded (single-thread, no CPU mem arena) | 729.2 | 729.2 |
| 4. `analyze_image` (1 animal: `sample_tiger.jpg`) | 653.0 | 750.1 |
| 5. After Grad-CAM (1 animal: `sample_tiger.jpg`) | 669.2 | 750.1 |
| 6. `analyze_image` (2 animals: `sample_asian_elephant.jpg`) | 654.4 | 750.3 |
| 7. After sequential Grad-CAM (2 animals) | 679.1 | 750.3 |

### Streamlit `AppTest` (`Tiger` 1 animal & `Asian elephant` 2 animals)

| Scenario / Stage | RSS (MB) | Peak RSS (MB) |
| --- | ---: | ---: |
| `Tiger` (1 animal, default path, no button clicked) | 717.1 | 802.2 |
| `Asian elephant` (2 animals, before clicking button) | 700.3 | 801.5 |
| `Asian elephant` (2 animals, after clicking `"Show heatmaps for all animals"`) | 734.6 | 801.5 |

## Summary vs Merge Criteria

- **Default path (1 animal, no button clicked):**
  - Direct pipeline peak: **750.1 MB** vs `main` **909.0 MB** (`-158.9 MB`, well under `main + 60 MB`).
  - Streamlit `AppTest` peak: **802.2 MB** vs `main` **973.2 MB** (`-171.0 MB`, well under `main + 60 MB`).
- **2-animal image after clicking `"Show heatmaps for all animals"`:**
  - Streamlit `AppTest` peak: **801.5 MB** (under **900 MB** threshold).
  - Direct pipeline sequential 2-animal peak: **750.3 MB** (under **900 MB** threshold).
