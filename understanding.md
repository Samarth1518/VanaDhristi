# VanaDrishti — Complete A-to-Z Project Guide (`understanding.md`)

**Live Web App:** https://vanadhristi-samarth.streamlit.app/  
**GitHub Repository:** https://github.com/Samarth1518/VanaDhristi  

VanaDrishti (*"Eyes of the Forest"*) is an end-to-end, open-source Convolutional Neural Network (CNN) system that identifies **10 Indian wildlife species** from camera-trap-style photographs, explains every prediction visually using **Grad-CAM**, and transforms batch uploads into **ecological activity and abundance analytics** inside a forest-themed **Streamlit** web application.

---

## 1. Why VanaDrishti Is Useful (Problem & Conservation Impact)

1. **Solves the Camera-Trap Bottleneck:** Motion-triggered wildlife camera traps placed along forest trails and waterholes generate thousands of images per survey. Manually sorting every frame delays biodiversity reporting and human–wildlife conflict response.
2. **Tailored to Indian Fauna:** Focuses on 10 ecologically critical Indian mammals—including threatened predators (*Tiger*, *Leopard*, *Dhole*), megaherbivores (*Asian elephant*, *Indian gaur*), prey cervids (*Chital*, *Sambar*), *Sloth bear*, *Wild boar*, and *Jungle cat*.
3. **Explainable & Safe (Human-in-the-Loop):** Rather than acting as an opaque black box, VanaDrishti produces **Grad-CAM heatmaps** showing which visual features (stripes, spots, antlers, ears) drove the prediction, and automatically flags predictions below **60% confidence** as **`Uncertain: needs expert review`**.
4. **Ecological Insights Beyond Classification:** Raw photo counts overestimate stationary animals lingering in front of a lens. VanaDrishti groups consecutive detections of the same species at the same camera within **30 minutes** into **independent capture events**, classifies diel activity guilds (**Nocturnal**, **Diurnal**, **Crepuscular**, **Cathemeral**), and computes **Relative Abundance Index (RAI per 100 camera-days)**.
5. **100% Free & Ethically Designed:** Uses zero paid APIs or keys, preserves creator/license attribution, and **never** downloads, stores, or displays exact GPS coordinates (`decimalLatitude`/`decimalLongitude`) of endangered wildlife.

---

## 2. How the System Works (A-to-Z Pipeline)

```text
[1. Data Ingestion: src/download.py]
   GBIF API (India, Human Observation, CC0/CC-BY/CC-BY-NC, iNaturalist Research-Grade)
   -> Min side >= 224px, Max side 512px JPEG, pHash perceptual deduplication
   -> 2,500 images (250 per species) + data/metadata.csv (no lat/lon)
        |
        v
[2. Leakage-Free Split & Augmentations: src/dataset.py]
   StratifiedGroupKFold grouped strictly by occurrence_key
   -> 2,000 train (200/class) | 250 val (25/class) | 250 test (25/class)
   -> Albumentations: RandomResizedCrop, Flip, ColorJitter, MotionBlur,
      GaussNoise, CoarseDropout, and InfraredSim (night simulation, p=0.35)
        |
        v
[3. Two-Stage Transfer Learning on Kaggle GPU: src/train.py]
   Models compared: ConvNeXt-Tiny, ResNet-50, EfficientNet-B0
   Stage 1 (2 epochs): Frozen backbone, train classifier head (lr=1e-3)
   Stage 2 (up to 18 epochs): Full network fine-tune (lr=2e-4, AdamW, cosine LR,
           label smoothing 0.1, inverse-frequency class weights, early stopping)
        |
        v
[4. Model Comparison & Export: src/compare.py]
   Ranks outputs/*/metrics.json by Macro F1 -> results/comparison.{md,png}
   -> Exports winner (convnext_tiny) into models/{best.pth, class_names.json, model_info.json}
        |
        v
[5. Interactive Web App: app/app.py -> Streamlit Community Cloud]
   Home | Identify (+Grad-CAM) | Batch & Activity (30-min events, RAI) | Model Report | About & Ethics
```

---

## 3. Complete Tech Stack (What Each Tool Does & Why It Was Chosen)

| Layer | Technology | What It Does | Why It Was Chosen |
|---|---|---|---|
| **Language & Env** | Python `3.11.9` + `.venv` | Core runtime and isolated dependency environment | Broad wheel compatibility across PyTorch, Albumentations, OpenCV, and Streamlit Cloud |
| **Deep Learning** | `PyTorch` + `torchvision` | Tensor computation, automatic differentiation, mixed-precision GPU training (`AMP`), CPU inference | Industry standard for research reproducibility and clean `state_dict` deployment |
| **Model Zoo** | `timm` (`1.0+`) | Provides ImageNet-pretrained `convnext_tiny`, `resnet50`, and `efficientnet_b0` architectures | Unified API (`timm.create_model`) allowing fair apples-to-apples comparison across CNN families |
| **Augmentations** | `Albumentations` + custom `InfraredSim` | Applies crop, blur, noise, occlusion, and synthetic monochrome night transforms during training/eval | Fast OpenCV-backed transforms and easy custom `ImageOnlyTransform` subclassing for night simulation |
| **Explainability** | `pytorch-grad-cam` (`grad-cam`) | Computes gradient-weighted Class Activation Maps (`GradCAM`) over the final spatial feature block | Explains *why* the CNN chose a species and catches spurious background reliance |
| **Data & Splitting** | `scikit-learn`, `pandas`, `numpy` | `StratifiedGroupKFold` splitting, confusion matrices, classification reports, Macro F1, event tables | Guarantees zero `occurrence_key` leakage across train/val/test while balancing species proportions |
| **Image & Hashing** | `Pillow`, `opencv-python-headless`, `imagehash` | EXIF orientation/timestamp reading, JPEG resizing, perceptual hashing (`phash`) deduplication | `opencv-python-headless` avoids GUI/X11 `libGL` errors on Linux cloud containers |
| **Data Sourcing** | `requests`, `tqdm`, GBIF API | Queries open-licensed Indian wildlife observations and downloads images concurrently (`ThreadPoolExecutor`) | Free, standardized biodiversity metadata with explicit Creative Commons license filtering |
| **Web UI & Charts** | `Streamlit`, `Plotly`, `matplotlib`, `seaborn` | 5-page web interface, interactive polar clock & activity charts, confusion matrices, training curves | Rapid Python-native web deployment with built-in file upload, caching (`@st.cache_resource`), and CSV export |
| **Configuration** | `PyYAML` (`config.yaml`) | Centralizes seed (`42`), species list, split ratios, thresholds (`0.60`), and dawn/dusk windows | Keeps hyperparameters reproducible without editing Python code |
| **Training Compute** | Kaggle GPU (`notebooks/kaggle_train.ipynb`) | Runs full 20-epoch training of all 3 backbones on free cloud GPU | Solves local CPU-only hardware constraints cleanly |
| **Version Control & LFS** | `Git` + `Git LFS` (`.gitattributes`) | Tracks source code and stores `models/best.pth` (`106.21 MB`) cleanly beyond GitHub's 100 MB limit | Enables seamless cloning/deployment on GitHub and Streamlit Cloud |
| **Cloud Hosting** | Streamlit Community Cloud | Hosts `app/app.py` directly from GitHub `main` at `https://vanadhristi-samarth.streamlit.app/` | Zero-cost public hosting with native Streamlit support and Git LFS checkout |
| **Testing** | `pytest` + `AppTest` + `scripts/smoke_test.py` | Unit tests for split leakage & 30-min event math + headless end-to-end UI rendering tests | Verifies correctness after every code or UI change |

---

## 4. Deep Dive: How Each Feature Works Internally

### A. Leakage-Free Dataset Splitting (`src/dataset.py`)
In wildlife citizen-science data, one animal encounter (`occurrence_key`) often has 2–4 photographs taken seconds apart. If one photo goes into `train` and another into `test`, the model memorizes the background instead of learning the species.  
VanaDrishti prevents this in two stages:
1. **Perceptual Deduplication (`src/download.py`):** Computes `imagehash.phash()` per image and discards near-duplicates (Hamming distance `<= 4`).
2. **Group-Stratified Split (`src/dataset.py`):** Uses `StratifiedGroupKFold(n_splits=10)` grouped by `occurrence_key` across all `1,909` unique sightings (`2,500` images total), yielding **200 train / 25 val / 25 test** per species with **zero shared `occurrence_key`s** across splits.

### B. Two-Stage Transfer Learning & `InfraredSim` (`src/train.py`, `src/dataset.py`)
- **Stage 1 (Head Warmup, 2 epochs):** Freezes the ImageNet-pretrained backbone (`set_backbone_trainable(model, False)`) and trains only the new 10-class head at `lr = 1e-3` so random head gradients do not corrupt pretrained filters.
- **Stage 2 (Full Fine-Tuning, up to 18 epochs):** Unfreezes all layers at `lr = 2e-4` using `AdamW`, cosine annealing with linear warmup, gradient clipping (`1.0`), inverse-frequency class weights, label smoothing (`0.1`), and early stopping (`patience = 5`).
- **`InfraredSim`:** Because GBIF/iNaturalist photos are mostly daytime RGB while camera traps switch to monochrome IR at night, `InfraredSim` converts images to grayscale, shifts gamma, reduces contrast, adds Gaussian sensor noise, and applies a slight cool tint (`p = 0.35` in training, `p = 1.0` with fixed seed on the simulated-night test set).

### C. Confidence Cutoff & Grad-CAM (`src/predict.py`, `src/gradcam.py`)
- **0.60 Uncertainty Cutoff:** Softmax probabilities are checked against `confidence_threshold = 0.60`. Below `0.60`, the UI flags **`Uncertain: needs expert review`** instead of forcing a potentially wrong label.
- **Architecture-Aware Grad-CAM:** Maps the final spatial feature layer per backbone:
  - `convnext_tiny`: `model.stages[-1].blocks[-1]`
  - `resnet50`: `model.layer4[-1]`
  - `efficientnet_b0`: `model.conv_head`

### D. Temporal Event Grouping & Activity Analytics (`src/analytics.py`)
1. **Timestamp Extraction (`get_timestamp`):** Reads EXIF `DateTimeOriginal` / `DateTimeDigitized` / `DateTime`; if missing, parses filename patterns like `YYYYMMDD_HHMMSS`; otherwise applies the sidebar fallback timestamp (or demo timestamps for the sample batch).
2. **30-Minute Independent Events (`build_events`):** Sorts detections by `(camera_id, species, timestamp)`. Consecutive photos of the same species at the same camera within `30 minutes` merge into **1 independent event**; gaps `> 30 minutes` start a new event.
3. **Diel Activity Guilds (`classify_activity_pattern`):** Using `config.yaml` hour windows (`dawn [5,8)`, `day [8,17)`, `dusk [17,20)`, `night [20,5)`):
   - `>= 60%` night events → **Nocturnal**
   - `>= 60%` day events → **Diurnal**
   - `>= 50%` dawn + dusk events → **Crepuscular**
   - Otherwise → **Cathemeral**
4. **Relative Abundance Index (`relative_abundance_index`):**  
   `RAI = (Independent Events / Total Camera-Days) × 100`

---

## 5. Observed Benchmark Results (Real Kaggle GPU Run)

From [results/comparison.md](results/comparison.md) and `outputs/*/metrics.json` (evaluated on the 250 held-out test images):

| Model | Params (M) | Size (MB) | Day Test Acc | Macro F1 | Night-Sim Acc* | CPU Speed (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| **`convnext_tiny` (Selected)** | **27.83** | **106.21** | **89.60%** | **89.63%** | 72.40% | 70.74 |
| `resnet50` | 23.53 | 90.04 | 84.40% | 84.36% | **73.60%** | 76.90 |
| `efficientnet_b0` | **4.02** | **15.60** | 78.00% | 77.93% | 69.60% | **37.82** |

*\*Night-Sim Acc is **SIMULATED** via `InfraredSim` transforms on test images—not real near-infrared camera-trap captures.*

**`convnext_tiny` Confidence vs. Coverage (Justifying the `0.60` Cutoff):**
- Threshold `0.50`: `88.4%` coverage (`221/250`) → `96.83%` accuracy
- **Threshold `0.60` (Active Cutoff):** **`83.2%` coverage (`208/250`) → `98.56%` accuracy**
- Threshold `0.70`: `78.8%` coverage (`197/250`) → `99.49%` accuracy
- Threshold `0.80`: `71.2%` coverage (`178/250`) → `100.0%` accuracy

---

## 6. Repository File Guide

- [config.yaml](config.yaml): Master configuration (seed `42`, species list, split ratios, `0.60` threshold, `30` min gap, activity windows, training hyperparameters).
- `src/`: Core ML & data pipeline (`download.py`, `dataset.py`, `train.py`, `compare.py`, `predict.py`, `gradcam.py`, `analytics.py`, `package_dataset.py`, `config.py`, `utils.py`).
- `app/`: Streamlit frontend ([app/app.py](app/app.py)) and UI modules (`app/ui/theme.py`, `theme.css`, `effects.py`, `components.py`, `plotly_theme.py`).
- `assets/`: Sample test-split photos (`assets/samples/` + `CREDITS.csv`), 5 per-page forest wallpapers (`assets/backgrounds/`), and custom logos (`assets/logos/`).
- `models/`: Production weights (`best.pth` via Git LFS), `class_names.json`, and `model_info.json`.
- `outputs/` & `results/`: Per-model training history, `metrics.json`, training curves, confusion matrices, and `comparison.{md,png}`.
- `notebooks/kaggle_train.ipynb`: Kaggle GPU training notebook.
- `tests/` & `scripts/smoke_test.py`: Automated verification suite (`test_split_no_leakage.py`, `test_analytics.py`, `test_ui.py`).
- `docs/`: Academic report template (`REPORT_TEMPLATE.md`), 25 viva questions (`VIVA_QA.md`), and ethics documentation (`ETHICS_AND_LIMITATIONS.md`).

---

## 7. How to Use VanaDrishti

### A. Using the Live Website (https://vanadhristi-samarth.streamlit.app/)
Use the left sidebar navigation (`01 HOME` → `05 ABOUT AND ETHICS`):
1. **`01 HOME`:** View live model KPIs, inspect all 10 target species cards (or expand the table), explore the interactive Western Ghats hero (*Night Patrol: flashlight mode* reveals hidden species silhouettes with your cursor), and step through *A day in the forest*.
2. **`02 IDENTIFY`:** Upload any wildlife image (`.jpg`, `.png`, `.webp`) **or** click any 1-click **Try a sample** button. Review the confidence ring, `Confident` / `Uncertain: needs expert review` status, top-3 bars, and drag the **Heatmap blend opacity (%)** slider on the Grad-CAM overlay.
3. **`03 BATCH AND ACTIVITY`:** Upload multiple camera-trap images (set Camera Trap ID and fallback date/time in the sidebar and click **Apply Batch Settings**) **or** click **Load sample batch (Demo)**. Explore the 4 tabs: **Results table** (with CSV download), **Events**, **Activity patterns** (24-hour shaded polar clock + diel guilds), and **Abundance (RAI)**.
4. **`04 MODEL REPORT`:** Compare `convnext_tiny`, `resnet50`, and `efficientnet_b0` metrics, inspect confusion matrices, training curves, day vs. simulated-night tables, and confidence-vs-coverage calibration.
5. **`05 ABOUT AND ETHICS`:** Review the methodology timeline, 4 documented limitations, zero-geolocation conservation policy, and open-source acknowledgements.

### B. Running Locally (PowerShell on Windows)
```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Launch Streamlit app locally
streamlit run app/app.py

# 3. Run unit tests & end-to-end smoke check
pytest -q
python scripts/smoke_test.py --skip-download

# 4. Re-run model comparison if outputs/ changes
python -m src.compare
```

---

## 8. Detector Stage

VanaDrishti adds a lightweight two-stage detection pipeline (`src/detect.py` + `src/pipeline.py`) ahead of the `convnext_tiny` classifier:
- **Model & Runtime:** MegaDetector V6 (`MDV6-yolov10n`, 2.27M params) exported to `models/mdv6-yolov10n.onnx` (`9.29 MB`) and executed via `onnxruntime==1.32.0` (`CPUExecutionProvider`).
- **Measured Footprint:** `21.41 MB` RAM delta on detector load (`677.9 MB` total process RSS with both `convnext_tiny` and `MDV6-yolov10n` loaded; `8.77 s` cold start + 1st inference; `44.27 ms/image` mean detector CPU latency).
- **Pipeline Behaviour:** Empty frames return `status="empty"`; person/vehicle-only frames return `status="human_or_vehicle"` without species classification; animal boxes are cropped with 10% padding and classified via `src/predict.py`, flagging `< 0.60` as `"Uncertain: needs expert review"` and `< 0.40` as `"possibly outside the 10 target species"`. Multi-animal frames record `animal_count` and per-event `group_size`.
- **Real-World Check (359 LILA BC SWG Camera Trap images):** Empty-frame recall **79.7%** (precision **84.3%**), non-target uncertainty rate **68.9%**, and confident accuracy on overlapping target species (`Sambar`, `Wild boar`) **85.4%** (`results/realworld.json`).
- **Safe Fallback:** If the detector cannot load or run, `analyze_image` silently falls back to whole-image classification (`"Detector unavailable, using classifier only"`).

---

## 9. Limitations & Ethics Summary

- **Domain Gap:** Training images come from iNaturalist/GBIF (generally sharper and better framed than motion-triggered trail cameras).
- **Simulated Night Scores:** `Night-Sim` metrics measure performance on synthetic `InfraredSim` transforms, not real hardware near-infrared photos.
- **Observation vs. Station Split:** Grouping by `occurrence_key` blocks same-sighting leakage, though physical camera-station separation requires field site IDs.
- **Zero Coordinates:** Exact GPS latitude/longitude fields are never stored or displayed to protect endangered Indian wildlife from poaching.

### Identify Polish
- **Three-way classification display:** `>= 0.60` shows the species name, `0.40–<0.60` shows `Uncertain: needs expert review`, and `< 0.40` shows `Animal outside the 10 target species`, accompanied by the note that VanaDrishti only knows 10 Indian species.
- **Overlap handling:** `compute_box_overlaps` checks pairwise IoU and covered fraction; if another animal box covers `> 30%` of a box, it is flagged `overlaps another animal` and its displayed status is capped at `Uncertain: needs expert review` while preserving the raw numeric confidence and original crop.
- **Per-animal Grad-CAM & scaled boxes:** `page_identify` renders an **All detected animals** grid (up to 6 cards) with cached Grad-CAM overlays, and `draw_detections` scales font/line widths proportionally with bundled `DejaVuSans.ttf` while avoiding label collisions.
