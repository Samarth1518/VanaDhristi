# VanaDrishti — Indian Wildlife Species Identification, Grad-CAM Explainability & Activity Analytics

**Live Web App:** https://vanadhristi-samarth.streamlit.app/  
**Complete Project Guide (A–Z):** [understanding.md](understanding.md)

VanaDrishti is a final-year engineering project providing a reproducible, open-source CNN pipeline to identify 10 Indian wildlife species from camera-trap-style imagery, explain model predictions using **Grad-CAM**, and compute ecological activity/abundance analytics inside an interactive **Streamlit** application.

> **Benchmark Winner:** `convnext_tiny` — **89.60%** Test Accuracy, **89.63%** Macro F1, **72.40%** Simulated-Night Accuracy *(synthetic `InfraredSim`)*, with **98.56%** accuracy at **83.2%** coverage under the `0.60` confidence cutoff (see [results/comparison.md](results/comparison.md)).

---

## System Architecture

```
+-------------------------------------------------------------------+
| 1. DATA INGESTION (src/download.py)                               |
|    GBIF API (India, CC0/CC-BY/CC-BY-NC, iNaturalist Research)     |
|    -> Min side >= 224px, max side 512px JPEG, pHash deduplication |
|    -> data/raw/<species>/ + data/metadata.csv (NO lat/lon stored) |
+-------------------------------------------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
| 2. GROUP-STRATIFIED SPLIT & AUGMENTATION (src/dataset.py)         |
|    StratifiedGroupKFold by occurrence_key (80/10/10 train/val/test)|
|    -> Albumentations + InfraredSim (p=0.35) + MotionBlur/Dropout  |
+-------------------------------------------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
| 3. TWO-STAGE TRANSFER LEARNING (src/train.py -> Kaggle GPU)       |
|    Backbones: efficientnet_b0, resnet50, convnext_tiny            |
|    Stage 1: Frozen backbone (2 epochs) -> Stage 2: Full fine-tune |
|    -> outputs/<model>/{best.pth, metrics.json, curves, CM}        |
+-------------------------------------------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
| 4. MODEL SELECTION & EXPORT (src/compare.py)                      |
|    Ranks outputs/*/metrics.json -> results/comparison.{md,png}    |
|    -> Copies winning model to models/best.pth & class_names.json  |
+-------------------------------------------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
| 5. STREAMLIT WEB APP (app/app.py)                                 |
|    Home | Identify (+Grad-CAM) | Batch & Activity | Report | Ethics|
+-------------------------------------------------------------------+
```

---

## Target Species

1. Tiger (*Panthera tigris*)
2. Leopard (*Panthera pardus*)
3. Asian elephant (*Elephas maximus*)
4. Indian gaur (*Bos gaurus*)
5. Chital (*Axis axis*)
6. Sambar (*Rusa unicolor*)
7. Sloth bear (*Melursus ursinus*)
8. Wild boar (*Sus scrofa*)
9. Dhole (*Cuon alpinus*)
10. Jungle cat (*Felis chaus*)

---

## Setup Instructions

### 1. Create and Activate Virtual Environment (Python 3.10–3.12)

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install Dependencies

For local CPU machines:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-train.txt
```

If you have an NVIDIA CUDA GPU locally:
```bash
pip install -r requirements.txt -r requirements-train.txt
```

---

## Usage Workflow

### Step 1: Download & Split Dataset
```bash
# Quick test download (12 images per species)
python -m src.download --max-per-species 12

# Full resumable download (target: 250 images per species)
python -m src.download

# Build group-stratified splits (zero occurrence_key leakage)
python -m src.dataset --rebuild
```

### Step 2: Run Tests & Smoke Check
```bash
pytest -q
python scripts/smoke_test.py
```

### Step 3: Train Models (Kaggle GPU Recommended)
1. Package dataset and training code:
   ```bash
   python -m src.package_dataset
   ```
   This creates `VanaDrishti_data.zip`.
2. Upload `VanaDrishti_data.zip` as a private Kaggle Dataset named `vanadrishti-data`.
3. Import `notebooks/kaggle_train.ipynb` on Kaggle, enable **GPU Accelerator** and **Internet ON**, attach `vanadrishti-data`, and **Run All**.
4. Download `VanaDrishti_outputs.zip` and extract into `outputs/` and `results/`.

*(Optional local smoke training on CPU)*:
```bash
python -m src.train --model efficientnet_b0 --epochs 1 --subset 8 --device cpu
```

### Step 4: Compare Models & Export Best Weights
```bash
python -m src.compare
```
This writes `results/comparison.md`, `results/comparison.png`, and copies the best model's `best.pth` and `class_names.json` into `models/`.

## Detector Stage & Real-World Camera-Trap Evaluation
VanaDrishti includes an additive CPU animal-detection stage (`src/detect.py`, `src/pipeline.py`) powered by **MegaDetector V6 (`MDV6-yolov10n`)** exported to ONNX (`models/mdv6-yolov10n.onnx`, `9.29 MB`) and executed via `onnxruntime==1.32.0`:
- **Role:** Filters empty frames, rejects person/vehicle frames before species classification, crops detected animals with 10% padding, and counts multiple animals per frame (`group_size` per independent event).
- **Resource footprint:** `21.41 MB` RAM delta on detector load; `677.9 MB` total app RSS RAM with both `convnext_tiny` and `MDV6-yolov10n` loaded (`8.77 s` cold start + first inference); `44.27 ms/image` mean detector CPU latency.
- **Fallback:** If `onnxruntime` or the ONNX weights fail to load, the app silently falls back to whole-image classification (`"Detector unavailable, using classifier only"`).
- **Real-world benchmark (`results/realworld.md`):** On **359** images from LILA BC SWG Camera Traps (Vietnam/Laos), empty-frame recall is **79.7%** (precision **84.3%**), non-target uncertainty rate is **68.9%**, and confident accuracy on overlapping target species (`Sambar`, `Wild boar`) is **85.4%** (see [docs/DETECTOR_NOTES.md](docs/DETECTOR_NOTES.md) and [docs/REALWORLD_EVAL.md](docs/REALWORLD_EVAL.md)).

---

## Launch Streamlit App
```bash
streamlit run app/app.py
```

---

## UI and Visual Effects

The Streamlit interface ([app/app.py](app/app.py)) uses a forest-themed design system (`.streamlit/config.toml` + `app/ui/`):
- **Palette & Typography:** Deep canopy greens, bone (`#F6F3EA`) and mist (`#E8F1EA`) surfaces, amber accents, paired with `Fraunces` (headings), `Inter` (body), and `JetBrains Mono` (metrics).
- **Follow Text & Fireflies (Home Hero):** Subtle cursor-tracked letter tilt (`<= 8°`) and ~25 drifting firefly particles over a 3-layer Western Ghats SVG silhouette.
- **Night Patrol Flashlight Mode (Home Hero):** Toggleable dark mode where a `180px` radial light follows the cursor to reveal the 10 species as eye-glints.
- **A Day in the Forest (Home):** Scroll/time-lapse diel cycle transitioning Dawn → Day → Dusk → Night alongside ecological milestones.
- **Pond Ripple (Identify):** Lightweight 2D concentric water ripple above the upload zone.
- **Performance & Accessibility Fallbacks:** All animations share a `requestAnimationFrame` loop, pause when off-screen or hidden, honor `prefers-reduced-motion`, and automatically switch to a static **Still** mode on touch devices, low-core/low-RAM hardware (`<= 4`), slow frame times (`> 24 ms`), or via the hero **Skip animation** button. Each of the 5 pages also renders a distinct local HD forest background from `assets/backgrounds/`.

---

## Folder Guide

```text
VanaDrishti/
├── config.yaml                  # Central hyperparameters, species list, paths
├── requirements.txt             # App & inference dependencies
├── requirements-train.txt       # Additional training, download, and test dependencies
├── DEPLOY.md                    # Hugging Face Spaces deployment guide
├── app/app.py                   # 5-page Streamlit application
├── src/
│   ├── config.py                # YAML config loader
│   ├── utils.py                 # Seeding, logging, device, image helpers
│   ├── download.py              # GBIF/iNaturalist downloader + pHash dedup
│   ├── dataset.py               # StratifiedGroupKFold splits + Albumentations + InfraredSim
│   ├── train.py                 # Two-stage timm fine-tuning + evaluation metrics
│   ├── compare.py               # Model ranking + results/comparison.{md,png}
│   ├── detect.py                # MegaDetector V6 ONNX animal/person/vehicle detector
│   ├── pipeline.py              # Two-stage detector + classifier pipeline with fallback
│   ├── predict.py               # Top-k inference + 0.60 uncertainty flagging
│   ├── gradcam.py               # Architecture-aware Grad-CAM overlays
│   ├── analytics.py             # 30-min event grouping, activity guilds, RAI, Plotly charts
│   └── package_dataset.py       # Zips dataset + src/ for Kaggle upload
├── notebooks/kaggle_train.ipynb # Ready-to-run Kaggle GPU training notebook
├── scripts/smoke_test.py        # End-to-end automated pipeline verification
├── tests/                       # Pytest unit tests (leakage & analytics)
├── models/                      # Final chosen best.pth + class_names.json
├── outputs/                     # Per-model training runs and metrics.json
├── results/                     # Model comparison markdown and plots
└── docs/                        # Report template, Viva Q&A, Ethics & Limitations
```

### Identify Polish
- **All detected animals grid**: Displays up to 6 detected animal cards with lazy, cached per-`(image hash, box index)` Grad-CAM overlays controlled by the blend-opacity slider.
- **Three-way target wording**: Classifier confidence `>= 0.60` shows the species, `0.40` to `< 0.60` shows `Uncertain: needs expert review`, and `< 0.40` shows `Animal outside the 10 target species`.
- **Overlap flagging**: Boxes with `> 30%` area covered by another animal box are flagged as `overlaps another animal` and capped at `Uncertain: needs expert review` without changing the numeric confidence.
- **Scalable box labels**: `draw_detections` scales font size and box line width to image dimensions using matplotlib's bundled `DejaVuSans.ttf`, keeps labels inside image bounds without overlapping each other, and shortens long status text on boxes.
