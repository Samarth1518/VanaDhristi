# VanaDrishti: Explainable Indian Wildlife Species Identification and Diel Activity Analytics Using Transfer Learning

> **Instructions for Final Report Preparation:** Replace all `[To be filled from ...]` placeholders with actual values from `data/splits.csv`, `results/comparison.md`, and `outputs/*/metrics.json` after completing Kaggle GPU training. Never fabricate or estimate metrics.

---

## Abstract

Automated wildlife monitoring using motion-triggered camera traps generates thousands of images per survey, creating a manual bottleneck for forest departments and ecologists. **VanaDrishti** is an end-to-end, open-source computer vision and ecological analytics pipeline designed for ten key Indian wildlife species (*Panthera tigris*, *Panthera pardus*, *Elephas maximus*, *Bos gaurus*, *Axis axis*, *Rusa unicolor*, *Melursus ursinus*, *Sus scrofa*, *Cuon alpinus*, and *Felis chaus*). Using open-licensed GBIF/iNaturalist imagery, leakage-free observation-grouped splitting (`StratifiedGroupKFold` by `occurrence_key`), two-stage CNN fine-tuning (`EfficientNet-B0`, `ResNet-50`, `ConvNeXt-Tiny`), synthetic night-vision (`InfraredSim`) augmentation, Grad-CAM explainability, and 30-minute independent event grouping, VanaDrishti delivers both species identification and actionable activity/abundance insights through a Streamlit web interface.

*[Summary results placeholder: Insert final best model, Test Accuracy, Macro F1, and Simulated-Night Accuracy from `results/comparison.md`.]*

---

## 1. Introduction

India hosts globally critical populations of large mammals across fragmented forest corridors and protected reserves. Non-invasive camera trapping is widely used to monitor population trends, habitat occupancy, and human–wildlife conflict, yet manual sorting of captured frames delays conservation action. While global platforms exist, students, local researchers, and regional forest offices benefit from transparent, zero-cost, reproducible pipelines tailored to Indian fauna with interpretable predictions and temporal activity analytics.

---

## 2. Problem Statement

Given camera-trap-style wildlife images across 10 Indian mammal species:
1. Classify the species accurately while handling class imbalance and challenging conditions (partial occlusion, motion blur, low-light / monochrome IR appearance).
2. Prevent inflated accuracy caused by near-duplicate photographs from the same wildlife sighting appearing in both training and test splits.
3. Provide visual explainability (**Grad-CAM**) and uncertainty deferral (`confidence < 0.60`) so ecologists can audit predictions.
4. Aggregate timestamped batch predictions into independent capture events (30-minute threshold) to estimate diel activity guilds (nocturnal, diurnal, crepuscular, cathemeral) and Relative Abundance Index (RAI).

---

## 3. Literature Review & Existing Systems

*(Expand with formal citations during thesis writing.)*

| System / Paper | Primary Scope | Key Strengths | Comparison with VanaDrishti |
|---|---|---|---|
| **MegaDetector** (Microsoft AI for Earth / LILA) | Bounding-box detection of `animal`, `person`, `vehicle` | Generalizes strongly across global camera traps; filters empty frames | MegaDetector is an object detector without Indian species classification or Streamlit activity analytics; complementary as a future pre-filter. |
| **Wildlife Insights** (Google / Conservation Intl.) | Cloud platform for global camera-trap species ID & project management | Massive multi-million image training set; full survey workflows | Proprietary/cloud-hosted ecosystem; VanaDrishti is lightweight, locally runnable, open-source, and focused on 10 Indian species with Grad-CAM. |
| **Wildbook / HotSpotter** | Individual animal re-identification (stripes, spots, flukes) | Identifies unique individuals for capture–recapture population estimates | Operates at individual ID level rather than multi-species classification + diel activity guild analytics. |

---

## 4. System Design

*(Include text architecture diagram from `README.md` and UI screenshots after running the app.)*

Key modules:
- `src/download.py`: GBIF backbone taxon resolution, licensed image retrieval, Pillow validation, perceptual hash deduplication.
- `src/dataset.py`: `StratifiedGroupKFold` group split by `occurrence_key`, Albumentations augmentations + `InfraredSim`.
- `src/train.py`: Two-stage fine-tuning (`head_only` -> `full_finetune`) with class-weighted cross-entropy and label smoothing (`0.1`).
- `src/gradcam.py`: Architecture-specific Grad-CAM overlays (`pytorch-grad-cam`).
- `src/analytics.py`: EXIF/filename timestamp extraction, 30-min event clustering, diel activity classification, RAI, and Plotly dashboards.
- `app/app.py`: 5-page Streamlit deployment interface.

---

## 5. Dataset

Images are sourced from GBIF (`country=IN`, `mediaType=StillImage`, `basisOfRecord=HUMAN_OBSERVATION`, licenses `CC0_1_0`, `CC_BY_4_0`, `CC_BY_NC_4_0`, prioritizing Research-Grade iNaturalist observations). Exact coordinates (`decimalLatitude`/`decimalLongitude`) are excluded.

### Table 5.1: Dataset Distribution per Species and Split

*Observed counts from `data/splits.csv` (2,500 images across 1,909 unique `occurrence_key` observations):*

| Species | Scientific Name | Train | Val | Test | Total |
|---|---|---:|---:|---:|---:|
| Tiger | *Panthera tigris* | 200 | 25 | 25 | 250 |
| Leopard | *Panthera pardus* | 200 | 25 | 25 | 250 |
| Asian elephant | *Elephas maximus* | 200 | 25 | 25 | 250 |
| Indian gaur | *Bos gaurus* | 200 | 25 | 25 | 250 |
| Chital | *Axis axis* | 200 | 25 | 25 | 250 |
| Sambar | *Rusa unicolor* | 200 | 25 | 25 | 250 |
| Sloth bear | *Melursus ursinus* | 200 | 25 | 25 | 250 |
| Wild boar | *Sus scrofa* | 200 | 25 | 25 | 250 |
| Dhole | *Cuon alpinus* | 200 | 25 | 25 | 250 |
| Jungle cat | *Felis chaus* | 200 | 25 | 25 | 250 |
| **Total** | | **2,000** | **250** | **250** | **2,500** |

---

## 6. Methodology

1. **Leakage-Free Splitting:** `occurrence_key` grouping ensures all images from one observation reside strictly in one split (`80%` train, `10%` val, `10%` test).
2. **Data Augmentation:** Training uses `RandomResizedCrop(0.5–1.0)`, `HorizontalFlip`, `ColorJitter`, `MotionBlur`, `GaussNoise`, `CoarseDropout`, and `InfraredSim` (`p=0.35`).
3. **Training Strategy:**
   - Stage 1 (2 epochs): Frozen backbone, train classifier head (`AdamW`, `lr=1e-3`).
   - Stage 2 (up to 18 epochs): Unfreeze full network (`lr=2e-4`, cosine schedule with warmup, gradient clipping `1.0`, early stopping `patience=5`).
   - Loss: Inverse-frequency class weights + label smoothing (`0.1`).
4. **Evaluation:** Top-1 Accuracy, Macro F1, Per-Class F1, Confusion Matrix, CPU Latency (ms/image), Accuracy-vs-Coverage across confidence thresholds (`0.5–0.9`), and deterministic `InfraredSim` test evaluation (**simulated night score**).

---

## 7. Experiments and Results

### Table 7.1: Model Comparison (Populated by `src/compare.py`)

*[Paste contents of `results/comparison.md` here after running `python -m src.compare`.]*

| Model | Params (M) | Size (MB) | Test Acc (%) | Macro F1 (%) | Night-Sim Acc* (%) | CPU Speed (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| `efficientnet_b0` | - | - | - | - | - | - |
| `resnet50` | - | - | - | - | - | - |
| `convnext_tiny` | - | - | - | - | - | - |

*\*Night-Sim Acc is evaluated using the synthetic `InfraredSim` transform and does not represent real infrared camera-trap imagery.*

### Table 7.2: Confidence Threshold vs. Coverage (Best Model)

*[To be filled from `outputs/<best_model>/metrics.json` -> `confidence_coverage`.]*

| Threshold | Coverage (%) | Retained Accuracy (%) | Retained / Total |
|---:|---:|---:|---:|
| 0.50 | - | - | - |
| 0.60 | - | - | - |
| 0.70 | - | - | - |
| 0.80 | - | - | - |
| 0.90 | - | - | - |

---

## 8. Ablation Studies (Optional / Future Experiment)

*[Placeholder for controlled ablations once GPU training is complete:]*
1. **Effect of `InfraredSim` Augmentation:** Compare `efficientnet_b0` trained with `InfraredSim(p=0.35)` vs `InfraredSim(p=0.0)` on both Day Test and Night-Sim Test sets.
2. **Effect of Two-Stage Fine-Tuning:** Compare 2-epoch frozen head warmup + full fine-tune vs immediate end-to-end fine-tuning.

---

## 9. Limitations

1. **Source Domain Gap:** GBIF/iNaturalist photographs are generally clearer and better framed than field camera-trap images.
2. **Simulated Night Evaluation:** `InfraredSim` approximates monochrome IR contrast and noise, but real camera-trap IR flash creates distinct eye-shine, motion blur, and overexposure artifacts.
3. **Observation Grouping vs. Location Grouping:** Splits prevent same-sighting leakage via `occurrence_key`, not geographic station-level separation.
4. **Empty-Frame Filtering:** Assumes uploaded images contain an animal (no empty/blank-frame detector stage yet).

---

## 10. Future Work

- **Real Camera-Trap Fine-Tuning:** Evaluate and domain-adapt on labeled Indian field camera-trap surveys (in partnership with wildlife institutes) and add an empty-frame detector (e.g., MegaDetector pre-crop).
- **Individual Re-Identification:** Integrate pattern-matching embeddings (similar to Wildbook/HotSpotter) for Tiger stripe and Leopard rosette identification.
- **Edge Deployment:** Export winning `EfficientNet-B0` model to ONNX/TFLite for offline ranger tablets.

---

## 11. Conclusion

*[Summarize final observed test results, chosen deployment architecture, and practical conservation utility after training completes.]*

---

## 12. References

1. GBIF.org (2026). *GBIF Occurrence Search API*. https://www.gbif.org/developer/occurrence
2. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
3. He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
4. Liu, Z., et al. (2022). *A ConvNet for the 2020s (ConvNeXt)*. CVPR.
5. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
6. Beery, S., et al. (2019). *Efficient Pipeline for Camera Trap Image Review (MegaDetector)*. arXiv:1907.06772.
