# VanaDrishti — Final-Year Project Viva Q&A (25 Questions)

### 1. What problem does VanaDrishti solve?
It automates species identification for 10 Indian wildlife species from camera-trap-style images, explains predictions visually using Grad-CAM, flags uncertain predictions for human review, and computes ecological activity and relative abundance metrics from batch uploads.

### 2. Why did you choose Transfer Learning instead of training a CNN from scratch?
With ~250 images per class (~2,500 total), a deep CNN trained from scratch would severely overfit. Transfer learning reuses rich edge, texture, and shape representations learned on ImageNet (~1.2M images) and adapts them to Indian wildlife.

### 3. Which three CNN architectures did you compare and why?
- **EfficientNet-B0:** Lightweight (~5.3M params), compound-scaled, ideal for CPU deployment (Streamlit / Hugging Face Spaces).
- **ResNet-50:** Classic residual architecture (~25.6M params), strong baseline with skip connections preventing vanishing gradients.
- **ConvNeXt-Tiny:** Modernized CNN (~28.6M params) adopting Vision Transformer design choices (7x7 depthwise kernels, LayerNorm) while keeping CNN efficiency.

### 4. What is two-stage fine-tuning, and why use it?
In Stage 1 (first 2 epochs), the pretrained backbone is frozen and only the randomly initialized classifier head is trained at a higher LR (`1e-3`). This prevents large random gradients from corrupting pretrained feature filters before Stage 2 unfreezes the entire network at a lower LR (`2e-4`).

### 5. Why did you use `AdamW` and a cosine learning rate schedule with warmup?
`AdamW` decouples weight decay from adaptive gradient updates, improving generalization over standard Adam. Warmup stabilizes early unfreezing steps, and cosine decay smoothly lowers the learning rate into a flatter minimum.

### 6. How did you handle class imbalance in the dataset?
Some species (e.g., Dhole or Jungle cat) may have fewer observations on GBIF than Tigers or Elephants. We compute inverse-frequency class weights from the training split and pass them to `CrossEntropyLoss`, penalizing minority-class errors more heavily.

### 7. Why did you use Label Smoothing (`0.1`)?
Instead of hard `0/1` targets, label smoothing sets targets to `0.9` for the true class and distributes `0.1` across others. This prevents overconfident logits, improves calibration, and makes our `0.60` confidence threshold more reliable.

### 8. Why is Macro F1 more informative than Top-1 Accuracy alone?
Top-1 Accuracy can be dominated by frequent classes. Macro F1 averages the F1 score equally across all 10 species, exposing poor performance on rare species immediately.

### 9. What does a Confusion Matrix tell you in this project?
It shows exactly which species pairs get confused—for example, visually similar cervids like **Chital** vs **Sambar**, or spotted felids like **Tiger** vs **Leopard** in partial crops—guiding targeted data collection or augmentation.

### 10. How did you prevent data leakage during train/val/test splitting?
Multiple photos from the same wildlife sighting share an `occurrence_key` in GBIF. We used `StratifiedGroupKFold` grouped by `occurrence_key` so all photos of one encounter stay in a single split. We also ran perceptual hashing (`imagehash.phash`) to remove near-duplicate uploads.

### 11. Why isn't `occurrence_key` grouping identical to camera-station grouping?
An `occurrence_key` groups one observation event, whereas two different sightings at the same forest trail still share the exact same background tree/rock. True camera-trap evaluation requires splitting by physical camera station ID when available.

### 12. What is the `InfraredSim` augmentation and why is it included?
Real camera traps switch to monochrome infrared flash at night. Since GBIF/iNaturalist images are mostly daytime RGB photos, `InfraredSim` simulates grayscale conversion, reduced contrast, gamma shifts, sensor noise, and slight tint during training (`p=0.35`) to improve robustness on dark/monochrome inputs.

### 13. Why is the Night-Sim test score called "SIMULATED"?
Because it applies `InfraredSim` synthetically to RGB test images rather than testing on genuine hardware-captured near-infrared camera-trap photos (which exhibit unique artifacts like eye-shine and flash falloff). Claiming simulated scores as real night accuracy would be scientifically dishonest.

### 14. Why use `CoarseDropout` and `MotionBlur` during training?
Camera traps often capture moving animals (blur) or animals partially hidden behind grass, branches, or frame edges (occlusion). These augmentations force the CNN to rely on multiple body cues rather than a single visible patch.

### 15. How does Grad-CAM work at a high level?
Grad-CAM computes the gradients of the target class score with respect to the feature maps of the final convolutional layer, global-average-pools those gradients to get channel importance weights, and takes a ReLU-weighted sum of the feature maps to produce a spatial localization heatmap.

### 16. Which target layers did you select for Grad-CAM across architectures?
- `resnet50`: `model.layer4[-1]`
- `efficientnet_b0`: `model.conv_head`
- `convnext_tiny`: last block's depthwise/feature layer in `model.stages[-1]`
These layers preserve spatial grid structure right before global pooling.

### 17. How do you interpret a Grad-CAM heatmap for a wildlife prediction?
Warm colors (red/yellow) mark pixels that strongly drove the prediction (e.g., tiger stripes or elephant trunk). If warm regions focus on background foliage instead of the animal, it warns of dataset bias or spurious correlation.

### 18. Why is there a `0.60` confidence threshold ("Uncertain: needs expert review")?
In ecological surveys, false positives distort species presence and abundance estimates. Deferring low-confidence predictions (`< 0.60`) to human biologists trades a small reduction in automation coverage for higher accuracy on retained detections, verified via the accuracy-vs-coverage curve.

### 19. How does `src/analytics.py` extract timestamps from uploaded images?
It first inspects EXIF metadata tags (`DateTimeOriginal`, `DateTimeDigitized`, `DateTime`), then falls back to regex timestamp patterns in filenames (such as `YYYYMMDD_HHMMSS`), and finally allows manual date/time input in the Streamlit UI.

### 20. What is an "independent capture event" and why use a 30-minute gap?
A motion-triggered camera often takes burst sequences of the same animal lingering in front of the lens. Grouping consecutive detections of the same species at the same camera within 30 minutes into one independent event prevents overcounting stationary individuals.

### 21. How are Nocturnal, Diurnal, Crepuscular, and Cathemeral activity patterns classified?
Using configured 24-hour windows (Dawn 05–08, Day 08–17, Dusk 17–20, Night 20–05): `>=60%` night events -> **Nocturnal**; `>=60%` day events -> **Diurnal**; `>=50%` dawn+dusk -> **Crepuscular**; otherwise -> **Cathemeral** (active across both day and night).

### 22. What is Relative Abundance Index (RAI)?
`RAI = (Independent Events / Total Camera-Days) * 100`. It normalizes detection counts by sampling effort (how long cameras were active), allowing fair comparison across surveys of different durations.

### 23. Why do you never store latitude or longitude in `metadata.csv`?
Geotagged locations of endangered Indian species like Tigers, Leopards, and Dholes can be exploited by poachers or cause disturbance if datasets are shared publicly. Omitting exact coordinates follows wildlife data ethics.

### 24. Why did you choose `opencv-python-headless` over `opencv-python`?
`opencv-python` links desktop GUI libraries (`libGL`, X11) that frequently fail in headless Linux containers like Streamlit Cloud, Docker, or Hugging Face Spaces. `opencv-python-headless` avoids those dependencies while keeping all image processing functions.

### 25. How does VanaDrishti differ from MegaDetector or Wildlife Insights?
MegaDetector is an animal/person/vehicle object detector, and Wildlife Insights is a large cloud ecosystem. VanaDrishti is a lightweight, free, India-focused 10-species classifier with built-in Grad-CAM explainability and diel activity analytics designed for transparency and student reproducibility.
