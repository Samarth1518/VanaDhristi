# Ethics, Licensing & Limitations

## 1. Honest Scope Statement

VanaDrishti is **a free, India-focused wildlife species identification and activity analytics pipeline** built as a transparent final-year engineering project. It is **not** intended to replace or outperform large-scale, multi-million-image conservation platforms such as **MegaDetector** or **Wildlife Insights**, which are trained on vast proprietary and global field camera-trap archives.

---

## 2. Dataset Licensing & Attribution

- All training images are retrieved via the **GBIF Occurrence API** (prioritizing Research-Grade iNaturalist observations in India) filtered strictly to open licenses:
  - `CC0_1_0` (Public Domain Dedication)
  - `CC_BY_4_0` (Creative Commons Attribution 4.0)
  - `CC_BY_NC_4_0` (Creative Commons Attribution-NonCommercial 4.0)
- `data/metadata.csv` retains `image_url`, `license`, `creator`, `occurrence_key`, `state_province`, and `event_date` so every downloaded photograph has traceable attribution.
- Because `CC-BY-NC` imagery is included, VanaDrishti is intended strictly for **non-commercial research and educational use**.

---

## 3. Conservation Ethics & Anti-Poaching Safeguards

- **Zero Exact Coordinates:** `src/download.py` intentionally omits `decimalLatitude`, `decimalLongitude`, and coordinate uncertainty fields from `metadata.csv`. Only coarse `state_province` is kept.
- **Why this matters:** Publishing precise GPS coordinates of endangered or high-value Indian species—such as Bengal Tigers (*Panthera tigris*), Indian Leopards (*Panthera pardus*), Asian Elephants (*Elephas maximus*), Sloth Bears (*Melursus ursinus*), and Dholes (*Cuon alpinus*)—creates serious risks of poaching, snaring, and wildlife tourism disturbance.
- **Human-in-the-Loop Deferral:** Predictions below the `0.60` confidence threshold are flagged as **Uncertain: needs expert review** so low-confidence guesses do not corrupt ecological monitoring records or conflict mitigation decisions.

---

## 4. Technical & Ecological Limitations

1. **Domain Gap (Community Photos vs. Field Camera Traps):** iNaturalist/GBIF photographs are typically taken in daylight by human photographers with better framing and focus than automated trail cameras, which often capture motion blur, harsh flash, partial animals, and empty background frames.
2. **Simulated Night Evaluation:** `InfraredSim` provides a controlled synthetic benchmark for low-contrast monochrome inputs, but cannot replicate real near-infrared sensor physics (tapetum lucidum eye-shine, IR LED falloff, thermal noise).
3. **Observation-Level Split:** Grouping by `occurrence_key` prevents same-encounter leakage, but does not enforce geographic site separation across train and test sets.
4. **Closed-Set Assumption:** The classifier assigns probabilities across the 10 target species only; non-target species (e.g., peacock, langur, domestic cattle) or blank frames can still receive a high probability unless checked with the confidence threshold and Grad-CAM.
