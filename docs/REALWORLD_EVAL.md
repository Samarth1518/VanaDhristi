# Real-World Camera-Trap Evaluation (`SWG Camera Traps`)

## Dataset & Sample
- **Source:** [SWG Camera Traps (Vietnam & Laos)](https://lila.science/datasets/swg-camera-traps) on LILA BC (`CDLA-Permissive-1.0`).
- **Why SWG Camera Traps:** It is a genuine tropical Asian forest camera-trap dataset containing empty frames, vehicles, non-target Asian wildlife, and two species that directly overlap VanaDrishti's 10 Indian target classes (`Wild boar` / *Sus scrofa*, labelled `eurasian_wild_pig`, and `Sambar` / *Rusa unicolor*, labelled `sambar`).
- **Sample size:** **359 images** in `data/realworld_test/` (indexed in `data/realworld_test/labels.csv`):
  - `empty`: 148
  - `target_species` (`Sambar`: 60, `Wild boar`: 60): 120
  - `non_target_animal` (`large_antlered_muntjac`, `stump_tailed_macaque`, `common_palm_civet`, `asiatic_black_bear`, `leopard_cat`): 85
  - `human_or_vehicle` (`vehicle`): 6 *(Note: `human` frames in SWG metadata returned HTTP 403/404 from public GCS storage for privacy protection, so only the 6 publicly accessible `vehicle` frames were included.)*

## Important Caveat
Most LILA BC camera-trap datasets are not from India, and even SWG Camera Traps (Vietnam/Laos) only overlaps 2 of our 10 target species (`Sambar` and `Wild boar`). Therefore, species-level accuracy is reported **only** for those 2 overlapping classes, while the primary purpose of this evaluation is testing empty-frame filtering, non-animal rejection, and uncertainty flagging on real field camera-trap imagery.

## Measured Results (`scripts/eval_realworld.py` -> `results/realworld.json`)
- **Empty-frame detection:** Precision **84.3%** (`118/140`), Recall **79.7%** (`118/148`). By contrast, the legacy whole-image classifier forced **100%** of empty frames into a species label (`7/148` at `>= 60%` confidence).
- **Human/vehicle rejection (`vehicle` only, n=6):** **0.0%** (`0/6`) labelled `human_or_vehicle`; **33.3%** (`2/6`) rejected as non-animal (`empty`). The remaining 4 vehicle frames were mis-detected as `animal` by the compact YOLOv10n detector.
- **Non-target Asian wildlife (n=85):** 74 detected as `animal`, 11 missed as `empty`. Among the 74 detected frames, **68.9%** (`51/74`) were flagged `"Uncertain: needs expert review"` (`< 0.60`), and **40.5%** (`30/74`) were flagged `"possibly outside the 10 target species"` (`< 0.40`).
- **Overlapping target species (n=120: 60 Sambar, 60 Wild boar):**
  - **New pipeline (crop + classify):** Raw top-1 accuracy on detected animals **49.6%** (`55/111`); confident accuracy (`>= 0.60`) **85.4%** (`35/41`: Sambar **79.2%**, Wild boar **94.1%**).
  - **Legacy whole-image classifier:** Raw top-1 accuracy **32.5%**; confident accuracy **78.3%**. Cropping around the detected animal improved raw top-1 accuracy by **+17.1 percentage points** on real camera-trap frames.
- **Mean CPU latency:** `290.15 ms/image` for the full two-stage pipeline vs `161.20 ms/image` for the legacy classifier alone.
