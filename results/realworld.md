# Real-World Camera-Trap Evaluation

- **Dataset:** SWG Camera Traps (Vietnam/Laos, LILA BC) (`CDLA-Permissive-1.0`)
- **Images evaluated:** 359 (empty: 148, human/vehicle: 6, overlapping target species: 120, non-target Asian wildlife: 85)
- **Mean CPU latency:** 290.1 ms/img (legacy classifier only: 161.2 ms/img)

> **Caveat:** SWG Camera Traps are from Vietnam and Laos, not India. Only two target species overlap directly (`Wild boar` / *Sus scrofa* and `Sambar` / *Rusa unicolor*). The primary goal of this benchmark is measuring empty-frame filtering, human/vehicle rejection, and uncertainty flagging on real field camera-trap imagery.

## Key Results

| Metric | New Pipeline (Detector + Classifier) | Legacy Classifier Only |
| --- | --- | --- |
| Empty-frame recall | 79.7% (118/148) | 0.0% (100% forced into a species; 7/148 at ≥60% conf) |
| Empty-frame precision | 84.3% (118/140) | N/A |
| Human/vehicle rejection (exact `human_or_vehicle`) | 0.0% (0/6) | 0.0% (0/6 forced at ≥60% conf) |
| Human/vehicle rejected as non-animal (`human_or_vehicle` or `empty`) | 33.3% (2/6) | 0.0% |
| Non-target animals flagged uncertain (<0.60, among detected) | 68.9% (51/74) | N/A |
| Non-target animals flagged `<0.40 outside target` (among detected) | 40.5% (30/74) | N/A |
| Overlapping target species raw top-1 accuracy (on detected) | 49.5% (55/111) | 32.5% (39/120) |
| Overlapping target species confident accuracy (≥0.60) | 85.4% (35/41) | 78.3% (18/23) |

## Per-Species Breakdown (Overlapping Target Species Only)

| Species | Total | Detected as Animal | Raw Top-1 Acc (Detected) | Confident Acc (≥0.60) | End-to-End Raw Acc |
| --- | --- | --- | --- | --- | --- |
| Sambar | 60 | 57 | 50.9% | 79.2% | 48.3% |
| Wild boar | 60 | 54 | 48.1% | 94.1% | 43.3% |
