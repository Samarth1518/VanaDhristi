"""Two-stage wildlife analysis pipeline: MegaDetector ONNX + ConvNeXt-Tiny classifier."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from PIL import Image

from src.config import load_config
from src.detect import DetectorUnavailableError, LoadedDetector, detect_animals
from src.predict import UNCERTAIN_LABEL, LoadedModel, predict_topk
from src.utils import get_logger

logger = get_logger("vanadrishti.pipeline")

OUTSIDE_TARGET_LABEL = "Animal outside the 10 target species"
OUTSIDE_TARGET_NOTE = OUTSIDE_TARGET_LABEL
OVERLAP_NOTE = "overlaps another animal"
OVERLAP_COVERED_THRESHOLD = 0.30


def compute_box_overlaps(
    boxes: list[list[float]],
    covered_threshold: float = OVERLAP_COVERED_THRESHOLD,
) -> list[dict[str, Any]]:
    """Compute pairwise IoU and covered fraction for each box against all other boxes.

    A box is flagged as overlapping when another box covers more than `covered_threshold`
    of its area.
    """
    results: list[dict[str, Any]] = []
    n = len(boxes)
    for i in range(n):
        x1, y1, x2, y2 = boxes[i]
        area_i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        max_iou = 0.0
        max_covered = 0.0
        for j in range(n):
            if i == j:
                continue
            ox1, oy1, ox2, oy2 = boxes[j]
            ix1 = max(x1, ox1)
            iy1 = max(y1, oy1)
            ix2 = min(x2, ox2)
            iy2 = min(y2, oy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            area_j = max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1)
            union = area_i + area_j - inter
            iou = inter / union if union > 0.0 else 0.0
            covered = inter / area_i if area_i > 0.0 else 0.0
            if iou > max_iou:
                max_iou = iou
            if covered > max_covered:
                max_covered = covered
        results.append(
            {
                "max_iou": round(max_iou, 4),
                "max_covered_fraction": round(max_covered, 4),
                "overlaps": max_covered > covered_threshold,
            }
        )
    return results


def _build_animal_entry(
    bbox: list[float],
    crop: Image.Image,
    pred: dict[str, Any],
    outside_target_threshold: float,
    detector_confidence: Optional[float],
    overlap_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Construct a standardized animal result dict with three-way thresholds and overlap flags."""
    conf = float(pred["top_confidence"])
    outside = conf < outside_target_threshold
    overlaps = bool(overlap_info and overlap_info.get("overlaps"))
    is_unc = bool(pred["is_uncertain"]) or outside or overlaps

    if outside:
        species_label = OUTSIDE_TARGET_LABEL
    elif is_unc:
        species_label = UNCERTAIN_LABEL
    else:
        species_label = pred["top_label"]

    return {
        "box": bbox,
        "species": species_label,
        "raw_species": pred["top_label"],
        "confidence": conf,
        "uncertain": is_unc,
        "outside_target_species": outside,
        "outside_target_note": OUTSIDE_TARGET_NOTE if outside else "",
        "overlaps_another_animal": overlaps,
        "overlap_iou": float(overlap_info["max_iou"]) if overlap_info else 0.0,
        "overlap_covered_fraction": float(overlap_info["max_covered_fraction"]) if overlap_info else 0.0,
        "overlap_note": OVERLAP_NOTE if overlaps else "",
        "detector_confidence": detector_confidence,
        "top_class_idx": pred["top_class_idx"],
        "predictions": pred["predictions"],
        "crop_image": crop,
    }


def crop_with_padding(
    pil_image: Image.Image,
    bbox: list[float],
    pad_fraction: float = 0.10,
) -> Image.Image:
    """Crop `[x1, y1, x2, y2]` from `pil_image` with symmetric padding clamped to image bounds."""
    w, h = pil_image.size
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * pad_fraction
    pad_y = bh * pad_fraction

    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(w, int(round(x2 + pad_x)))
    cy2 = min(h, int(round(y2 + pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        return pil_image.convert("RGB")
    return pil_image.convert("RGB").crop((cx1, cy1, cx2, cy2))


def _fallback_whole_image(
    pil_image: Image.Image,
    loaded_model: LoadedModel,
    confidence_threshold: float,
    outside_target_threshold: float,
    reason: str,
) -> dict[str, Any]:
    """Run legacy whole-image classification when the detector is disabled or unavailable."""
    pred = predict_topk(
        pil_image,
        k=3,
        loaded_model=loaded_model,
        confidence_threshold=confidence_threshold,
    )
    w, h = pil_image.size
    animal_entry = _build_animal_entry(
        bbox=[0.0, 0.0, float(w), float(h)],
        crop=pil_image.convert("RGB"),
        pred=pred,
        outside_target_threshold=outside_target_threshold,
        detector_confidence=None,
        overlap_info=None,
    )
    species_label = animal_entry["species"]
    is_unc = animal_entry["uncertain"]
    return {
        "status": "uncertain" if is_unc else "animal",
        "animals": [animal_entry],
        "animal_count": 1,
        "species_counts": {species_label: 1},
        "detections": [],
        "used_detector": False,
        "fallback_reason": reason,
    }


def analyze_image(
    pil_image: Image.Image,
    loaded_model: Optional[LoadedModel] = None,
    detector: Optional[LoadedDetector] = None,
    use_detector: bool = True,
    conf_threshold: Optional[float] = None,
    min_box_fraction: Optional[float] = None,
    confidence_threshold: Optional[float] = None,
    outside_target_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Run the two-stage detector + classifier pipeline on a single PIL image.

    Stages:
      1. If `use_detector` is True, run `detect_animals`. If unavailable, fall back
         to whole-image classification (`used_detector=False`).
      2. If no detections above threshold -> status `"empty"`.
      3. If only `"person"` or `"vehicle"` detections -> status `"human_or_vehicle"` (never classified).
      4. For each `"animal"` box, crop with ~10% padding and run `src.predict.predict_topk`.
         Flag `"Uncertain: needs expert review"` below `confidence_threshold` (0.60) and
         `"possibly outside the 10 target species"` below `outside_target_threshold` (0.40).
    """
    cfg = load_config()
    det_cfg = cfg.get("detector", {})
    cls_th = float(
        confidence_threshold
        if confidence_threshold is not None
        else det_cfg.get("species_confident_threshold", cfg.get("confidence_threshold", 0.60))
    )
    out_th = float(
        outside_target_threshold
        if outside_target_threshold is not None
        else det_cfg.get("outside_target_threshold", 0.40)
    )

    if not use_detector:
        if loaded_model is None:
            raise RuntimeError("No classifier model provided for analysis.")
        return _fallback_whole_image(
            pil_image,
            loaded_model=loaded_model,
            confidence_threshold=cls_th,
            outside_target_threshold=out_th,
            reason="Detector disabled by user",
        )

    try:
        detections = detect_animals(
            pil_image,
            conf_threshold=conf_threshold,
            min_box_fraction=min_box_fraction,
            detector=detector,
        )
    except DetectorUnavailableError as exc:
        logger.warning("Detector unavailable (%s); using whole-image classifier fallback.", exc)
        if loaded_model is None:
            raise RuntimeError("Neither detector nor classifier is available.") from exc
        return _fallback_whole_image(
            pil_image,
            loaded_model=loaded_model,
            confidence_threshold=cls_th,
            outside_target_threshold=out_th,
            reason=str(exc),
        )

    if not detections:
        return {
            "status": "empty",
            "animals": [],
            "animal_count": 0,
            "species_counts": {},
            "detections": [],
            "used_detector": True,
            "fallback_reason": None,
        }

    animal_dets = [d for d in detections if d["category"] == "animal"]
    if not animal_dets:
        return {
            "status": "human_or_vehicle",
            "animals": [],
            "animal_count": 0,
            "species_counts": {},
            "detections": detections,
            "used_detector": True,
            "fallback_reason": None,
        }

    if loaded_model is None:
        raise RuntimeError("Classifier model is required to classify detected animal boxes.")

    overlaps = compute_box_overlaps([det["bbox"] for det in animal_dets])
    animal_results: list[dict[str, Any]] = []
    for det, ov in zip(animal_dets, overlaps):
        crop = crop_with_padding(pil_image, det["bbox"], pad_fraction=0.10)
        pred = predict_topk(
            crop,
            k=3,
            loaded_model=loaded_model,
            confidence_threshold=cls_th,
        )
        animal_results.append(
            _build_animal_entry(
                bbox=det["bbox"],
                crop=crop,
                pred=pred,
                outside_target_threshold=out_th,
                detector_confidence=det["confidence"],
                overlap_info=ov,
            )
        )

    species_counts = dict(Counter(item["species"] for item in animal_results))
    any_confident = any(not item["uncertain"] for item in animal_results)
    overall_status = "animal" if any_confident else "uncertain"

    return {
        "status": overall_status,
        "animals": animal_results,
        "animal_count": len(animal_results),
        "species_counts": species_counts,
        "detections": detections,
        "used_detector": True,
        "fallback_reason": None,
    }
