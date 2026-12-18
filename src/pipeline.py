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

OUTSIDE_TARGET_NOTE = "possibly outside the 10 target species"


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
    is_unc = bool(pred["is_uncertain"])
    conf = float(pred["top_confidence"])
    species_label = UNCERTAIN_LABEL if is_unc else pred["top_label"]
    w, h = pil_image.size
    animal_entry = {
        "box": [0.0, 0.0, float(w), float(h)],
        "species": species_label,
        "raw_species": pred["top_label"],
        "confidence": conf,
        "uncertain": is_unc,
        "outside_target_species": conf < outside_target_threshold,
        "outside_target_note": OUTSIDE_TARGET_NOTE if conf < outside_target_threshold else "",
        "detector_confidence": None,
        "top_class_idx": pred["top_class_idx"],
        "predictions": pred["predictions"],
        "crop_image": pil_image.convert("RGB"),
    }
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
    cls_th = float(confidence_threshold if confidence_threshold is not None else cfg.get("confidence_threshold", 0.60))
    det_cfg = cfg.get("detector", {})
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

    animal_results: list[dict[str, Any]] = []
    for det in animal_dets:
        crop = crop_with_padding(pil_image, det["bbox"], pad_fraction=0.10)
        pred = predict_topk(
            crop,
            k=3,
            loaded_model=loaded_model,
            confidence_threshold=cls_th,
        )
        is_unc = bool(pred["is_uncertain"])
        conf = float(pred["top_confidence"])
        outside = conf < out_th
        species_label = UNCERTAIN_LABEL if is_unc else pred["top_label"]
        animal_results.append(
            {
                "box": det["bbox"],
                "species": species_label,
                "raw_species": pred["top_label"],
                "confidence": conf,
                "uncertain": is_unc,
                "outside_target_species": outside,
                "outside_target_note": OUTSIDE_TARGET_NOTE if outside else "",
                "detector_confidence": det["confidence"],
                "top_class_idx": pred["top_class_idx"],
                "predictions": pred["predictions"],
                "crop_image": crop,
            }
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
