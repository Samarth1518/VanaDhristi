"""Lightweight CPU animal detector using MegaDetector V6 (MDV6-yolov10n) via ONNX Runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import get_project_root, load_config
from src.utils import get_logger

logger = get_logger("vanadrishti.detect")

DETECTOR_CATEGORIES: dict[int, str] = {
    0: "animal",
    1: "person",
    2: "vehicle",
}


class DetectorUnavailableError(RuntimeError):
    """Raised when the ONNX detector cannot be imported, loaded, or executed."""


@dataclass
class LoadedDetector:
    """Container holding an ONNX Runtime InferenceSession and detector config."""

    session: Any
    input_name: str
    input_size: int
    model_path: Path


_DEFAULT_DETECTOR: Optional[LoadedDetector] = None


def _resolve_detector_cfg(config_path: Optional[str | Path] = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    det_cfg = cfg.get("detector", {}) if isinstance(cfg, dict) else {}
    return {
        "model_path": det_cfg.get("model_path", "models/mdv6-yolov10n.onnx"),
        "input_size": int(det_cfg.get("input_size", 640)),
        "conf_threshold": float(det_cfg.get("conf_threshold", 0.20)),
        "iou_threshold": float(det_cfg.get("iou_threshold", 0.45)),
        "min_box_fraction": float(det_cfg.get("min_box_fraction", 0.01)),
    }


def load_detector(
    model_path: Optional[str | Path] = None,
    input_size: Optional[int] = None,
    config_path: Optional[str | Path] = None,
) -> Optional[LoadedDetector]:
    """Lazily load the ONNX detector session. Returns None on any failure."""
    global _DEFAULT_DETECTOR
    try:
        import onnxruntime as ort
    except Exception as exc:
        logger.warning("onnxruntime unavailable (%s); detector disabled.", exc)
        return None

    try:
        det_cfg = _resolve_detector_cfg(config_path)
        rel_path = Path(model_path) if model_path is not None else Path(det_cfg["model_path"])
        resolved_path = rel_path if rel_path.is_absolute() else get_project_root() / rel_path
        if not resolved_path.exists():
            logger.warning("Detector weights not found at %s; detector disabled.", resolved_path)
            return None

        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        sess_opts.intra_op_num_threads = 1
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.enable_mem_pattern = False
        session = ort.InferenceSession(
            str(resolved_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_name = session.get_inputs()[0].name
        size = int(input_size if input_size is not None else det_cfg["input_size"])
        loaded = LoadedDetector(
            session=session,
            input_name=input_name,
            input_size=size,
            model_path=resolved_path,
        )
        _DEFAULT_DETECTOR = loaded
        logger.info("Loaded ONNX detector from %s (input_size=%d)", resolved_path, size)
        return loaded
    except Exception as exc:
        logger.warning("Failed to load ONNX detector (%s); falling back to classifier only.", exc)
        return None


def _get_or_load_detector(detector: Optional[LoadedDetector] = None) -> LoadedDetector:
    if detector is not None:
        return detector
    if _DEFAULT_DETECTOR is not None:
        return _DEFAULT_DETECTOR
    loaded = load_detector()
    if loaded is None:
        raise DetectorUnavailableError("Detector unavailable")
    return loaded


def _letterbox(
    pil_image: Image.Image,
    target_size: int,
) -> tuple[np.ndarray, float, float, float]:
    """Resize and pad RGB PIL image to square (target_size, target_size)."""
    rgb = pil_image.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_x = (target_size - new_w) / 2.0
    pad_y = (target_size - new_h) / 2.0

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    paste_x = int(round(pad_x - 0.1))
    paste_y = int(round(pad_y - 0.1))
    canvas.paste(resized, (paste_x, paste_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = arr.transpose(2, 0, 1)[None, ...]
    return np.ascontiguousarray(chw), scale, float(paste_x), float(paste_y)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure-NumPy greedy Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def detect_animals(
    pil_image: Image.Image,
    conf_threshold: Optional[float] = None,
    min_box_fraction: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    detector: Optional[LoadedDetector] = None,
) -> list[dict[str, Any]]:
    """Detect animals, people, and vehicles in a PIL image.

    Returns a list of dicts sorted by confidence descending, each containing:
      - ``bbox``: ``[x1, y1, x2, y2]`` in original image pixel coordinates
      - ``category``: ``"animal"`` | ``"person"`` | ``"vehicle"``
      - ``confidence``: float in ``[0, 1]``

    Raises:
        DetectorUnavailableError: If the ONNX detector is unavailable or fails.
    """
    loaded = _get_or_load_detector(detector)
    det_cfg = _resolve_detector_cfg()
    conf_th = float(conf_threshold if conf_threshold is not None else det_cfg["conf_threshold"])
    min_frac = float(min_box_fraction if min_box_fraction is not None else det_cfg["min_box_fraction"])
    iou_th = float(iou_threshold if iou_threshold is not None else det_cfg["iou_threshold"])

    orig_w, orig_h = pil_image.size
    if orig_w <= 0 or orig_h <= 0:
        return []

    tensor, scale, pad_x, pad_y = _letterbox(pil_image, loaded.input_size)
    try:
        raw_out = loaded.session.run(None, {loaded.input_name: tensor})[0]
    except Exception as exc:
        raise DetectorUnavailableError(f"ONNX inference failed: {exc}") from exc

    # Output shape is (1, 7, 8400) -> transpose to (8400, 7): [cx, cy, w, h, cls0, cls1, cls2]
    preds = raw_out[0]
    if preds.ndim == 2 and preds.shape[0] in (7, 6) and preds.shape[1] > preds.shape[0]:
        preds = preds.T

    cls_scores = preds[:, 4:]
    class_ids = cls_scores.argmax(axis=1)
    confs = cls_scores.max(axis=1)

    mask = confs >= conf_th
    if not np.any(mask):
        return []

    preds = preds[mask]
    class_ids = class_ids[mask]
    confs = confs[mask]

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))

    img_area = float(orig_w * orig_h)
    box_areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_mask = (box_areas / img_area) >= min_frac
    if not np.any(area_mask):
        return []

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)[area_mask]
    class_ids = class_ids[area_mask]
    confs = confs[area_mask]

    detections: list[dict[str, Any]] = []
    for cls_id in np.unique(class_ids):
        cls_mask = class_ids == cls_id
        cls_boxes = boxes_xyxy[cls_mask]
        cls_confs = confs[cls_mask]
        kept = _nms_boxes(cls_boxes, cls_confs, iou_threshold=iou_th)
        category = DETECTOR_CATEGORIES.get(int(cls_id), "animal")
        for idx in kept:
            b = cls_boxes[idx]
            detections.append(
                {
                    "bbox": [round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2]), 1), round(float(b[3]), 1)],
                    "category": category,
                    "confidence": round(float(cls_confs[idx]), 4),
                }
            )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def compute_label_style(width: int, height: int) -> tuple[int, int]:
    """Return (font_size_px, box_line_width_px) scaled to the image's shorter side."""
    short_side = max(1, min(int(width), int(height)))
    font_size = int(round(max(12.0, min(28.0, short_side * 0.022))))
    line_width = max(2, min(6, int(round(short_side * 0.005))))
    return font_size, line_width


def _load_label_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load the bundled DejaVuSans font from matplotlib so local and cloud renders match."""
    try:
        import matplotlib

        font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=font_size)
    except Exception:
        pass
    return ImageFont.load_default()


def _format_box_label(animal_idx: int, ar: dict[str, Any]) -> str:
    """Shorten long status labels for compact bounding-box tags."""
    sp = str(ar.get("species", ""))
    sp_conf = float(ar.get("confidence", 0.0))
    if ar.get("outside_target_species") or "outside" in sp.lower():
        short_sp = "Outside target"
    elif ar.get("uncertain") or "uncertain" in sp.lower():
        short_sp = "Uncertain"
    else:
        short_sp = sp
    return f"#{animal_idx + 1} {short_sp} ({sp_conf:.0%})"


def _rect_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _place_label_rect(
    x1: float,
    y1: float,
    y2: float,
    pill_w: float,
    pill_h: float,
    img_w: float,
    img_h: float,
    placed_rects: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    """Choose a label pill position clamped inside the image that avoids existing labels."""
    max_x = max(0.0, img_w - pill_w)
    max_y = max(0.0, img_h - pill_h)
    base_x = min(max(0.0, x1), max_x)

    candidates_y = [
        y1 - pill_h - 2.0,
        y1 + 2.0,
        y2 + 2.0,
    ]
    # Add stepped vertical candidates in case boxes share similar top coordinates
    for step in range(1, 5):
        candidates_y.append(y1 + 2.0 + step * (pill_h + 3.0))

    best_rect: Optional[tuple[float, float, float, float]] = None
    best_overlap = float("inf")
    for cy in candidates_y:
        ly = min(max(0.0, cy), max_y)
        rect = (base_x, ly, min(img_w, base_x + pill_w), min(img_h, ly + pill_h))
        overlap = sum(_rect_overlap_area(rect, prev) for prev in placed_rects)
        if overlap == 0.0:
            return rect
        if overlap < best_overlap:
            best_overlap = overlap
            best_rect = rect
    return best_rect if best_rect is not None else (base_x, 0.0, min(img_w, base_x + pill_w), min(img_h, pill_h))


def draw_detections(
    pil_image: Image.Image,
    detections: list[dict[str, Any]],
    animal_results: Optional[list[dict[str, Any]]] = None,
) -> Image.Image:
    """Return a copy of `pil_image` annotated with detector bounding boxes and labels."""
    annotated = pil_image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font_size, line_width = compute_label_style(annotated.width, annotated.height)
    font = _load_label_font(font_size)
    color_map = {
        "animal": "#4CAF50",
        "person": "#E0A030",
        "vehicle": "#E05A47",
    }

    animal_idx = 0
    placed_rects: list[tuple[float, float, float, float]] = []
    pad_x = max(4, font_size // 3)
    pad_y = max(2, font_size // 5)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cat = det["category"]
        conf = det["confidence"]
        color = color_map.get(cat, "#4CAF50")

        label = f"{cat} {conf:.0%}"
        if cat == "animal" and animal_results and animal_idx < len(animal_results):
            label = _format_box_label(animal_idx, animal_results[animal_idx])
            animal_idx += 1

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        tb = draw.textbbox((0, 0), label, font=font)
        tw = float(tb[2] - tb[0])
        th = float(tb[3] - tb[1])
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y

        rect = _place_label_rect(
            x1=float(x1),
            y1=float(y1),
            y2=float(y2),
            pill_w=pill_w,
            pill_h=pill_h,
            img_w=float(annotated.width),
            img_h=float(annotated.height),
            placed_rects=placed_rects,
        )
        placed_rects.append(rect)
        draw.rectangle([rect[0], rect[1], rect[2], rect[3]], fill=color)
        draw.text((rect[0] + pad_x - tb[0], rect[1] + pad_y - tb[1]), label, fill="#FFFFFF", font=font)

    return annotated
