"""Inference helpers for VanaDrishti wildlife species prediction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import timm
import torch
from PIL import Image

from src.config import load_config, resolve_project_path
from src.dataset import get_eval_transforms
from src.utils import get_device, get_logger

logger = get_logger("vanadrishti.predict")

UNCERTAIN_LABEL = "Uncertain: needs expert review"


@dataclass
class LoadedModel:
    """Container holding an initialized PyTorch model and inference metadata."""

    model: torch.nn.Module
    class_names: list[str]
    model_name: str
    img_size: int
    device: torch.device


_DEFAULT_LOADED: Optional[LoadedModel] = None


def load_model(
    weights_path: str | Path,
    class_names_path: str | Path,
    model_name: str = "efficientnet_b0",
    img_size: int = 224,
    device_arg: str = "auto",
) -> LoadedModel:
    """Load trained weights and class labels for inference.

    Args:
        weights_path: Path to saved PyTorch state_dict (.pth).
        class_names_path: Path to JSON list of ordered class names.
        model_name: timm architecture name matching the weights.
        img_size: Input spatial dimension expected by the model.
        device_arg: Target device ('auto', 'cpu', 'cuda', 'mps').

    Returns:
        LoadedModel instance ready for inference.
    """
    global _DEFAULT_LOADED
    w_path = Path(weights_path)
    c_path = Path(class_names_path)

    if not w_path.exists():
        raise FileNotFoundError(f"Model weights not found at: {w_path}")
    if not c_path.exists():
        raise FileNotFoundError(f"Class names file not found at: {c_path}")

    with c_path.open("r", encoding="utf-8") as handle:
        class_names: list[str] = json.load(handle)

    device = get_device(device_arg)
    model = timm.create_model(model_name, pretrained=False, num_classes=len(class_names))
    state_dict = torch.load(w_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    loaded = LoadedModel(
        model=model,
        class_names=class_names,
        model_name=model_name,
        img_size=img_size,
        device=device,
    )
    _DEFAULT_LOADED = loaded
    logger.info("Loaded model '%s' (%d classes) from %s", model_name, len(class_names), w_path)
    return loaded


def discover_default_model(config_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Locate trained model artifacts in models/ or fallback to outputs/*/best.pth."""
    cfg = load_config(config_path)
    models_dir = resolve_project_path(cfg, "models_dir")
    outputs_dir = resolve_project_path(cfg, "outputs_dir")

    candidate_weights = models_dir / "best.pth"
    candidate_classes = models_dir / "class_names.json"
    info_path = models_dir / "model_info.json"

    if candidate_weights.exists() and candidate_classes.exists():
        model_name = "efficientnet_b0"
        img_size = int(cfg.get("img_size", 224))
        if info_path.exists():
            with info_path.open("r", encoding="utf-8") as handle:
                info = json.load(handle)
                model_name = info.get("model_name", model_name)
                img_size = int(info.get("img_size", img_size))
        return {
            "weights_path": candidate_weights,
            "class_names_path": candidate_classes,
            "model_name": model_name,
            "img_size": img_size,
        }

    # Fallback: check outputs/<model>/best.pth
    if outputs_dir.exists():
        for m_dir in sorted(outputs_dir.iterdir()):
            w = m_dir / "best.pth"
            c = m_dir / "class_names.json"
            if m_dir.is_dir() and w.exists() and c.exists():
                return {
                    "weights_path": w,
                    "class_names_path": c,
                    "model_name": m_dir.name,
                    "img_size": int(cfg.get("img_size", 224)),
                }

    return None


@torch.inference_mode()
def predict_topk(
    pil_image: Image.Image,
    k: int = 3,
    loaded_model: Optional[LoadedModel] = None,
    confidence_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Predict top-k wildlife species for a PIL image with uncertainty flagging.

    Args:
        pil_image: Input RGB PIL Image.
        k: Number of top predictions to return.
        loaded_model: LoadedModel instance (uses last loaded model if omitted).
        confidence_threshold: Confidence cutoff below which prediction is marked uncertain.

    Returns:
        Dictionary containing top-k predictions, top_label, top_confidence,
        top_class_idx, is_uncertain, and status_text.
    """
    lm = loaded_model or _DEFAULT_LOADED
    if lm is None:
        raise RuntimeError("No model loaded. Call load_model(...) before predict_topk(...).")

    if confidence_threshold is None:
        cfg = load_config()
        confidence_threshold = float(cfg.get("confidence_threshold", 0.60))

    rgb_img = pil_image.convert("RGB")
    transform = get_eval_transforms(img_size=lm.img_size, night_sim=False)
    tensor = transform(image=np.array(rgb_img))["image"].unsqueeze(0).to(lm.device)

    logits = lm.model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    k = min(k, len(lm.class_names))
    top_indices = np.argsort(probs)[::-1][:k]

    predictions = [
        {
            "label": lm.class_names[int(idx)],
            "class_idx": int(idx),
            "probability": float(probs[int(idx)]),
        }
        for idx in top_indices
    ]

    top_pred = predictions[0]
    is_uncertain = top_pred["probability"] < float(confidence_threshold)

    return {
        "predictions": predictions,
        "top_label": top_pred["label"],
        "top_class_idx": top_pred["class_idx"],
        "top_confidence": top_pred["probability"],
        "confidence_threshold": float(confidence_threshold),
        "is_uncertain": is_uncertain,
        "status_text": UNCERTAIN_LABEL if is_uncertain else top_pred["label"],
    }
