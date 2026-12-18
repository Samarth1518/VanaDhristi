"""Grad-CAM visual explanation helper using pytorch-grad-cam."""

from __future__ import annotations

import gc
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.dataset import get_eval_transforms
from src.utils import get_logger

logger = get_logger("vanadrishti.gradcam")


def get_target_layers(model: torch.nn.Module, model_name: str) -> list[torch.nn.Module]:
    """Select the appropriate final convolutional feature layer for Grad-CAM."""
    name_lower = model_name.lower()

    if "resnet" in name_lower and hasattr(model, "layer4"):
        return [model.layer4[-1]]

    if "efficientnet" in name_lower:
        if hasattr(model, "conv_head"):
            return [model.conv_head]
        if hasattr(model, "blocks"):
            return [model.blocks[-1]]

    if "convnext" in name_lower and hasattr(model, "stages"):
        last_stage = model.stages[-1]
        if hasattr(last_stage, "blocks") and len(last_stage.blocks) > 0:
            return [last_stage.blocks[-1]]
        return [last_stage]

    # Generic fallback: find the last Conv2d module
    conv_layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    if not conv_layers:
        raise ValueError(f"Could not find a Conv2d target layer for model '{model_name}'.")
    return [conv_layers[-1]]


def explain(
    model: Optional[torch.nn.Module],
    model_name: str,
    pil_image: Image.Image,
    class_idx: Optional[int] = None,
    img_size: int = 224,
) -> Optional[Image.Image]:
    """Generate a Grad-CAM heatmap overlay on the resized input image.

    Returns None gracefully if `model` is None (e.g., when weights are not yet trained).
    """
    if model is None:
        logger.warning("Grad-CAM skipped because no model weights are loaded.")
        return None

    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        rgb_img = pil_image.convert("RGB")
        # Prepare the exact spatial crop seen by the model for pixel-aligned overlay
        transform = get_eval_transforms(img_size=img_size, night_sim=False)
        arr = np.array(rgb_img)
        input_tensor = transform(image=arr)["image"].unsqueeze(0).to(device)

        # Reconstruct the un-normalized RGB [0, 1] image matching CenterCrop(img_size)
        resize_target = int(round(img_size * 256 / 224))
        h, w = arr.shape[:2]
        scale = resize_target / float(min(h, w))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        top = max(0, (new_h - img_size) // 2)
        left = max(0, (new_w - img_size) // 2)
        cropped = resized[top : top + img_size, left : left + img_size]
        if cropped.shape[:2] != (img_size, img_size):
            cropped = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb_float = cropped.astype(np.float32) / 255.0
        del rgb_img, arr, resized, cropped

    target_layers = get_target_layers(model, model_name)
    targets = [ClassifierOutputTarget(int(class_idx))] if class_idx is not None else None

    # Only the target layer needs gradients for Grad-CAM; freezing earlier layers
    # avoids storing full-backbone activations and parameter gradients.
    orig_requires_grad = [(p, p.requires_grad) for p in model.parameters()]
    target_param_ids = {id(p) for layer in target_layers for p in layer.parameters()}
    for p, _ in orig_requires_grad:
        p.requires_grad_(id(p) in target_param_ids)

    cam: Optional[GradCAM] = None
    grayscale_cam: Optional[np.ndarray] = None
    overlay: Optional[np.ndarray] = None
    try:
        cam = GradCAM(model=model, target_layers=target_layers)
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
        with torch.no_grad():
            overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
        result = Image.fromarray(overlay)
    finally:
        if cam is not None:
            cam.activations_and_grads.release()
            del cam
        for p, req in orig_requires_grad:
            p.requires_grad_(req)
        model.zero_grad(set_to_none=True)
        del input_tensor, rgb_float, grayscale_cam, overlay
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result
