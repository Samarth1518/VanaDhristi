"""Evaluate VanaDrishti two-stage pipeline vs legacy classifier on real camera-trap images."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.detect import load_detector
from src.pipeline import analyze_image
from src.predict import discover_default_model, load_model, predict_topk
from src.utils import get_logger

logger = get_logger("vanadrishti.eval_realworld")


def _safe_div(num: float, den: float) -> float:
    return round(float(num) / float(den), 4) if den > 0 else 0.0


def evaluate_realworld(
    data_dir: Path | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run both the new detector+classifier pipeline and legacy classifier on `data/realworld_test`."""
    cfg = load_config()
    rw_dir = data_dir or (ROOT / cfg["paths"].get("realworld_test_dir", "data/realworld_test"))
    out_dir = results_dir or (ROOT / cfg["paths"].get("results_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_path = rw_dir / "labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"Real-world labels.csv not found at {labels_path}")

    df = pd.read_csv(labels_path)
    model_info = discover_default_model()
    if model_info is None:
        raise RuntimeError("No trained classifier model found.")

    loaded_model = load_model(
        weights_path=model_info["weights_path"],
        class_names_path=model_info["class_names_path"],
        model_name=model_info["model_name"],
        img_size=model_info["img_size"],
        device_arg="cpu",
    )
    detector = load_detector()
    if detector is None:
        raise RuntimeError("ONNX detector could not be loaded for real-world evaluation.")

    cls_th = float(cfg.get("confidence_threshold", 0.60))

    records: list[dict[str, Any]] = []
    t_pipe_total = 0.0
    t_old_total = 0.0

    for idx, row in df.iterrows():
        img_path = rw_dir / str(row["image"])
        if not img_path.exists():
            continue
        pil_img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")

        t0 = time.perf_counter()
        pipe_res = analyze_image(
            pil_img,
            loaded_model=loaded_model,
            detector=detector,
            use_detector=True,
        )
        t_pipe_total += time.perf_counter() - t0

        t1 = time.perf_counter()
        old_res = predict_topk(
            pil_img,
            k=1,
            loaded_model=loaded_model,
            confidence_threshold=cls_th,
        )
        t_old_total += time.perf_counter() - t1

        top_animal = pipe_res["animals"][0] if pipe_res["animals"] else None
        records.append(
            {
                "image": row["image"],
                "true_label": row["true_label"],
                "raw_category": row["raw_category"],
                "category_group": row["category_group"],
                "pipe_status": pipe_res["status"],
                "pipe_animal_count": pipe_res["animal_count"],
                "pipe_species": top_animal["species"] if top_animal else None,
                "pipe_raw_species": top_animal["raw_species"] if top_animal else None,
                "pipe_confidence": top_animal["confidence"] if top_animal else None,
                "pipe_outside_target": top_animal["outside_target_species"] if top_animal else False,
                "old_species": old_res["top_label"],
                "old_confidence": round(float(old_res["top_confidence"]), 4),
                "old_uncertain": bool(old_res["is_uncertain"]),
            }
        )
        if (idx + 1) % 50 == 0:
            logger.info("Evaluated %d / %d real-world images...", idx + 1, len(df))

    res_df = pd.DataFrame(records)
    n_total = len(res_df)

    # 1. Empty frame detection precision & recall
    is_empty_true = res_df["category_group"] == "empty"
    is_empty_pred = res_df["pipe_status"] == "empty"
    tp_empty = int((is_empty_true & is_empty_pred).sum())
    fp_empty = int((~is_empty_true & is_empty_pred).sum())
    fn_empty = int((is_empty_true & ~is_empty_pred).sum())
    empty_precision = _safe_div(tp_empty, tp_empty + fp_empty)
    empty_recall = _safe_div(tp_empty, tp_empty + fn_empty)

    # 2. Human/vehicle rejection
    hv_df = res_df[res_df["category_group"] == "human_or_vehicle"]
    n_hv = len(hv_df)
    hv_exact = int((hv_df["pipe_status"] == "human_or_vehicle").sum())
    hv_not_animal = int(hv_df["pipe_status"].isin(["human_or_vehicle", "empty"]).sum())
    hv_rejection_rate = _safe_div(hv_exact, n_hv)
    hv_non_animal_rate = _safe_div(hv_not_animal, n_hv)

    # 3. Non-target animals flagged uncertain / outside target
    nt_df = res_df[res_df["category_group"] == "non_target_animal"]
    n_nt = len(nt_df)
    nt_detected_animals = nt_df[nt_df["pipe_status"].isin(["animal", "uncertain"])]
    nt_uncertain_all = int((nt_df["pipe_status"] == "uncertain").sum())
    nt_uncertain_among_detected = int((nt_detected_animals["pipe_status"] == "uncertain").sum())
    nt_outside_among_detected = int(nt_detected_animals["pipe_outside_target"].sum())
    nt_missed_empty = int((nt_df["pipe_status"] == "empty").sum())

    # 4. Overlapping target species accuracy (Wild boar, Sambar)
    tgt_df = res_df[res_df["category_group"] == "target_species"]
    n_tgt = len(tgt_df)
    tgt_detected = tgt_df[tgt_df["pipe_status"].isin(["animal", "uncertain"])]
    tgt_confident = tgt_df[tgt_df["pipe_status"] == "animal"]
    tgt_raw_correct = int((tgt_detected["pipe_raw_species"] == tgt_detected["true_label"]).sum())
    tgt_conf_correct = int((tgt_confident["pipe_species"] == tgt_confident["true_label"]).sum())
    tgt_end_to_end_raw_correct = int((tgt_df["pipe_raw_species"] == tgt_df["true_label"]).sum())

    per_species: dict[str, dict[str, Any]] = {}
    for sp_name, sp_grp in tgt_df.groupby("true_label"):
        sp_det = sp_grp[sp_grp["pipe_status"].isin(["animal", "uncertain"])]
        sp_conf = sp_grp[sp_grp["pipe_status"] == "animal"]
        per_species[str(sp_name)] = {
            "total": int(len(sp_grp)),
            "detected_as_animal": int(len(sp_det)),
            "raw_top1_acc_on_detected": _safe_div(int((sp_det["pipe_raw_species"] == sp_name).sum()), len(sp_det)),
            "confident_acc": _safe_div(int((sp_conf["pipe_species"] == sp_name).sum()), len(sp_conf)),
            "end_to_end_raw_acc": _safe_div(int((sp_grp["pipe_raw_species"] == sp_name).sum()), len(sp_grp)),
        }

    # 5. Legacy classifier-only comparison
    old_empty_df = res_df[is_empty_true]
    old_empty_forced_confident = int((~old_empty_df["old_uncertain"]).sum())
    old_hv_forced_confident = int((~hv_df["old_uncertain"]).sum())
    old_tgt_raw_correct = int((tgt_df["old_species"] == tgt_df["true_label"]).sum())
    old_tgt_conf = tgt_df[~tgt_df["old_uncertain"]]
    old_tgt_conf_correct = int((old_tgt_conf["old_species"] == old_tgt_conf["true_label"]).sum())

    summary: dict[str, Any] = {
        "dataset": str(df["dataset"].iloc[0]),
        "licence": str(df["licence"].iloc[0]),
        "total_images": n_total,
        "breakdown": {k: int(v) for k, v in res_df["category_group"].value_counts().to_dict().items()},
        "empty_frames": {
            "total_true_empty": int(is_empty_true.sum()),
            "predicted_empty": int(is_empty_pred.sum()),
            "tp": tp_empty,
            "fp": fp_empty,
            "fn": fn_empty,
            "precision": empty_precision,
            "recall": empty_recall,
        },
        "human_or_vehicle": {
            "total": n_hv,
            "rejected_as_human_or_vehicle": hv_exact,
            "rejected_as_non_animal": hv_not_animal,
            "exact_rejection_rate": hv_rejection_rate,
            "non_animal_rejection_rate": hv_non_animal_rate,
        },
        "non_target_animals": {
            "total": n_nt,
            "detected_as_animal": int(len(nt_detected_animals)),
            "missed_as_empty": nt_missed_empty,
            "flagged_uncertain_total": nt_uncertain_all,
            "flagged_uncertain_among_detected": nt_uncertain_among_detected,
            "uncertain_rate_among_detected": _safe_div(nt_uncertain_among_detected, len(nt_detected_animals)),
            "flagged_outside_target_among_detected": nt_outside_among_detected,
            "outside_target_rate_among_detected": _safe_div(nt_outside_among_detected, len(nt_detected_animals)),
        },
        "overlapping_target_species": {
            "total": n_tgt,
            "detected_as_animal": int(len(tgt_detected)),
            "confident_predictions": int(len(tgt_confident)),
            "raw_top1_acc_on_detected": _safe_div(tgt_raw_correct, len(tgt_detected)),
            "confident_acc": _safe_div(tgt_conf_correct, len(tgt_confident)),
            "end_to_end_raw_acc": _safe_div(tgt_end_to_end_raw_correct, n_tgt),
            "per_species": per_species,
        },
        "legacy_classifier_comparison": {
            "empty_forced_into_confident_species_count": old_empty_forced_confident,
            "empty_forced_into_confident_species_rate": _safe_div(old_empty_forced_confident, len(old_empty_df)),
            "empty_forced_into_any_species_rate": 1.0,
            "human_vehicle_forced_confident_count": old_hv_forced_confident,
            "human_vehicle_forced_confident_rate": _safe_div(old_hv_forced_confident, n_hv),
            "overlapping_species_raw_top1_acc": _safe_div(old_tgt_raw_correct, n_tgt),
            "overlapping_species_confident_acc": _safe_div(old_tgt_conf_correct, len(old_tgt_conf)),
        },
        "timing_ms_per_image": {
            "pipeline_mean_ms": round((t_pipe_total / max(1, n_total)) * 1000.0, 2),
            "legacy_classifier_mean_ms": round((t_old_total / max(1, n_total)) * 1000.0, 2),
        },
    }

    json_path = out_dir / "realworld.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Real-World Camera-Trap Evaluation",
        "",
        f"- **Dataset:** {summary['dataset']} (`{summary['licence']}`)",
        f"- **Images evaluated:** {n_total} (empty: {summary['breakdown'].get('empty', 0)}, "
        f"human/vehicle: {summary['breakdown'].get('human_or_vehicle', 0)}, "
        f"overlapping target species: {summary['breakdown'].get('target_species', 0)}, "
        f"non-target Asian wildlife: {summary['breakdown'].get('non_target_animal', 0)})",
        f"- **Mean CPU latency:** {summary['timing_ms_per_image']['pipeline_mean_ms']:.1f} ms/img "
        f"(legacy classifier only: {summary['timing_ms_per_image']['legacy_classifier_mean_ms']:.1f} ms/img)",
        "",
        "> **Caveat:** SWG Camera Traps are from Vietnam and Laos, not India. Only two target species "
        "overlap directly (`Wild boar` / *Sus scrofa* and `Sambar` / *Rusa unicolor*). The primary goal of this "
        "benchmark is measuring empty-frame filtering, human/vehicle rejection, and uncertainty flagging on real "
        "field camera-trap imagery.",
        "",
        "## Key Results",
        "",
        "| Metric | New Pipeline (Detector + Classifier) | Legacy Classifier Only |",
        "| --- | --- | --- |",
        f"| Empty-frame recall | {empty_recall:.1%} ({tp_empty}/{summary['empty_frames']['total_true_empty']}) | 0.0% (100% forced into a species; {old_empty_forced_confident}/{len(old_empty_df)} at ≥60% conf) |",
        f"| Empty-frame precision | {empty_precision:.1%} ({tp_empty}/{summary['empty_frames']['predicted_empty']}) | N/A |",
        f"| Human/vehicle rejection (exact `human_or_vehicle`) | {hv_rejection_rate:.1%} ({hv_exact}/{n_hv}) | 0.0% ({old_hv_forced_confident}/{n_hv} forced at ≥60% conf) |",
        f"| Human/vehicle rejected as non-animal (`human_or_vehicle` or `empty`) | {hv_non_animal_rate:.1%} ({hv_not_animal}/{n_hv}) | 0.0% |",
        f"| Non-target animals flagged uncertain (<0.60, among detected) | {summary['non_target_animals']['uncertain_rate_among_detected']:.1%} ({nt_uncertain_among_detected}/{len(nt_detected_animals)}) | N/A |",
        f"| Non-target animals flagged `<0.40 outside target` (among detected) | {summary['non_target_animals']['outside_target_rate_among_detected']:.1%} ({nt_outside_among_detected}/{len(nt_detected_animals)}) | N/A |",
        f"| Overlapping target species raw top-1 accuracy (on detected) | {summary['overlapping_target_species']['raw_top1_acc_on_detected']:.1%} ({tgt_raw_correct}/{len(tgt_detected)}) | {summary['legacy_classifier_comparison']['overlapping_species_raw_top1_acc']:.1%} ({old_tgt_raw_correct}/{n_tgt}) |",
        f"| Overlapping target species confident accuracy (≥0.60) | {summary['overlapping_target_species']['confident_acc']:.1%} ({tgt_conf_correct}/{len(tgt_confident)}) | {summary['legacy_classifier_comparison']['overlapping_species_confident_acc']:.1%} ({old_tgt_conf_correct}/{len(old_tgt_conf)}) |",
        "",
        "## Per-Species Breakdown (Overlapping Target Species Only)",
        "",
        "| Species | Total | Detected as Animal | Raw Top-1 Acc (Detected) | Confident Acc (≥0.60) | End-to-End Raw Acc |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for sp_name, sp_stats in per_species.items():
        md_lines.append(
            f"| {sp_name} | {sp_stats['total']} | {sp_stats['detected_as_animal']} | "
            f"{sp_stats['raw_top1_acc_on_detected']:.1%} | {sp_stats['confident_acc']:.1%} | "
            f"{sp_stats['end_to_end_raw_acc']:.1%} |"
        )

    md_path = out_dir / "realworld.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Saved real-world evaluation to %s and %s", json_path, md_path)
    return summary


if __name__ == "__main__":
    res = evaluate_realworld()
    print(json.dumps(res, indent=2))
