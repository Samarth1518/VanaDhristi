"""Compare trained models from outputs/*/metrics.json and optionally export the best model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config, resolve_project_path
from src.utils import ensure_dir, get_logger

logger = get_logger("vanadrishti.compare")


def load_all_metrics(outputs_dir: Path) -> list[dict[str, Any]]:
    """Discover and load metrics.json files from all model subdirectories."""
    metrics_list: list[dict[str, Any]] = []
    if not outputs_dir.exists():
        return metrics_list

    for metrics_file in sorted(outputs_dir.glob("*/metrics.json")):
        try:
            with metrics_file.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            data["_output_dir"] = str(metrics_file.parent)
            metrics_list.append(data)
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", metrics_file, exc)
    return metrics_list


def select_best_model(metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best model ranked by Macro F1, then Test Accuracy, then smaller file size."""
    if not metrics_list:
        raise ValueError("No trained model metrics found in outputs/.")
    return max(
        metrics_list,
        key=lambda m: (
            float(m.get("macro_f1", 0.0)),
            float(m.get("test_accuracy", 0.0)),
            -float(m.get("model_size_mb") or 9999.0),
        ),
    )


def _render_comparison_markdown(df: pd.DataFrame, best_model_name: str) -> str:
    """Format model comparison DataFrame into a Markdown report."""
    lines = [
        "# VanaDrishti Model Comparison",
        "",
        f"**Selected Best Model:** `{best_model_name}` (ranked by Test Macro F1)",
        "",
        "> **Note:** `Night-Sim Acc` is evaluated using the synthetic `InfraredSim` transform and is **simulated**, not real infrared camera-trap data.",
        "",
        "| Model | Params (M) | Size (MB) | Test Acc (%) | Macro F1 (%) | Night-Sim Acc* (%) | CPU Speed (ms/img) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['model_name']} | {row['params_m']:.2f} | {row['size_mb']:.2f} | "
            f"{row['test_acc_pct']:.2f} | {row['macro_f1_pct']:.2f} | "
            f"{row['night_sim_acc_pct']:.2f} | {row['cpu_ms']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _plot_comparison_chart(df: pd.DataFrame, out_path: Path) -> None:
    """Create a grouped bar chart comparing accuracy, Macro F1, and Night-Sim accuracy."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(df))
    width = 0.25

    ax.bar([i - width for i in x], df["test_acc_pct"], width=width, label="Test Accuracy (%)", color="#2e7d32")
    ax.bar(list(x), df["macro_f1_pct"], width=width, label="Macro F1 (%)", color="#1565c0")
    ax.bar([i + width for i in x], df["night_sim_acc_pct"], width=width, label="Night-Sim Acc* (%)", color="#546e7a")

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["model_name"], rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("VanaDrishti Model Benchmark (*Night-Sim is Simulated)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compare_models(
    copy_best: bool = True,
    config_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Aggregate outputs/*/metrics.json, write results/comparison.{md,png}, and export best model."""
    cfg = load_config(config_path)
    outputs_dir = resolve_project_path(cfg, "outputs_dir")
    results_dir = ensure_dir(resolve_project_path(cfg, "results_dir"))
    models_dir = ensure_dir(resolve_project_path(cfg, "models_dir"))

    metrics_list = load_all_metrics(outputs_dir)
    if not metrics_list:
        logger.warning("No metrics.json files found under %s. Train at least one model first.", outputs_dir)
        return None

    rows = []
    for m in metrics_list:
        rows.append(
            {
                "model_name": m["model_name"],
                "params_m": float(m.get("num_parameters", 0)) / 1e6,
                "size_mb": float(m.get("model_size_mb") or 0.0),
                "test_acc_pct": float(m.get("test_accuracy", 0.0)) * 100.0,
                "macro_f1_pct": float(m.get("macro_f1", 0.0)) * 100.0,
                "night_sim_acc_pct": float(m.get("night_sim_accuracy", 0.0)) * 100.0,
                "cpu_ms": float(m.get("cpu_inference_ms_per_image", 0.0)),
            }
        )

    df = pd.DataFrame(rows).sort_values(by=["macro_f1_pct", "test_acc_pct"], ascending=False)
    best = select_best_model(metrics_list)
    best_name = best["model_name"]

    md_text = _render_comparison_markdown(df, best_name)
    md_path = results_dir / "comparison.md"
    md_path.write_text(md_text, encoding="utf-8")

    png_path = results_dir / "comparison.png"
    _plot_comparison_chart(df, png_path)

    print(md_text)
    logger.info("Saved comparison report to %s and %s", md_path, png_path)

    if copy_best:
        best_dir = Path(best["_output_dir"])
        src_weights = best_dir / "best.pth"
        src_classes = best_dir / "class_names.json"
        if src_weights.exists() and src_classes.exists():
            shutil.copy2(src_weights, models_dir / "best.pth")
            shutil.copy2(src_classes, models_dir / "class_names.json")
            model_info = {
                "model_name": best_name,
                "img_size": int(best.get("img_size", cfg.get("img_size", 224))),
                "macro_f1": best.get("macro_f1"),
                "test_accuracy": best.get("test_accuracy"),
                "night_sim_accuracy": best.get("night_sim_accuracy"),
            }
            with (models_dir / "model_info.json").open("w", encoding="utf-8") as handle:
                json.dump(model_info, handle, indent=2)
            logger.info("Copied best model (%s) artifacts into %s", best_name, models_dir)
        else:
            logger.warning("Best model directory %s missing best.pth or class_names.json", best_dir)

    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare trained VanaDrishti models.")
    parser.add_argument("--no-copy", action="store_true", help="Do not copy best model to models/.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compare_models(copy_best=not args.no_copy, config_path=args.config)


if __name__ == "__main__":
    main()
