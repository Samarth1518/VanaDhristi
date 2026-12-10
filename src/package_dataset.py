"""Package dataset, splits, metadata, and training source code into VanaDrishti_data.zip for Kaggle."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Optional

from src.config import get_project_root, load_config, resolve_project_path
from src.utils import get_file_size_mb, get_logger

logger = get_logger("vanadrishti.package")


def package_dataset(
    output_zip: Optional[str | Path] = None,
    config_path: Optional[str] = None,
) -> Path:
    """Bundle data/raw, splits.csv, metadata.csv, config.yaml, and src/ into a zip archive."""
    cfg = load_config(config_path)
    root = get_project_root()

    zip_path = Path(output_zip) if output_zip else root / "VanaDrishti_data.zip"
    raw_dir = resolve_project_path(cfg, "raw_dir")
    metadata_csv = resolve_project_path(cfg, "metadata_csv")
    splits_csv = resolve_project_path(cfg, "splits_csv")
    src_dir = root / "src"

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
    if not splits_csv.exists():
        raise FileNotFoundError(f"Splits CSV not found: {splits_csv}")

    files_to_pack: list[Path] = []
    # Raw images (already resized max side 512 JPEG)
    files_to_pack.extend(sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.name != ".gitkeep"))
    # Metadata and splits
    files_to_pack.extend([metadata_csv, splits_csv])
    # Config and requirements
    for name in ("config.yaml", "requirements.txt", "requirements-train.txt"):
        p = root / name
        if p.exists():
            files_to_pack.append(p)
    # Source code
    for p in sorted(src_dir.rglob("*.py")):
        if "__pycache__" not in p.parts:
            files_to_pack.append(p)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_pack:
            arcname = file_path.relative_to(root).as_posix()
            zf.write(file_path, arcname=arcname)

    size_mb = get_file_size_mb(zip_path)
    logger.info("Packaged %d files into %s (%.2f MB)", len(files_to_pack), zip_path, size_mb or 0.0)
    print(f"Created dataset package: {zip_path} ({size_mb:.2f} MB, {len(files_to_pack)} files)")
    return zip_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create VanaDrishti_data.zip for Kaggle training.")
    parser.add_argument("--out", type=str, default=None, help="Output zip path (default: VanaDrishti_data.zip)")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    package_dataset(output_zip=args.out, config_path=args.config)


if __name__ == "__main__":
    main()
