"""Configuration loader for VanaDrishti."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the root directory of the VanaDrishti repository."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from config.yaml.

    Args:
        config_path: Optional path to a YAML config file. Defaults to
            `<project_root>/config.yaml`.

    Returns:
        Parsed configuration dictionary.
    """
    root = get_project_root()
    path = Path(config_path) if config_path is not None else root / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg: dict[str, Any] = yaml.safe_load(handle)
    return cfg


def resolve_project_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a path configured under `paths.<key>` relative to the project root."""
    rel = cfg.get("paths", {}).get(key)
    if rel is None:
        raise KeyError(f"Path key '{key}' not found under 'paths' in config.yaml")
    p = Path(rel)
    return p if p.is_absolute() else get_project_root() / p


def get_species_slugs(cfg: dict[str, Any]) -> list[str]:
    """Return ordered list of species slugs from config."""
    return [entry["slug"] for entry in cfg["species"]]


def get_species_display_map(cfg: dict[str, Any]) -> dict[str, str]:
    """Return mapping from species slug to human-readable common name."""
    return {entry["slug"]: entry["common_name"] for entry in cfg["species"]}
