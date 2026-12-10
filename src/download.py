"""Download Indian wildlife images from GBIF/iNaturalist with ethical filtering and deduplication."""

from __future__ import annotations

import argparse
import csv
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import imagehash
import pandas as pd
import requests
from PIL import Image, ImageOps
from tqdm import tqdm

from src.config import get_project_root, load_config, resolve_project_path
from src.utils import ensure_dir, get_logger, resize_max_side, set_seed

logger = get_logger("vanadrishti.download")

GBIF_SPECIES_MATCH_URL = "https://api.gbif.org/v1/species/match"
GBIF_OCCURRENCE_SEARCH_URL = "https://api.gbif.org/v1/occurrence/search"
USER_AGENT = "VanaDrishti/0.1 (Final-Year Wildlife Conservation ML Project; non-commercial)"
METADATA_COLUMNS = [
    "image_path",
    "species",
    "occurrence_key",
    "image_url",
    "license",
    "creator",
    "state_province",
    "event_date",
]


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for polite HTTP requests."""

    def __init__(self, min_interval_sec: float = 0.05) -> None:
        self._min_interval = min_interval_sec
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


def _request_with_retry(
    session: requests.Session,
    url: str,
    params: Optional[dict[str, Any]] = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    rate_limiter: Optional[RateLimiter] = None,
) -> requests.Response:
    """Perform a GET request with exponential backoff retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                sleep_s = 1.5 * (2**attempt)
                logger.debug("HTTP %s for %s; retrying in %.1fs", resp.status_code, url, sleep_s)
                time.sleep(sleep_s)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            sleep_s = 1.0 * (2**attempt)
            time.sleep(sleep_s)
    raise RuntimeError(f"Failed GET {url} after {max_retries} attempts: {last_exc}")


def resolve_taxon_key(session: requests.Session, scientific_name: str) -> int:
    """Resolve GBIF backbone taxonKey for a scientific species name."""
    resp = _request_with_retry(
        session,
        GBIF_SPECIES_MATCH_URL,
        params={"name": scientific_name},
        timeout=15.0,
    )
    data = resp.json()
    key = data.get("usageKey") or data.get("acceptedUsageKey")
    if key is None:
        raise ValueError(f"Could not resolve GBIF taxonKey for '{scientific_name}': {data}")
    return int(key)


def _fetch_candidates_for_species(
    session: requests.Session,
    taxon_key: int,
    species_slug: str,
    gbif_cfg: dict[str, Any],
    candidate_limit: int,
    use_dataset_key: bool = True,
) -> list[dict[str, Any]]:
    """Page through GBIF occurrence search and collect candidate image records."""
    candidates: list[dict[str, Any]] = []
    offset = 0
    page_limit = 300
    max_per_occ = int(gbif_cfg.get("max_images_per_occurrence", 2))

    while len(candidates) < candidate_limit:
        params: dict[str, Any] = {
            "taxonKey": taxon_key,
            "country": gbif_cfg.get("country", "IN"),
            "mediaType": gbif_cfg.get("media_type", "StillImage"),
            "basisOfRecord": gbif_cfg.get("basis_of_record", "HUMAN_OBSERVATION"),
            "license": gbif_cfg.get("licenses", ["CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0"]),
            "limit": page_limit,
            "offset": offset,
        }
        if use_dataset_key and gbif_cfg.get("inaturalist_dataset_key"):
            params["datasetKey"] = gbif_cfg["inaturalist_dataset_key"]

        resp = _request_with_retry(session, GBIF_OCCURRENCE_SEARCH_URL, params=params, timeout=25.0)
        payload = resp.json()
        results = payload.get("results", [])
        if not results:
            break

        for occ in results:
            occ_key = str(occ.get("key", ""))
            if not occ_key:
                continue
            media_items = occ.get("media", []) or []
            added_for_occ = 0
            for idx, m in enumerate(media_items):
                if added_for_occ >= max_per_occ:
                    break
                if m.get("type") not in (None, "StillImage"):
                    continue
                img_url = m.get("identifier")
                if not img_url or not isinstance(img_url, str):
                    continue
                if not img_url.lower().startswith(("http://", "https://")):
                    continue

                candidates.append(
                    {
                        "species": species_slug,
                        "occurrence_key": occ_key,
                        "media_idx": idx,
                        "image_url": img_url,
                        "license": m.get("license") or occ.get("license") or "",
                        "creator": m.get("creator") or occ.get("recordedBy") or "",
                        "state_province": occ.get("stateProvince") or "",
                        "event_date": occ.get("eventDate") or "",
                    }
                )
                added_for_occ += 1
                if len(candidates) >= candidate_limit:
                    break
            if len(candidates) >= candidate_limit:
                break

        if payload.get("endOfRecords", False):
            break
        offset += page_limit
        time.sleep(0.15)

    return candidates


def _inat_url_variants(url: str) -> list[str]:
    """Generate smaller iNaturalist URL variants with original as fallback."""
    variants: list[str] = []
    if "inaturalist" in url.lower() and "original" in url:
        variants.append(url.replace("/original.", "/medium.").replace("original.", "medium."))
        variants.append(url.replace("/original.", "/large.").replace("original.", "large."))
    variants.append(url)
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            unique.append(v)
    return unique


def _download_and_validate(
    record: dict[str, Any],
    dest_path: Path,
    min_side: int,
    max_side: int,
    jpeg_quality: int,
    rate_limiter: RateLimiter,
    abort_event: Optional[threading.Event] = None,
) -> Optional[tuple[dict[str, Any], imagehash.ImageHash]]:
    """Download an image URL, validate dimensions, resize, and compute pHash."""
    if abort_event is not None and abort_event.is_set():
        return None
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    raw_bytes: Optional[bytes] = None
    used_url = record["image_url"]
    for candidate_url in _inat_url_variants(record["image_url"]):
        if abort_event is not None and abort_event.is_set():
            return None
        try:
            resp = _request_with_retry(
                session,
                candidate_url,
                timeout=20.0,
                max_retries=2,
                rate_limiter=rate_limiter,
            )
            content_type = resp.headers.get("Content-Type", "").lower()
            if "image" not in content_type and not candidate_url.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                continue
            raw_bytes = resp.content
            used_url = candidate_url
            break
        except Exception:
            continue

    if raw_bytes is None:
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            w, h = img.size
            if min(w, h) < min_side:
                return None
            img = resize_max_side(img, max_side=max_side)
            phash = imagehash.phash(img)
            if abort_event is not None and abort_event.is_set():
                return None
            ensure_dir(dest_path.parent)
            img.save(dest_path, format="JPEG", quality=jpeg_quality, optimize=True)
    except Exception:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        return None

    saved_record = dict(record)
    saved_record["image_url"] = used_url
    return saved_record, phash


def _load_existing_hashes(species_dir: Path) -> list[imagehash.ImageHash]:
    """Compute perceptual hashes for already-downloaded images in a species directory."""
    hashes: list[imagehash.ImageHash] = []
    if not species_dir.exists():
        return hashes
    for img_path in sorted(species_dir.glob("*.jpg")):
        try:
            with Image.open(img_path) as img:
                hashes.append(imagehash.phash(img.convert("RGB")))
        except Exception:
            logger.warning("Removing corrupted existing image: %s", img_path)
            img_path.unlink(missing_ok=True)
    return hashes


def _is_duplicate_hash(
    candidate_hash: imagehash.ImageHash,
    existing_hashes: list[imagehash.ImageHash],
    max_hamming: int = 4,
) -> bool:
    """Return True if candidate_hash is within max_hamming bits of any existing hash."""
    for h in existing_hashes:
        if (candidate_hash - h) <= max_hamming:
            return True
    return False


def download_dataset(
    max_per_species: Optional[int] = None,
    config_path: Optional[str] = None,
) -> dict[str, int]:
    """Download, validate, and deduplicate wildlife images for all configured species."""
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))

    gbif_cfg = cfg["gbif"]
    target_per_species = max_per_species or int(cfg.get("target_images_per_species", 250))
    candidate_mult = float(gbif_cfg.get("candidate_multiplier", 1.5))
    min_side = int(gbif_cfg.get("min_side", 224))
    max_side = int(gbif_cfg.get("max_side", 512))
    jpeg_quality = int(gbif_cfg.get("jpeg_quality", 90))
    workers = int(gbif_cfg.get("workers", 16))

    root = get_project_root()
    raw_dir = ensure_dir(resolve_project_path(cfg, "raw_dir"))
    metadata_path = resolve_project_path(cfg, "metadata_csv")
    ensure_dir(metadata_path.parent)

    # Load existing metadata so runs are cleanly resumable
    existing_meta: dict[str, dict[str, Any]] = {}
    if metadata_path.exists():
        try:
            df_existing = pd.read_csv(metadata_path)
            for row in df_existing.to_dict(orient="records"):
                rel_p = str(row.get("image_path", ""))
                if rel_p and (root / rel_p).exists():
                    existing_meta[rel_p] = row
        except Exception as exc:
            logger.warning("Could not read existing metadata.csv (%s); starting fresh metadata.", exc)

    api_session = requests.Session()
    api_session.headers.update({"User-Agent": USER_AGENT})
    rate_limiter = RateLimiter(min_interval_sec=0.05)

    counts: dict[str, int] = {}

    for sp in cfg["species"]:
        common_name = sp["common_name"]
        sci_name = sp["scientific_name"]
        slug = sp["slug"]
        species_dir = ensure_dir(raw_dir / slug)

        existing_hashes = _load_existing_hashes(species_dir)
        existing_files = sorted(species_dir.glob("*.jpg"))
        current_count = len(existing_files)

        if current_count >= target_per_species:
            logger.info(
                "[%s] Already has %d/%d images; skipping download.",
                common_name,
                current_count,
                target_per_species,
            )
            counts[slug] = current_count
            continue

        needed = target_per_species - current_count
        candidate_limit = max(int(needed * candidate_mult) + 20, int(target_per_species * candidate_mult))

        logger.info(
            "[%s] (%s) Existing: %d | Target: %d | Fetching up to %d candidates from GBIF...",
            common_name,
            sci_name,
            current_count,
            target_per_species,
            candidate_limit,
        )

        taxon_key = resolve_taxon_key(api_session, sci_name)
        candidates = _fetch_candidates_for_species(
            api_session,
            taxon_key=taxon_key,
            species_slug=slug,
            gbif_cfg=gbif_cfg,
            candidate_limit=candidate_limit,
            use_dataset_key=True,
        )
        if not candidates:
            logger.warning(
                "[%s] Zero results with iNaturalist datasetKey; retrying without datasetKey filter.",
                common_name,
            )
            candidates = _fetch_candidates_for_species(
                api_session,
                taxon_key=taxon_key,
                species_slug=slug,
                gbif_cfg=gbif_cfg,
                candidate_limit=candidate_limit,
                use_dataset_key=False,
            )

        # Filter out candidates whose destination path already exists
        pending_jobs: list[tuple[dict[str, Any], Path]] = []
        for cand in candidates:
            fname = f"{slug}_{cand['occurrence_key']}_{cand['media_idx']}.jpg"
            dest = species_dir / fname
            if dest.exists():
                continue
            pending_jobs.append((cand, dest))

        logger.info("[%s] Candidate downloads queued: %d", common_name, len(pending_jobs))

        added = 0
        hash_lock = threading.Lock()
        abort_event = threading.Event()
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = {
                pool.submit(
                    _download_and_validate,
                    cand,
                    dest,
                    min_side,
                    max_side,
                    jpeg_quality,
                    rate_limiter,
                    abort_event,
                ): (cand, dest)
                for cand, dest in pending_jobs
            }
            pbar = tqdm(as_completed(futures), total=len(futures), desc=f"Downloading {slug}", unit="img")
            for future in pbar:
                cand, dest = futures[future]
                try:
                    result = future.result()
                except Exception:
                    result = None

                if result is None:
                    continue

                saved_rec, phash = result
                with hash_lock:
                    if current_count + added >= target_per_species:
                        dest.unlink(missing_ok=True)
                        continue
                    if _is_duplicate_hash(phash, existing_hashes):
                        dest.unlink(missing_ok=True)
                        continue
                    existing_hashes.append(phash)
                    rel_path = dest.relative_to(root).as_posix()
                    existing_meta[rel_path] = {
                        "image_path": rel_path,
                        "species": slug,
                        "occurrence_key": saved_rec["occurrence_key"],
                        "image_url": saved_rec["image_url"],
                        "license": saved_rec["license"],
                        "creator": saved_rec["creator"],
                        "state_province": saved_rec["state_province"],
                        "event_date": saved_rec["event_date"],
                    }
                    added += 1
                    if current_count + added >= target_per_species:
                        abort_event.set()
                        for f in futures:
                            f.cancel()
                        pbar.close()
                        break
        finally:
            abort_event.set()
            pool.shutdown(wait=True, cancel_futures=True)

        final_count = len(list(species_dir.glob("*.jpg")))
        counts[slug] = final_count
        logger.info("[%s] Completed with %d images.", common_name, final_count)

    # Ensure every file on disk has a metadata row (if e.g. metadata was missing for a prior run)
    rows_to_write: list[dict[str, Any]] = []
    for sp in cfg["species"]:
        slug = sp["slug"]
        sp_dir = raw_dir / slug
        for jpg in sorted(sp_dir.glob("*.jpg")):
            rel_path = jpg.relative_to(root).as_posix()
            if rel_path in existing_meta:
                rows_to_write.append(existing_meta[rel_path])
            else:
                parts = jpg.stem.split("_")
                occ_guess = parts[-2] if len(parts) >= 3 else jpg.stem
                rows_to_write.append(
                    {
                        "image_path": rel_path,
                        "species": slug,
                        "occurrence_key": occ_guess,
                        "image_url": "",
                        "license": "",
                        "creator": "",
                        "state_province": "",
                        "event_date": "",
                    }
                )

    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        for r in rows_to_write:
            writer.writerow({col: r.get(col, "") for col in METADATA_COLUMNS})

    logger.info("Saved metadata for %d images to %s", len(rows_to_write), metadata_path)

    # Print final summary table and warn on low-count species
    print("\n=== VanaDrishti Download Summary ===")
    print(f"{'Species':<18} {'Slug':<16} {'Count':>6}")
    print("-" * 44)
    low_species: list[str] = []
    for sp in cfg["species"]:
        slug = sp["slug"]
        cnt = counts.get(slug, len(list((raw_dir / slug).glob("*.jpg"))))
        counts[slug] = cnt
        print(f"{sp['common_name']:<18} {slug:<16} {cnt:>6}")
        if cnt < 80:
            low_species.append(f"{sp['common_name']} ({cnt})")
    print("-" * 44)
    print(f"{'Total':<35} {sum(counts.values()):>6}\n")

    if low_species:
        logger.warning(
            "Species with fewer than 80 images (consider dropping or adding Wikimedia Commons images): %s",
            ", ".join(low_species),
        )

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Indian wildlife images from GBIF/iNaturalist.")
    parser.add_argument(
        "--max-per-species",
        type=int,
        default=None,
        help="Optional cap on images per species (useful for quick tests).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to config.yaml.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_dataset(max_per_species=args.max_per_species, config_path=args.config)


if __name__ == "__main__":
    main()
