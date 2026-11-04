"""
features/cache.py
=================
Shared helpers for feature caches.

Contract (applies to every feature cache in data/features/):
  - Keyed by segment_id only.
  - No split, label, video_id, or path columns stored here.
  - Split is joined at evaluation time from segments.csv.
  - Resumable: any function that writes a cache accepts an existing partial
    file / parts and only processes the segments not yet present.
  - Wide features are written to .npz parts (segment_ids + vectors) and
    merged at the end, protected by atomic writes and half-written-last-line
    safeguards.

Public API
----------
load_done(path) -> set[str]
    Return the set of segment_ids already in a CSV cache file.

append_rows(path, rows)
    Atomically append a list of dicts to a CSV cache, writing the header
    only on first creation.

load_cache(path) -> pd.DataFrame | None
    Load a cache CSV, or return None if it does not exist / is empty.

save_npz_part(part_path, segment_ids, vectors)
    Safely save a wide-feature part to an .npz file using atomic rename.

load_npz_done(final_path, parts_dir) -> set[str]
    Return set of segment_ids already present in final_path or valid parts in parts_dir.

merge_npz_parts(parts_dir, final_path, delete_parts=False) -> tuple[np.ndarray, np.ndarray]
    Merge all valid .npz parts in parts_dir into final_path atomically.

load_npz_cache(path) -> tuple[np.ndarray, np.ndarray] | None
    Load (segment_ids, vectors) from an .npz cache file.
"""

from __future__ import annotations

import csv
import logging
import os
import pathlib
import zipfile

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CSV Cache Helpers & Half-Written Safeguard
# ─────────────────────────────────────────────────────────────────────────────

def _repair_half_written_csv(path: pathlib.Path) -> None:
    """
    Safeguard: check if the last line of a CSV file is incomplete (missing
    trailing newline or wrong number of columns), and strip it if corrupt.
    """
    if not path.exists() or path.stat().st_size == 0:
        return

    try:
        with path.open("rb") as f:
            content = f.read()

        if not content:
            return

        lines = content.splitlines(keepends=True)
        if not lines:
            return

        # Header check
        header_cols = len(lines[0].decode("utf-8", errors="ignore").strip().split(","))
        last_line = lines[-1].decode("utf-8", errors="ignore")

        # If last line has no trailing newline or has fewer columns than header, drop it
        is_incomplete = not lines[-1].endswith((b"\n", b"\r"))
        cols_count = len(last_line.strip().split(","))
        if is_incomplete or (len(lines) > 1 and cols_count < header_cols):
            log.warning("Detected half-written last line in %s. Truncating corrupt line.", path)
            clean_lines = lines[:-1]
            with path.open("wb") as f:
                f.writelines(clean_lines)
    except Exception as e:
        log.warning("Failed during CSV repair check on %s: %s", path, e)


def load_done(path: str | pathlib.Path) -> set[str]:
    """
    Return the set of segment_ids already written to *path*.
    Returns an empty set if the file does not exist.
    Includes a half-written-last-line safeguard.
    """
    p = pathlib.Path(path)
    if not p.exists():
        return set()

    _repair_half_written_csv(p)

    try:
        df = pd.read_csv(p, usecols=["segment_id"])
        return set(df["segment_id"].dropna().astype(str))
    except Exception as e:
        log.warning("Error reading %s with pandas (%s). Using fallback reader.", p, e)
        done_ids: set[str] = set()
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
                if not header or "segment_id" not in header:
                    return set()
                col_idx = header.index("segment_id")
                for row in reader:
                    if len(row) > col_idx and row[col_idx].strip():
                        done_ids.add(row[col_idx].strip())
            return done_ids
        except Exception:
            return set()


def append_rows(path: str | pathlib.Path,
                rows: list[dict]) -> None:
    """
    Append *rows* to a CSV at *path*.

    - Creates the file with a header on first call.
    - Appends without re-writing the header on subsequent calls.
    - Flushes to disk to minimize partial-write risks.
    - No-ops if *rows* is empty.
    """
    if not rows:
        return
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    write_header = not p.exists() or p.stat().st_size == 0
    fieldnames = list(rows[0].keys())

    with p.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())


def load_cache(path: str | pathlib.Path) -> pd.DataFrame | None:
    """
    Load a feature cache CSV. Returns None if the file is missing or empty.
    Applies half-written-line repair before loading.
    """
    p = pathlib.Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return None
    _repair_half_written_csv(p)
    try:
        return pd.read_csv(p)
    except Exception as e:
        log.warning("Failed to load cache %s: %s", p, e)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# NPZ Part Caching & Wide Features (Atomic Writes & Recovery)
# ─────────────────────────────────────────────────────────────────────────────

def save_npz_part(part_path: str | pathlib.Path,
                  segment_ids: list[str] | np.ndarray,
                  vectors: np.ndarray) -> None:
    """
    Safely write a batch of wide features to an .npz file.
    Uses atomic write via a temporary file to safeguard against half-written files.
    """
    p = pathlib.Path(part_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    ids = np.asarray(segment_ids, dtype=str)
    vecs = np.asarray(vectors, dtype=np.float32)

    tmp_path = p.with_name(f"{p.stem}.tmp.npz")
    with tmp_path.open("wb") as fh:
        np.savez_compressed(fh, segment_ids=ids, vectors=vecs)
        fh.flush()
        os.fsync(fh.fileno())

    # Atomic rename replace
    tmp_path.replace(p)


def load_npz_done(final_path: str | pathlib.Path | None = None,
                  parts_dir: str | pathlib.Path | None = None) -> set[str]:
    """
    Return the set of segment_ids already written, checking both the merged
    final .npz file and all unmerged .npz part files. Corrupted or half-written
    part files are safely discarded.
    """
    done_ids: set[str] = set()

    # 1. Check final merged cache
    if final_path is not None:
        p_final = pathlib.Path(final_path)
        if p_final.exists() and p_final.stat().st_size > 0:
            try:
                with np.load(p_final) as data:
                    if "segment_ids" in data:
                        done_ids.update(data["segment_ids"].astype(str))
            except Exception as e:
                log.warning("Could not load final cache %s (%s). Will re-examine parts.", p_final, e)

    # 2. Check parts directory
    if parts_dir is not None:
        p_dir = pathlib.Path(parts_dir)
        if p_dir.exists():
            for part in sorted(p_dir.glob("*.npz")):
                if part.name.endswith(".tmp.npz"):
                    # Half-written temporary file leftover from an interrupted write
                    try:
                        part.unlink()
                    except OSError:
                        pass
                    continue
                try:
                    with np.load(part) as data:
                        if "segment_ids" in data:
                            done_ids.update(data["segment_ids"].astype(str))
                except (zipfile.BadZipFile, EOFError, OSError) as e:
                    log.warning("Corrupt or half-written part %s (%s). Deleting.", part, e)
                    try:
                        part.unlink()
                    except OSError:
                        pass

    return done_ids


def merge_npz_parts(parts_dir: str | pathlib.Path,
                    final_path: str | pathlib.Path,
                    delete_parts: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Merge all valid .npz part files in *parts_dir* into *final_path*.
    Maintains segment_id uniqueness and writes atomically.

    Returns
    -------
    (segment_ids, vectors) as numpy arrays.
    """
    p_dir = pathlib.Path(parts_dir)
    p_final = pathlib.Path(final_path)
    p_final.parent.mkdir(parents=True, exist_ok=True)

    all_ids: list[str] = []
    all_vecs: list[np.ndarray] = []
    seen: set[str] = set()

    # If final already exists, load existing contents first
    if p_final.exists() and p_final.stat().st_size > 0:
        try:
            with np.load(p_final) as data:
                existing_ids = list(data["segment_ids"].astype(str))
                existing_vecs = data["vectors"]
                for sid, vec in zip(existing_ids, existing_vecs):
                    if sid not in seen:
                        seen.add(sid)
                        all_ids.append(sid)
                        all_vecs.append(vec)
        except Exception as e:
            log.warning("Error reading pre-existing %s: %s", p_final, e)

    # Read all parts
    valid_parts: list[pathlib.Path] = []
    if p_dir.exists():
        for part in sorted(p_dir.glob("*.npz")):
            if part.name.endswith(".tmp.npz"):
                try:
                    part.unlink()
                except OSError:
                    pass
                continue
            try:
                with np.load(part) as data:
                    part_ids = list(data["segment_ids"].astype(str))
                    part_vecs = data["vectors"]
                    for sid, vec in zip(part_ids, part_vecs):
                        if sid not in seen:
                            seen.add(sid)
                            all_ids.append(sid)
                            all_vecs.append(vec)
                valid_parts.append(part)
            except Exception as e:
                log.warning("Skipping corrupted part %s: %s", part, e)
                try:
                    part.unlink()
                except OSError:
                    pass

    if not all_ids:
        empty_ids = np.array([], dtype=str)
        empty_vecs = np.empty((0, 0), dtype=np.float32)
        return empty_ids, empty_vecs

    # Align to segments.csv order if available
    segments_csv = p_final.parent.parent / "segments.csv"
    if segments_csv.exists():
        try:
            seg_order = pd.read_csv(segments_csv, usecols=["segment_id"])["segment_id"].astype(str).tolist()
            id_to_vec = dict(zip(all_ids, all_vecs))
            ordered_ids = [sid for sid in seg_order if sid in id_to_vec]
            remaining = [sid for sid in all_ids if sid not in set(ordered_ids)]
            ordered_ids.extend(remaining)
            all_ids = ordered_ids
            all_vecs = [id_to_vec[sid] for sid in all_ids]
        except Exception as e:
            log.warning("Could not align by segments.csv: %s", e)

    final_ids = np.array(all_ids, dtype=str)
    final_vecs = np.stack(all_vecs, axis=0).astype(np.float32)

    # Atomic write to final_path
    tmp_final = p_final.with_name(f"{p_final.stem}.tmp.npz")
    with tmp_final.open("wb") as fh:
        np.savez_compressed(fh, segment_ids=final_ids, vectors=final_vecs)
        fh.flush()
        os.fsync(fh.fileno())
    tmp_final.replace(p_final)

    log.info("Merged %d parts into %s (total %d segments, feature dim %d).",
             len(valid_parts), p_final, len(final_ids), final_vecs.shape[1] if len(final_vecs) > 0 else 0)

    if delete_parts:
        for p in valid_parts:
            try:
                p.unlink()
            except OSError:
                pass

    return final_ids, final_vecs


def load_npz_cache(path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load (segment_ids, vectors) from an .npz file.
    Returns None if missing or invalid.
    """
    p = pathlib.Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        with np.load(p) as data:
            return data["segment_ids"].astype(str), data["vectors"].astype(np.float32)
    except Exception as e:
        log.warning("Failed to load npz cache %s: %s", p, e)
        return None
