"""
core.py — UI-independent logic for the DAT Signal Cleaner app.

Handles:
  - Zip extraction with folder structure preserved
  - Recursive discovery of .dat (MDF) files
  - Per-channel data-status scan (MDA-style: has data / empty / partial)
  - Duplicate resolution + user-selected signal removal
  - Saving with asammdf's forced-extension workaround (output keeps the
    original .dat filename)
  - Re-zipping the cleaned tree with identical relative paths

Requires: asammdf, numpy
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from asammdf import MDF


# ----------------------------------------------------------------------
# Data status
# ----------------------------------------------------------------------

STATUS_HAS_DATA = "HAS DATA"
STATUS_EMPTY = "EMPTY"
STATUS_PARTIAL = "PARTIAL"
STATUS_NON_NUMERIC = "NON-NUMERIC"


@dataclass
class ChannelInfo:
    name: str
    group: int
    index: int
    n_samples: int
    status: str
    nan_fraction: float
    unit: str = ""
    preview_t: list = field(default_factory=list)
    preview_v: list = field(default_factory=list)
    vmin: float | None = None
    vmax: float | None = None


def _classify(samples, nan_ratio_threshold: float = 0.99):
    """Return (status, nan_fraction) for a sample array."""
    if samples is None or len(samples) == 0:
        return STATUS_EMPTY, 1.0
    try:
        arr = np.asarray(samples, dtype=float)
    except (ValueError, TypeError):
        return STATUS_NON_NUMERIC, 0.0
    nan_mask = np.isnan(arr)
    if nan_mask.all():
        return STATUS_EMPTY, 1.0
    frac = float(nan_mask.sum()) / len(arr)
    if frac >= nan_ratio_threshold:
        return STATUS_EMPTY, frac
    if frac > 0.0:
        return STATUS_PARTIAL, frac
    return STATUS_HAS_DATA, 0.0


def scan_file(path: str | Path, preview_points: int = 400,
              nan_ratio_threshold: float = 0.99) -> list[ChannelInfo]:
    """
    Scan one MDF .dat file and return per-channel status info,
    including a decimated preview trace for plotting (MDA-style check).
    Time/master channels are excluded.
    """
    infos: list[ChannelInfo] = []
    mdf = MDF(str(path))
    try:
        for gi, group in enumerate(mdf.groups):
            for ci, ch in enumerate(group.channels):
                if ch.name.lower() in ("time", "t"):
                    continue
                try:
                    sig = mdf.get(ch.name, group=gi)
                except Exception:
                    continue
                status, frac = _classify(sig.samples, nan_ratio_threshold)

                preview_t: list = []
                preview_v: list = []
                vmin = vmax = None
                if status in (STATUS_HAS_DATA, STATUS_PARTIAL) and len(sig.samples) > 0:
                    try:
                        arr = np.asarray(sig.samples, dtype=float)
                        ts = np.asarray(sig.timestamps, dtype=float)
                        step = max(1, len(arr) // preview_points)
                        preview_t = ts[::step].tolist()
                        preview_v = arr[::step].tolist()
                        finite = arr[np.isfinite(arr)]
                        if len(finite):
                            vmin = float(finite.min())
                            vmax = float(finite.max())
                    except (ValueError, TypeError):
                        pass

                infos.append(ChannelInfo(
                    name=ch.name, group=gi, index=ci,
                    n_samples=len(sig.samples) if sig.samples is not None else 0,
                    status=status, nan_fraction=frac,
                    unit=str(getattr(sig, "unit", "") or ""),
                    preview_t=preview_t, preview_v=preview_v,
                    vmin=vmin, vmax=vmax,
                ))
    finally:
        mdf.close()
    return infos


# ----------------------------------------------------------------------
# Removal / conversion
# ----------------------------------------------------------------------

def remove_channels(src_path: str | Path, dst_path: str | Path,
                    remove_specs: set[tuple[str, int]]) -> Path:
    """
    Write a copy of src_path to dst_path with the channels in
    remove_specs removed. remove_specs is a set of (channel_name, group_idx).
    Output keeps EXACTLY the dst_path filename (works around asammdf's
    save() forcing .mdf/.mf4 extensions).
    If remove_specs is empty the file is byte-copied unchanged.
    """
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if not remove_specs:
        shutil.copy2(src_path, dst_path)
        return dst_path

    mdf = MDF(str(src_path))
    try:
        keep_specs = []
        for gi, group in enumerate(mdf.groups):
            for ci, ch in enumerate(group.channels):
                if ch.name.lower() in ("time", "t"):
                    continue
                if (ch.name, gi) in remove_specs:
                    continue
                keep_specs.append((ch.name, gi, ci))

        filtered = mdf.filter(keep_specs)
    finally:
        mdf.close()

    try:
        actual = Path(filtered.save(str(dst_path), overwrite=True))
    finally:
        filtered.close()

    if actual != dst_path:
        if dst_path.exists():
            dst_path.unlink()
        shutil.move(str(actual), str(dst_path))
    return dst_path


# ----------------------------------------------------------------------
# Zip / folder handling
# ----------------------------------------------------------------------

def extract_zip(zip_bytes_path: str | Path, extract_dir: str | Path) -> list[Path]:
    """Extract an uploaded zip preserving structure; return all .dat paths."""
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_bytes_path)) as zf:
        # basic zip-slip guard
        for member in zf.namelist():
            target = (extract_dir / member).resolve()
            if not str(target).startswith(str(extract_dir.resolve())):
                raise ValueError(f"Unsafe path in zip: {member}")
        zf.extractall(str(extract_dir))
    return sorted(extract_dir.rglob("*.dat"))


def build_output_zip(src_root: str | Path, dst_root: str | Path,
                     out_zip_path: str | Path) -> Path:
    """
    Zip dst_root, using relative paths mirrored from the original tree,
    so the downloaded archive matches the uploaded structure exactly.
    """
    src_root = Path(src_root)
    dst_root = Path(dst_root)
    out_zip_path = Path(out_zip_path)
    with zipfile.ZipFile(str(out_zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(dst_root.rglob("*")):
            if p.is_file():
                zf.write(str(p), str(p.relative_to(dst_root)))
    return out_zip_path


def find_duplicates(infos: list[ChannelInfo]) -> dict[str, list[ChannelInfo]]:
    """Group ChannelInfo objects by name; return only names occurring >1 time."""
    by_name: dict[str, list[ChannelInfo]] = {}
    for info in infos:
        by_name.setdefault(info.name, []).append(info)
    return {n: lst for n, lst in by_name.items() if len(lst) > 1}


def auto_resolve(infos: list[ChannelInfo]) -> tuple[set[tuple[str, int]], list[str]]:
    """
    Standard auto rule: for each duplicated name with exactly one
    populated occurrence, mark all EMPTY occurrences for removal.
    Returns (remove_specs, report_lines). Ambiguous cases are reported
    but NOT auto-removed.
    """
    remove: set[tuple[str, int]] = set()
    report: list[str] = []
    for name, lst in find_duplicates(infos).items():
        populated = [c for c in lst if c.status in (STATUS_HAS_DATA, STATUS_PARTIAL, STATUS_NON_NUMERIC)]
        empty = [c for c in lst if c.status == STATUS_EMPTY]
        if len(populated) == 1 and empty:
            for c in empty:
                remove.add((name, c.group))
            report.append(f"AUTO  {name}: kept group {populated[0].group}, "
                          f"removed empty group(s) {[c.group for c in empty]}")
        elif len(populated) > 1:
            report.append(f"AMBIGUOUS  {name}: {len(populated)} populated occurrences "
                          f"(groups {[c.group for c in populated]}) — resolve manually")
        else:
            report.append(f"ALL-EMPTY  {name}: no occurrence has data — left untouched")
    return remove, report
