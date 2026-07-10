"""
core.py — UI-independent logic for the DAT Signal Cleaner app.

Handles:
  - Zip extraction with folder structure preserved
  - Recursive discovery of .dat (MDF) files
  - Per-channel data-status scan (MDA-style: has data / empty / partial)
  - Duplicate resolution + user-selected signal removal
  - Global analytics, filtering, and CSV export
  - Saving with asammdf's forced-extension workaround (output keeps the
    original .dat filename)
  - Re-zipping the cleaned tree with identical relative paths

Requires: asammdf, numpy
"""

from __future__ import annotations

import csv
import io
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from asammdf import MDF


# ----------------------------------------------------------------------
# Data status
# ----------------------------------------------------------------------

STATUS_HAS_DATA = "HAS DATA"
STATUS_EMPTY = "EMPTY"
STATUS_PARTIAL = "PARTIAL"
STATUS_NON_NUMERIC = "NON-NUMERIC"

ALL_STATUSES = (STATUS_HAS_DATA, STATUS_PARTIAL, STATUS_EMPTY, STATUS_NON_NUMERIC)

STATUS_PRIORITY = {
    STATUS_HAS_DATA: 0,
    STATUS_PARTIAL: 1,
    STATUS_NON_NUMERIC: 2,
    STATUS_EMPTY: 3,
}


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
    duration_s: float | None = None


@dataclass
class FileSummary:
    rel_path: str
    n_channels: int
    n_has_data: int
    n_empty: int
    n_partial: int
    n_non_numeric: int
    n_duplicates: int
    n_marked: int = 0


@dataclass
class GlobalSummary:
    n_files: int
    n_channels: int
    n_has_data: int
    n_empty: int
    n_partial: int
    n_non_numeric: int
    n_unique_signals: int
    n_duplicate_names: int
    n_ambiguous_duplicates: int
    n_always_empty_signals: int
    file_summaries: list[FileSummary] = field(default_factory=list)


def base_name(name: str) -> str:
    """Strip INCA device suffix: 'ABS_VehicleSpeed\\CAN-Monitoring:1' -> 'ABS_VehicleSpeed'."""
    return name.split("\\")[0].strip()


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
                duration_s = None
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
                        if len(ts) >= 2:
                            duration_s = float(ts[-1] - ts[0])
                    except (ValueError, TypeError):
                        pass

                infos.append(ChannelInfo(
                    name=ch.name, group=gi, index=ci,
                    n_samples=len(sig.samples) if sig.samples is not None else 0,
                    status=status, nan_fraction=frac,
                    unit=str(getattr(sig, "unit", "") or ""),
                    preview_t=preview_t, preview_v=preview_v,
                    vmin=vmin, vmax=vmax,
                    duration_s=duration_s,
                ))
    finally:
        mdf.close()
    return infos


def scan_all(
    dat_files: Iterable[tuple[Path, Path]],
    nan_ratio_threshold: float = 0.99,
    preview_points: int = 400,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> tuple[dict[str, list[ChannelInfo]], list[str]]:
    """Scan multiple files; return scans dict and error messages."""
    scans: dict[str, list[ChannelInfo]] = {}
    errors: list[str] = []
    files = list(dat_files)
    total = len(files)
    for i, (dat, rel) in enumerate(files):
        if on_progress:
            on_progress(str(rel), i + 1, total)
        try:
            scans[str(rel)] = scan_file(
                dat,
                preview_points=preview_points,
                nan_ratio_threshold=nan_ratio_threshold,
            )
        except Exception as e:
            errors.append(f"{rel}: {e}")
    return scans, errors


# ----------------------------------------------------------------------
# Filtering & search
# ----------------------------------------------------------------------

def filter_channels(
    infos: list[ChannelInfo],
    search: str = "",
    statuses: set[str] | None = None,
    duplicates_only: bool = False,
    marked: set[tuple[str, int]] | None = None,
    marked_only: bool = False,
) -> list[ChannelInfo]:
    """Return channels matching search/status/duplicate filters."""
    dups = find_duplicates(infos) if duplicates_only else {}
    search_l = search.strip().lower()
    out: list[ChannelInfo] = []
    for info in infos:
        key = (info.name, info.group)
        if statuses and info.status not in statuses:
            continue
        if duplicates_only and info.name not in dups:
            continue
        if marked_only and (not marked or key not in marked):
            continue
        if search_l:
            hay = f"{info.name} {info.unit} {info.status}".lower()
            if search_l not in hay and search_l not in base_name(info.name).lower():
                continue
        out.append(info)
    return out


def sort_channels(infos: list[ChannelInfo], by: str = "name") -> list[ChannelInfo]:
    if by == "status":
        return sorted(infos, key=lambda c: (STATUS_PRIORITY.get(c.status, 99), c.name, c.group))
    if by == "samples":
        return sorted(infos, key=lambda c: (-c.n_samples, c.name, c.group))
    if by == "nan":
        return sorted(infos, key=lambda c: (-c.nan_fraction, c.name, c.group))
    return sorted(infos, key=lambda c: (c.name.lower(), c.group))


# ----------------------------------------------------------------------
# Analytics
# ----------------------------------------------------------------------

def summarize_file(rel_path: str, infos: list[ChannelInfo],
                   removals: set[tuple[str, int]] | None = None) -> FileSummary:
    dups = find_duplicates(infos)
    removals = removals or set()
    return FileSummary(
        rel_path=rel_path,
        n_channels=len(infos),
        n_has_data=sum(1 for i in infos if i.status == STATUS_HAS_DATA),
        n_empty=sum(1 for i in infos if i.status == STATUS_EMPTY),
        n_partial=sum(1 for i in infos if i.status == STATUS_PARTIAL),
        n_non_numeric=sum(1 for i in infos if i.status == STATUS_NON_NUMERIC),
        n_duplicates=sum(len(v) for v in dups.values()),
        n_marked=len(removals),
    )


def build_global_summary(
    scans: dict[str, list[ChannelInfo]],
    removals: dict[str, set[tuple[str, int]]] | None = None,
) -> GlobalSummary:
    """Aggregate stats across all scanned files."""
    removals = removals or {}
    name_stats: dict[str, dict[str, int]] = {}
    file_summaries: list[FileSummary] = []

    n_channels = n_has_data = n_empty = n_partial = n_non_numeric = 0
    for rel, infos in scans.items():
        fs = summarize_file(rel, infos, removals.get(rel, set()))
        file_summaries.append(fs)
        n_channels += fs.n_channels
        n_has_data += fs.n_has_data
        n_empty += fs.n_empty
        n_partial += fs.n_partial
        n_non_numeric += fs.n_non_numeric

        seen: set[str] = set()
        for info in infos:
            if info.name in seen:
                continue
            seen.add(info.name)
            entry = name_stats.setdefault(info.name, {"files": 0, "data": 0, "empty": 0})
            entry["files"] += 1
            if info.status == STATUS_EMPTY:
                entry["empty"] += 1
            else:
                entry["data"] += 1

    n_duplicate_names = sum(1 for rel, infos in scans.items() if find_duplicates(infos))
    n_ambiguous = 0
    for infos in scans.values():
        for _name, lst in find_duplicates(infos).items():
            populated = [c for c in lst if c.status != STATUS_EMPTY]
            if len(populated) > 1:
                n_ambiguous += 1

    n_always_empty = sum(
        1 for stats in name_stats.values()
        if stats["files"] > 0 and stats["data"] == 0
    )

    return GlobalSummary(
        n_files=len(scans),
        n_channels=n_channels,
        n_has_data=n_has_data,
        n_empty=n_empty,
        n_partial=n_partial,
        n_non_numeric=n_non_numeric,
        n_unique_signals=len(name_stats),
        n_duplicate_names=n_duplicate_names,
        n_ambiguous_duplicates=n_ambiguous,
        n_always_empty_signals=n_always_empty,
        file_summaries=sorted(file_summaries, key=lambda f: f.rel_path),
    )


def build_name_summary(scans: dict[str, list[ChannelInfo]]) -> dict[str, dict[str, int]]:
    """Union of signal names across files with per-status counts."""
    name_summary: dict[str, dict[str, int]] = {}
    for infos in scans.values():
        seen_in_file: set[str] = set()
        for info in infos:
            entry = name_summary.setdefault(info.name, {"files": 0, "empty": 0, "data": 0})
            if info.name not in seen_in_file:
                entry["files"] += 1
                seen_in_file.add(info.name)
            if info.status == STATUS_EMPTY:
                entry["empty"] += 1
            else:
                entry["data"] += 1
    return name_summary


def export_scan_csv(scans: dict[str, list[ChannelInfo]],
                    removals: dict[str, set[tuple[str, int]]] | None = None) -> str:
    """Return CSV text of all channels across all files."""
    removals = removals or {}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "file", "signal", "group", "status", "samples", "nan_pct",
        "min", "max", "unit", "duration_s", "duplicate", "marked_for_removal",
    ])
    for rel in sorted(scans):
        infos = scans[rel]
        dups = find_duplicates(infos)
        rem = removals.get(rel, set())
        for info in infos:
            writer.writerow([
                rel, info.name, info.group, info.status, info.n_samples,
                round(info.nan_fraction * 100, 2),
                info.vmin, info.vmax, info.unit,
                round(info.duration_s, 3) if info.duration_s is not None else "",
                "yes" if info.name in dups else "",
                "yes" if (info.name, info.group) in rem else "",
            ])
    return buf.getvalue()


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


def mark_signals(
    scans: dict[str, list[ChannelInfo]],
    removals: dict[str, set[tuple[str, int]]],
    target_names: set[str],
    *,
    match_base: bool = True,
    only_empty: bool = True,
) -> tuple[int, list[tuple[str, int, int, bool]]]:
    """
    Mark matching signals for removal across all files.
    Returns (total_marked, per_file_report) where report entries are
    (rel_path, marked, skipped_has_data, found_any).
    """
    n_marked = 0
    per_file: list[tuple[str, int, int, bool]] = []
    for rel, infos in scans.items():
        marked = skipped = 0
        found_any = False
        for info in infos:
            key_name = base_name(info.name) if match_base else info.name
            if key_name not in target_names:
                continue
            found_any = True
            if only_empty and info.status != STATUS_EMPTY:
                skipped += 1
                continue
            key = (info.name, info.group)
            if key not in removals.setdefault(rel, set()):
                removals[rel].add(key)
                marked += 1
        per_file.append((rel, marked, skipped, found_any))
        n_marked += marked
    return n_marked, per_file


def mark_all_empty_signals(
    scans: dict[str, list[ChannelInfo]],
    removals: dict[str, set[tuple[str, int]]],
    name_summary: dict[str, dict[str, int]] | None = None,
) -> int:
    """Mark every EMPTY occurrence of signals that have zero data across all files."""
    name_summary = name_summary or build_name_summary(scans)
    always_empty = {n for n, s in name_summary.items() if s["data"] == 0}
    n_marked = 0
    for rel, infos in scans.items():
        for info in infos:
            if info.name in always_empty and info.status == STATUS_EMPTY:
                key = (info.name, info.group)
                if key not in removals.setdefault(rel, set()):
                    removals[rel].add(key)
                    n_marked += 1
    return n_marked


def mark_empty_duplicates(
    scans: dict[str, list[ChannelInfo]],
    removals: dict[str, set[tuple[str, int]]],
) -> tuple[int, list[str]]:
    """Run auto_resolve on every file and merge removals."""
    lines: list[str] = []
    total = 0
    for rel, infos in scans.items():
        remove, report = auto_resolve(infos)
        removals.setdefault(rel, set()).update(remove)
        total += len(remove)
        for line in report:
            lines.append(f"{rel} — {line}")
    return total, lines


# ----------------------------------------------------------------------
# Zip / folder handling
# ----------------------------------------------------------------------

def extract_zip(zip_bytes_path: str | Path, extract_dir: str | Path) -> list[Path]:
    """Extract an uploaded zip preserving structure; return all .dat paths."""
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_bytes_path)) as zf:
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
