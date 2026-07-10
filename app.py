"""
DAT Signal Cleaner — Streamlit app
==================================
Upload a zipped folder tree (e.g. DriveAways.zip) or individual .dat files,
inspect every channel MDA-style (status + preview trace), select signals to
remove, and download the cleaned files with the SAME folder structure and
SAME filenames.

Run:
    pip install streamlit asammdf plotly --break-system-packages
    streamlit run app.py

Compatible with Python 3.9+.
"""

import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(page_title="DAT Signal Cleaner", layout="wide")

# ----------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------
if "workdir" not in st.session_state:
    st.session_state.workdir = tempfile.mkdtemp(prefix="dat_cleaner_")
if "scans" not in st.session_state:
    st.session_state.scans = {}          # rel_path(str) -> list[ChannelInfo]
if "dat_files" not in st.session_state:
    st.session_state.dat_files = []      # list[(abs Path, rel Path)]
if "removals" not in st.session_state:
    st.session_state.removals = {}       # rel_path(str) -> set[(name, group)]
if "upload_token" not in st.session_state:
    st.session_state.upload_token = None
if "result_zip" not in st.session_state:
    st.session_state.result_zip = None

WORK = Path(st.session_state.workdir)
SRC = WORK / "in"
DST = WORK / "out"

STATUS_COLORS = {
    core.STATUS_HAS_DATA: "🟢",
    core.STATUS_PARTIAL: "🟡",
    core.STATUS_EMPTY: "🔴",
    core.STATUS_NON_NUMERIC: "🔵",
}


def reset_workspace():
    shutil.rmtree(SRC, ignore_errors=True)
    shutil.rmtree(DST, ignore_errors=True)
    st.session_state.scans = {}
    st.session_state.dat_files = []
    st.session_state.removals = {}
    st.session_state.result_zip = None


# ----------------------------------------------------------------------
# 1) Upload
# ----------------------------------------------------------------------
st.title("DAT Signal Cleaner")
st.caption(
    "Upload a **zipped folder** (structure preserved) or multiple **.dat** files. "
    "Inspect each signal's data status, remove unwanted/duplicate signals, and "
    "download the cleaned files with identical names and folder layout."
)

uploads = st.file_uploader(
    "Upload .zip of your folder (recommended for DriveAways-style trees) or .dat files",
    type=["zip", "dat"],
    accept_multiple_files=True,
)

if uploads:
    token = tuple((u.name, u.size) for u in uploads)
    if token != st.session_state.upload_token:
        st.session_state.upload_token = token
        reset_workspace()
        SRC.mkdir(parents=True, exist_ok=True)

        with st.spinner("Extracting and scanning files..."):
            for u in uploads:
                if u.name.lower().endswith(".zip"):
                    tmp_zip = WORK / u.name
                    tmp_zip.write_bytes(u.getvalue())
                    core.extract_zip(tmp_zip, SRC)
                    tmp_zip.unlink()
                else:
                    (SRC / u.name).write_bytes(u.getvalue())

            dats = sorted(SRC.rglob("*.dat"))
            errors = []
            for dat in dats:
                rel = dat.relative_to(SRC)
                try:
                    st.session_state.scans[str(rel)] = core.scan_file(dat)
                    st.session_state.dat_files.append((dat, rel))
                    st.session_state.removals[str(rel)] = set()
                except Exception as e:
                    errors.append(f"{rel}: {e}")

        if errors:
            st.error("Some files could not be read as MDF .dat:\n" + "\n".join(errors))

n_files = len(st.session_state.dat_files)
if n_files == 0:
    st.info("No files loaded yet. Zip your folder (e.g. `DriveAways/`) and upload it here.")
    st.stop()

st.success(f"Loaded {n_files} .dat file(s).")

# ----------------------------------------------------------------------
# 2) Auto-resolve duplicates (one click across ALL files)
# ----------------------------------------------------------------------
st.header("1 · Duplicate resolution")

col_a, col_b = st.columns([1, 3])
with col_a:
    if st.button("Auto-resolve duplicates in ALL files", type="primary"):
        lines_all = []
        for _abs, rel in st.session_state.dat_files:
            infos = st.session_state.scans[str(rel)]
            remove, report = core.auto_resolve(infos)
            st.session_state.removals[str(rel)] |= remove
            for line in report:
                lines_all.append(f"{rel} — {line}")
        st.session_state.auto_report = lines_all
with col_b:
    st.caption(
        "Rule: for each duplicated signal name with exactly **one populated** occurrence, "
        "the empty occurrence(s) are marked for removal. Files where **both** occurrences "
        "contain data are flagged as ambiguous — resolve those manually below. Nothing is "
        "written until you press Convert."
    )

if st.session_state.get("auto_report"):
    with st.expander("Auto-resolution report", expanded=True):
        for line in st.session_state.auto_report:
            if "AMBIGUOUS" in line:
                st.warning(line)
            elif "ALL-EMPTY" in line:
                st.error(line)
            else:
                st.text(line)

# ----------------------------------------------------------------------
# 2b) Bulk signal removal across ALL files
# ----------------------------------------------------------------------
st.header("2 · Bulk removal (all files)")
st.caption(
    "Pick signal name(s) and mark them for removal across **every uploaded file** "
    "in one go. Nothing is written until you press Convert."
)

# Build a union of signal names across all files, with a status summary
def base_name(name: str) -> str:
    """Strip INCA device suffix: 'ABS_VehicleSpeed\\CAN-Monitoring:1' -> 'ABS_VehicleSpeed'."""
    return name.split("\\")[0].strip()

name_summary = {}  # name -> {"files": int, "empty": int, "data": int}
for _abs, rel in st.session_state.dat_files:
    seen_in_file = set()
    for info in st.session_state.scans[str(rel)]:
        entry = name_summary.setdefault(info.name, {"files": 0, "empty": 0, "data": 0})
        if info.name not in seen_in_file:
            entry["files"] += 1
            seen_in_file.add(info.name)
        if info.status == core.STATUS_EMPTY:
            entry["empty"] += 1
        else:
            entry["data"] += 1

all_names = sorted(name_summary.keys())

def _bulk_label(name):
    s = name_summary[name]
    return f"{name}   [{s['files']} files · {s['data']} with data · {s['empty']} empty]"

bulk_names = st.multiselect(
    "Signal name(s) to remove from all files",
    options=all_names,
    format_func=_bulk_label,
)

match_base = st.checkbox(
    "Match by base name (ignore device suffix like '\\CAN-Monitoring:1') — "
    "use this when the same signal appears with different suffixes across recordings",
    value=True,
)

bulk_mode = st.radio(
    "Which occurrences to remove?",
    ["Only EMPTY occurrences (safe — keeps the populated copy of duplicates)",
     "ALL occurrences (removes the signal entirely, even where it has data)"],
    index=0,
    horizontal=False,
)
only_empty = bulk_mode.startswith("Only")

bcol1, bcol2 = st.columns(2)
with bcol1:
    if st.button("Mark selected signal(s) in ALL files", type="primary",
                 disabled=not bulk_names):
        targets = {base_name(n) for n in bulk_names} if match_base else set(bulk_names)
        n_marked = 0
        per_file = []  # (rel, marked, skipped_status, not_found)
        for _abs, rel in st.session_state.dat_files:
            marked = skipped = 0
            found_any = False
            for info in st.session_state.scans[str(rel)]:
                key_name = base_name(info.name) if match_base else info.name
                if key_name in targets:
                    found_any = True
                    if only_empty and info.status != core.STATUS_EMPTY:
                        skipped += 1
                        continue
                    if (info.name, info.group) not in st.session_state.removals[str(rel)]:
                        st.session_state.removals[str(rel)].add((info.name, info.group))
                        marked += 1
            per_file.append((str(rel), marked, skipped, found_any))
            n_marked += marked

        # force the per-file editor to re-render fresh so it reflects new marks
        st.session_state.editor_nonce = st.session_state.get("editor_nonce", 0) + 1

        n_not_found = sum(1 for _, _, _, found in per_file if not found)
        n_skipped_total = sum(s for _, _, s, _ in per_file)
        st.success(f"Marked {n_marked} occurrence(s) across {n_files} file(s).")
        if n_not_found or n_skipped_total:
            if n_not_found:
                st.warning(f"⚠️ Signal not found (name mismatch) in {n_not_found} file(s).")
            if n_skipped_total:
                st.warning(f"⚠️ Skipped {n_skipped_total} occurrence(s) because they contain "
                           f"data and mode is 'Only EMPTY'. Switch mode to 'ALL occurrences' "
                           f"if you want them removed anyway.")
        with st.expander("Per-file marking report", expanded=(n_not_found + n_skipped_total > 0)):
            for rel_str, marked, skipped, found in per_file:
                if not found:
                    st.error(f"{rel_str} — signal name NOT FOUND in this file")
                elif skipped and not marked:
                    st.warning(f"{rel_str} — 0 marked, {skipped} skipped (has data)")
                else:
                    st.text(f"{rel_str} — {marked} marked" + (f", {skipped} skipped (has data)" if skipped else ""))
with bcol2:
    if st.button("Clear ALL pending removals (all files)"):
        for rel_str in st.session_state.removals:
            st.session_state.removals[rel_str] = set()
        st.session_state.editor_nonce = st.session_state.get("editor_nonce", 0) + 1
        st.info("All pending removals cleared.")

# ----------------------------------------------------------------------
# 3) Per-file signal inspector (MDA-style)
# ----------------------------------------------------------------------
st.header("3 · Signal inspector (per file)")

file_options = [str(rel) for _abs, rel in st.session_state.dat_files]
sel_file = st.selectbox("File", file_options)
infos = st.session_state.scans[sel_file]
removals = st.session_state.removals[sel_file]

dups = core.find_duplicates(infos)
if dups:
    st.caption(f"Duplicated signal names in this file: {', '.join(dups.keys())}")

# --- signal table ---
rows = []
for info in infos:
    key = (info.name, info.group)
    rows.append({
        "Remove": key in removals,
        "Status": f"{STATUS_COLORS.get(info.status, '')} {info.status}",
        "Signal": info.name,
        "Group": info.group,
        "Samples": info.n_samples,
        "NaN %": round(info.nan_fraction * 100, 1),
        "Min": info.vmin,
        "Max": info.vmax,
        "Unit": info.unit,
        "Duplicate": "⚠️" if info.name in dups else "",
    })

df = pd.DataFrame(rows)
edited = st.data_editor(
    df,
    column_config={
        "Remove": st.column_config.CheckboxColumn("Remove", help="Tick to remove this occurrence from the output"),
    },
    disabled=[c for c in df.columns if c != "Remove"],
    hide_index=True,
    use_container_width=True,
    key=f"editor_{sel_file}_{st.session_state.get('editor_nonce', 0)}",
)

# sync edits back into session state
new_removals = set()
for _, row in edited.iterrows():
    if row["Remove"]:
        new_removals.add((row["Signal"], int(row["Group"])))
st.session_state.removals[sel_file] = new_removals

# --- preview plot (the MDA-style visual check) ---
st.subheader("Signal preview")
sig_labels = [f"{i.name}  (group {i.group})  {STATUS_COLORS.get(i.status,'')}" for i in infos]
sel_indices = st.multiselect(
    "Select signal(s) to preview — overlay duplicates to compare them directly",
    options=list(range(len(infos))),
    format_func=lambda i: sig_labels[i],
    default=[],
)

if sel_indices:
    fig = go.Figure()
    any_trace = False
    for i in sel_indices:
        info = infos[i]
        if info.preview_t and info.preview_v:
            fig.add_trace(go.Scattergl(
                x=info.preview_t, y=info.preview_v, mode="lines",
                name=f"{info.name} (grp {info.group})",
            ))
            any_trace = True
        else:
            st.warning(f"'{info.name}' (group {info.group}) has no plottable data — status: {info.status}")
    if any_trace:
        fig.update_layout(height=380, margin=dict(l=40, r=20, t=30, b=40),
                          xaxis_title="Time [s]", legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)

# --- pending removals summary ---
total_marked = sum(len(v) for v in st.session_state.removals.values())
st.header("4 · Convert")
if total_marked == 0:
    st.info("No signals marked for removal yet. Files with no removals will be copied through unchanged.")
else:
    with st.expander(f"{total_marked} signal occurrence(s) marked for removal — review before converting"):
        for rel_str, rem in st.session_state.removals.items():
            for name, grp in sorted(rem):
                st.text(f"{rel_str}  —  {name} (group {grp})")

# ----------------------------------------------------------------------
# 4) Convert + download
# ----------------------------------------------------------------------
if st.button("Convert all files", type="primary"):
    shutil.rmtree(DST, ignore_errors=True)
    progress = st.progress(0.0, text="Converting...")
    failures = []
    for k, (abs_path, rel) in enumerate(st.session_state.dat_files):
        try:
            core.remove_channels(abs_path, DST / rel, st.session_state.removals[str(rel)])
        except Exception as e:
            failures.append(f"{rel}: {e}")
        progress.progress((k + 1) / n_files, text=f"Converting {rel.name}")
    progress.empty()

    if failures:
        st.error("Failed:\n" + "\n".join(failures))
    converted = sorted(DST.rglob("*.dat"))
    if converted:
        out_zip = WORK / "converted.zip"
        core.build_output_zip(SRC, DST, out_zip)
        st.session_state.result_zip = out_zip.read_bytes()
        st.success(f"Converted {len(converted)} file(s). Folder structure and filenames preserved.")

if st.session_state.result_zip:
    st.download_button(
        "⬇ Download converted files (.zip — same structure, same names)",
        data=st.session_state.result_zip,
        file_name="converted.zip",
        mime="application/zip",
    )
