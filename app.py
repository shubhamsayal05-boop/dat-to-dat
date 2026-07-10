"""
DAT Signal Cleaner — Advanced Streamlit app
============================================
Upload a zipped folder tree or individual .dat files, inspect every channel
MDA-style, resolve duplicates, bulk-remove signals, and download cleaned
files with the same folder structure and filenames.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="DAT Signal Cleaner Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* App shell */
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
    header[data-testid="stHeader"] { background: transparent; }

    /* Hero */
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0d9488 100%);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
        color: #f8fafc;
        box-shadow: 0 8px 32px rgba(15, 23, 42, 0.25);
    }
    .hero h1 { color: #fff !important; font-size: 1.85rem !important; margin: 0 0 0.35rem 0 !important; font-weight: 700 !important; }
    .hero p { color: #cbd5e1 !important; margin: 0 !important; font-size: 0.95rem !important; line-height: 1.5 !important; }

    /* KPI cards */
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.75rem; margin-bottom: 1.25rem; }
    .kpi-card {
        background: #fff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
    .kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; font-weight: 600; }
    .kpi-value { font-size: 1.65rem; font-weight: 700; color: #0f172a; line-height: 1.2; margin-top: 0.15rem; }
    .kpi-sub { font-size: 0.75rem; color: #94a3b8; margin-top: 0.1rem; }
    .kpi-green .kpi-value { color: #059669; }
    .kpi-amber .kpi-value { color: #d97706; }
    .kpi-red .kpi-value { color: #dc2626; }
    .kpi-blue .kpi-value { color: #2563eb; }
    .kpi-teal .kpi-value { color: #0d9488; }

    /* Status badges */
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-has { background: #d1fae5; color: #065f46; }
    .badge-partial { background: #fef3c7; color: #92400e; }
    .badge-empty { background: #fee2e2; color: #991b1b; }
    .badge-non { background: #dbeafe; color: #1e40af; }

    /* Section cards */
    .section-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] { background: #f1f5f9; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 0.25rem; background: #f1f5f9; border-radius: 10px; padding: 0.25rem; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; font-weight: 500; }
    .stTabs [aria-selected="true"] { background: #fff !important; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }

    /* File tree */
    .file-tree-item { font-size: 0.82rem; color: #475569; padding: 0.15rem 0; font-family: ui-monospace, monospace; }

    div[data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
</style>
""", unsafe_allow_html=True)

STATUS_META = {
    core.STATUS_HAS_DATA: {"icon": "🟢", "badge": "badge-has", "color": "#059669"},
    core.STATUS_PARTIAL: {"icon": "🟡", "badge": "badge-partial", "color": "#d97706"},
    core.STATUS_EMPTY: {"icon": "🔴", "badge": "badge-empty", "color": "#dc2626"},
    core.STATUS_NON_NUMERIC: {"icon": "🔵", "badge": "badge-non", "color": "#2563eb"},
}

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "workdir" not in st.session_state:
    st.session_state.workdir = tempfile.mkdtemp(prefix="dat_cleaner_")
if "scans" not in st.session_state:
    st.session_state.scans = {}
if "dat_files" not in st.session_state:
    st.session_state.dat_files = []
if "removals" not in st.session_state:
    st.session_state.removals = {}
if "upload_token" not in st.session_state:
    st.session_state.upload_token = None
if "result_zip" not in st.session_state:
    st.session_state.result_zip = None
if "auto_report" not in st.session_state:
    st.session_state.auto_report = []
if "editor_nonce" not in st.session_state:
    st.session_state.editor_nonce = 0
if "nan_threshold" not in st.session_state:
    st.session_state.nan_threshold = 0.99
if "preview_points" not in st.session_state:
    st.session_state.preview_points = 400
if "removal_history" not in st.session_state:
    st.session_state.removal_history = []

WORK = Path(st.session_state.workdir)
SRC = WORK / "in"
DST = WORK / "out"


def reset_workspace():
    shutil.rmtree(SRC, ignore_errors=True)
    shutil.rmtree(DST, ignore_errors=True)
    st.session_state.scans = {}
    st.session_state.dat_files = []
    st.session_state.removals = {}
    st.session_state.result_zip = None
    st.session_state.auto_report = []
    st.session_state.removal_history = []


def snapshot_removals() -> dict[str, set[tuple[str, int]]]:
    return {k: set(v) for k, v in st.session_state.removals.items()}


def restore_removals(snap: dict[str, set[tuple[str, int]]]):
    st.session_state.removals = {k: set(v) for k, v in snap.items()}
    st.session_state.editor_nonce += 1


def push_history():
    st.session_state.removal_history.append(snapshot_removals())
    if len(st.session_state.removal_history) > 20:
        st.session_state.removal_history.pop(0)


def render_kpi(label: str, value, sub: str = "", css_class: str = ""):
    cls = f"kpi-card {css_class}".strip()
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="{cls}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def status_badge(status: str) -> str:
    meta = STATUS_META.get(status, {"icon": "", "badge": ""})
    return f'<span class="badge {meta["badge"]}">{meta["icon"]} {status}</span>'


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------

st.markdown("""
<div class="hero">
  <h1>📊 DAT Signal Cleaner Pro</h1>
  <p>Upload MDF <code>.dat</code> recordings, inspect every channel MDA-style, resolve duplicates,
  bulk-remove empty signals, and export cleaned files with identical folder structure.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — settings & file tree
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.session_state.nan_threshold = st.slider(
        "Empty threshold (NaN %)",
        min_value=0.90, max_value=1.0, value=st.session_state.nan_threshold,
        step=0.01,
        help="Channels with NaN fraction ≥ this value are classified as EMPTY.",
    )
    st.session_state.preview_points = st.slider(
        "Preview plot points",
        min_value=100, max_value=2000, value=st.session_state.preview_points,
        step=100,
    )

    st.divider()
    st.markdown("### 📁 Loaded files")

    n_files = len(st.session_state.dat_files)
    if n_files == 0:
        st.caption("No files loaded yet.")
    else:
        st.caption(f"{n_files} `.dat` file(s)")
        for _abs, rel in st.session_state.dat_files[:50]:
            marked = len(st.session_state.removals.get(str(rel), set()))
            suffix = f" · {marked} marked" if marked else ""
            st.markdown(f'<div class="file-tree-item">📄 {rel}{suffix}</div>', unsafe_allow_html=True)
        if n_files > 50:
            st.caption(f"… and {n_files - 50} more")

    if st.session_state.removal_history:
        st.divider()
        if st.button("↩ Undo last bulk action", use_container_width=True):
            snap = st.session_state.removal_history.pop()
            restore_removals(snap)
            st.toast("Undid last bulk removal action", icon="↩")
            st.rerun()

# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

uploads = st.file_uploader(
    "Drop a `.zip` folder tree or multiple `.dat` files",
    type=["zip", "dat"],
    accept_multiple_files=True,
    help="Zip preserves folder structure (e.g. DriveAways/). Individual .dat files are supported too.",
)

if uploads:
    token = tuple((u.name, u.size) for u in uploads)
    if token != st.session_state.upload_token:
        st.session_state.upload_token = token
        reset_workspace()
        SRC.mkdir(parents=True, exist_ok=True)

        progress_bar = st.progress(0.0, text="Extracting uploads…")
        for u in uploads:
            if u.name.lower().endswith(".zip"):
                tmp_zip = WORK / u.name
                tmp_zip.write_bytes(u.getvalue())
                core.extract_zip(tmp_zip, SRC)
                tmp_zip.unlink()
            else:
                (SRC / u.name).write_bytes(u.getvalue())
        progress_bar.progress(0.3, text="Discovering .dat files…")

        dats = sorted(SRC.rglob("*.dat"))
        st.session_state.dat_files = [(d, d.relative_to(SRC)) for d in dats]

        status_text = st.empty()

        def on_scan(rel: str, current: int, total: int):
            progress_bar.progress(0.3 + 0.7 * current / max(total, 1), text=f"Scanning {rel} ({current}/{total})…")
            status_text.caption(f"Analyzing channels in `{rel}`")

        scans, errors = core.scan_all(
            st.session_state.dat_files,
            nan_ratio_threshold=st.session_state.nan_threshold,
            preview_points=st.session_state.preview_points,
            on_progress=on_scan,
        )
        st.session_state.scans = scans
        for rel in scans:
            st.session_state.removals.setdefault(rel, set())

        progress_bar.empty()
        status_text.empty()

        if errors:
            st.error("Some files could not be read as MDF `.dat`:\n" + "\n".join(errors))

n_files = len(st.session_state.dat_files)
if n_files == 0:
    st.info("👆 Upload a zipped folder (e.g. `DriveAways/`) or `.dat` files to get started.")
    st.stop()

# ---------------------------------------------------------------------------
# Global summary KPIs
# ---------------------------------------------------------------------------

summary = core.build_global_summary(st.session_state.scans, st.session_state.removals)
total_marked = sum(len(v) for v in st.session_state.removals.values())

kpi_cols = st.columns(6)
with kpi_cols[0]:
    render_kpi("Files", summary.n_files, css_class="kpi-teal")
with kpi_cols[1]:
    render_kpi("Channels", f"{summary.n_channels:,}", css_class="kpi-blue")
with kpi_cols[2]:
    render_kpi("Has Data", summary.n_has_data, css_class="kpi-green")
with kpi_cols[3]:
    render_kpi("Empty", summary.n_empty, css_class="kpi-red")
with kpi_cols[4]:
    render_kpi("Marked", total_marked, "pending removal", css_class="kpi-amber")
with kpi_cols[5]:
    render_kpi("Always Empty", summary.n_always_empty_signals, "signals w/ no data anywhere", css_class="kpi-red")

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------

tab_dash, tab_dup, tab_bulk, tab_inspect, tab_export = st.tabs([
    "📈 Dashboard",
    "🔁 Duplicates",
    "🗑️ Bulk Actions",
    "🔬 Inspector",
    "📦 Export",
])

# ---- Dashboard ----
with tab_dash:
    st.subheader("File overview")
    overview_rows = []
    for fs in summary.file_summaries:
        overview_rows.append({
            "File": fs.rel_path,
            "Channels": fs.n_channels,
            "Has Data": fs.n_has_data,
            "Partial": fs.n_partial,
            "Empty": fs.n_empty,
            "Non-numeric": fs.n_non_numeric,
            "Duplicates": fs.n_duplicates,
            "Marked": fs.n_marked,
        })
    st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

    st.subheader("Status distribution")
    chart_cols = st.columns(2)
    with chart_cols[0]:
        status_df = pd.DataFrame({
            "Status": [core.STATUS_HAS_DATA, core.STATUS_PARTIAL, core.STATUS_EMPTY, core.STATUS_NON_NUMERIC],
            "Count": [summary.n_has_data, summary.n_partial, summary.n_empty, summary.n_non_numeric],
        })
        st.bar_chart(status_df.set_index("Status"), color="#0d9488", height=280)
    with chart_cols[1]:
        if summary.n_always_empty_signals:
            st.warning(
                f"**{summary.n_always_empty_signals}** signal name(s) are EMPTY in every file they appear. "
                "Use **Bulk Actions → Remove globally empty signals** to clean them in one click."
            )
        if summary.n_ambiguous_duplicates:
            st.warning(
                f"**{summary.n_ambiguous_duplicates}** ambiguous duplicate group(s) need manual review "
                "in the Duplicates tab."
            )
        st.markdown("#### Quick actions")
        q1, q2 = st.columns(2)
        with q1:
            if st.button("Auto-resolve all duplicates", type="primary", key="dash_auto_dup"):
                push_history()
                total, lines = core.mark_empty_duplicates(st.session_state.scans, st.session_state.removals)
                st.session_state.auto_report = lines
                st.session_state.editor_nonce += 1
                st.toast(f"Marked {total} empty duplicate occurrence(s)", icon="✅")
                st.rerun()
        with q2:
            if st.button("Remove globally empty signals", key="dash_remove_global_empty"):
                push_history()
                ns = core.build_name_summary(st.session_state.scans)
                n = core.mark_all_empty_signals(st.session_state.scans, st.session_state.removals, ns)
                st.session_state.editor_nonce += 1
                st.toast(f"Marked {n} globally empty occurrence(s)", icon="🗑️")
                st.rerun()

# ---- Duplicates ----
with tab_dup:
    st.subheader("Duplicate resolution")
    st.caption(
        "For each duplicated signal name with exactly **one populated** occurrence, "
        "empty copies are marked for removal. Ambiguous cases (multiple populated copies) "
        "must be resolved manually in the Inspector."
    )

    dup_col1, dup_col2 = st.columns([1, 2])
    with dup_col1:
        if st.button("Auto-resolve duplicates in ALL files", type="primary", key="dup_auto_all"):
            push_history()
            total, lines = core.mark_empty_duplicates(st.session_state.scans, st.session_state.removals)
            st.session_state.auto_report = lines
            st.session_state.editor_nonce += 1
            st.success(f"Marked {total} occurrence(s) for removal.")
            st.rerun()

    if st.session_state.auto_report:
        with st.expander("Auto-resolution report", expanded=True):
            for line in st.session_state.auto_report:
                if "AMBIGUOUS" in line:
                    st.warning(line)
                elif "ALL-EMPTY" in line:
                    st.error(line)
                else:
                    st.text(line)

    st.subheader("Duplicate groups by file")
    dup_file = st.selectbox("Show duplicates for file", [fs.rel_path for fs in summary.file_summaries], key="dup_file_sel")
    dup_infos = st.session_state.scans.get(dup_file, [])
    dups = core.find_duplicates(dup_infos)
    if not dups:
        st.success("No duplicate signal names in this file.")
    else:
        for name, lst in sorted(dups.items()):
            with st.expander(f"⚠️ {name} ({len(lst)} occurrences)", expanded=len(lst) <= 3):
                rows = []
                for info in lst:
                    key = (info.name, info.group)
                    rows.append({
                        "Group": info.group,
                        "Status": info.status,
                        "Samples": info.n_samples,
                        "NaN %": round(info.nan_fraction * 100, 1),
                        "Marked": key in st.session_state.removals.get(dup_file, set()),
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ---- Bulk Actions ----
with tab_bulk:
    st.subheader("Bulk signal removal (all files)")
    name_summary = core.build_name_summary(st.session_state.scans)
    all_names = sorted(name_summary.keys())

    def _bulk_label(name):
        s = name_summary[name]
        return f"{name}   [{s['files']} files · {s['data']} with data · {s['empty']} empty]"

    bulk_search = st.text_input("Filter signal names", placeholder="Type to search…", key="bulk_search")
    filtered_names = [n for n in all_names if bulk_search.lower() in n.lower()] if bulk_search else all_names

    bulk_names = st.multiselect(
        "Signal name(s) to remove from all files",
        options=filtered_names,
        format_func=_bulk_label,
    )

    bcol1, bcol2, bcol3 = st.columns(3)
    with bcol1:
        match_base = st.checkbox(
            "Match by base name (ignore `\\CAN-Monitoring:1` suffix)",
            value=True,
        )
    with bcol2:
        bulk_mode = st.radio(
            "Remove mode",
            ["Only EMPTY", "ALL occurrences"],
            horizontal=True,
        )
    with bcol3:
        only_empty = bulk_mode == "Only EMPTY"

    action1, action2, action3 = st.columns(3)
    with action1:
        if st.button("Mark selected in ALL files", type="primary", disabled=not bulk_names, use_container_width=True):
            push_history()
            targets = {core.base_name(n) for n in bulk_names} if match_base else set(bulk_names)
            n_marked, per_file = core.mark_signals(
                st.session_state.scans, st.session_state.removals, targets,
                match_base=match_base, only_empty=only_empty,
            )
            st.session_state.editor_nonce += 1
            st.success(f"Marked {n_marked} occurrence(s) across {n_files} file(s).")
            n_not_found = sum(1 for _, _, _, found in per_file if not found)
            n_skipped = sum(s for _, _, s, _ in per_file)
            if n_not_found:
                st.warning(f"Signal not found in {n_not_found} file(s).")
            if n_skipped:
                st.warning(f"Skipped {n_skipped} occurrence(s) with data (Only EMPTY mode).")
            with st.expander("Per-file report"):
                for rel_str, marked, skipped, found in per_file:
                    if not found:
                        st.error(f"{rel_str} — NOT FOUND")
                    elif skipped and not marked:
                        st.warning(f"{rel_str} — 0 marked, {skipped} skipped")
                    else:
                        st.text(f"{rel_str} — {marked} marked" + (f", {skipped} skipped" if skipped else ""))
    with action2:
        if st.button("Remove globally empty signals", use_container_width=True):
            push_history()
            n = core.mark_all_empty_signals(st.session_state.scans, st.session_state.removals, name_summary)
            st.session_state.editor_nonce += 1
            st.toast(f"Marked {n} globally empty occurrence(s)", icon="🗑️")
            st.rerun()
    with action3:
        if st.button("Clear ALL pending removals", use_container_width=True):
            push_history()
            for rel_str in st.session_state.removals:
                st.session_state.removals[rel_str] = set()
            st.session_state.editor_nonce += 1
            st.info("All pending removals cleared.")
            st.rerun()

# ---- Inspector ----
with tab_inspect:
    st.subheader("Per-file signal inspector")

    inspect_cols = st.columns([2, 1, 1, 1])
    with inspect_cols[0]:
        sel_file = st.selectbox("File", [str(rel) for _abs, rel in st.session_state.dat_files], key="inspect_file")
    with inspect_cols[1]:
        search_q = st.text_input("Search signals", placeholder="Name or unit…", key="inspect_search")
    with inspect_cols[2]:
        status_filter = st.multiselect(
            "Status filter",
            options=list(core.ALL_STATUSES),
            default=list(core.ALL_STATUSES),
            key="inspect_status",
        )
    with inspect_cols[3]:
        sort_by = st.selectbox("Sort by", ["name", "status", "samples", "nan"], key="inspect_sort")

    show_dups_only = st.checkbox("Show duplicates only", key="inspect_dups_only")
    show_marked_only = st.checkbox("Show marked for removal only", key="inspect_marked_only")

    infos = st.session_state.scans[sel_file]
    removals = st.session_state.removals[sel_file]
    dups = core.find_duplicates(infos)

    filtered = core.filter_channels(
        infos,
        search=search_q,
        statuses=set(status_filter),
        duplicates_only=show_dups_only,
        marked=removals,
        marked_only=show_marked_only,
    )
    filtered = core.sort_channels(filtered, by=sort_by)

    if dups:
        st.caption(f"Duplicated names in this file: **{', '.join(sorted(dups.keys())[:8])}**"
                   + (f" (+{len(dups)-8} more)" if len(dups) > 8 else ""))

    rows = []
    for info in filtered:
        key = (info.name, info.group)
        meta = STATUS_META.get(info.status, {})
        rows.append({
            "Remove": key in removals,
            "Status": f"{meta.get('icon', '')} {info.status}",
            "Signal": info.name,
            "Group": info.group,
            "Samples": info.n_samples,
            "NaN %": round(info.nan_fraction * 100, 1),
            "Min": info.vmin,
            "Max": info.vmax,
            "Duration [s]": round(info.duration_s, 2) if info.duration_s else None,
            "Unit": info.unit,
            "Dup": "⚠️" if info.name in dups else "",
        })

    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No signals match the current filters.")
    else:
        edited = st.data_editor(
            df,
            column_config={
                "Remove": st.column_config.CheckboxColumn("Remove", help="Tick to remove this channel from output"),
            },
            disabled=[c for c in df.columns if c != "Remove"],
            hide_index=True,
            use_container_width=True,
            height=min(420, 38 + len(df) * 35),
            key=f"editor_{sel_file}_{st.session_state.editor_nonce}",
        )

        new_removals = set(removals)
        for _, row in edited.iterrows():
            key = (row["Signal"], int(row["Group"]))
            if row["Remove"]:
                new_removals.add(key)
            else:
                new_removals.discard(key)
        st.session_state.removals[sel_file] = new_removals

    st.subheader("Signal preview")
    sig_labels = [
        f"{i.name}  (grp {i.group})  {STATUS_META.get(i.status, {}).get('icon', '')}"
        for i in infos
    ]
    sel_indices = st.multiselect(
        "Overlay signals to compare (especially duplicates)",
        options=list(range(len(infos))),
        format_func=lambda i: sig_labels[i],
        default=[],
        key="preview_sel",
    )

    if sel_indices:
        fig = go.Figure()
        any_trace = False
        for i in sel_indices:
            info = infos[i]
            color = STATUS_META.get(info.status, {}).get("color", "#64748b")
            if info.preview_t and info.preview_v:
                fig.add_trace(go.Scattergl(
                    x=info.preview_t, y=info.preview_v, mode="lines",
                    name=f"{info.name} (grp {info.group})",
                    line=dict(color=color, width=2),
                    hovertemplate=(
                        f"<b>{info.name}</b><br>"
                        "Time: %{x:.3f} s<br>"
                        "Value: %{y:.4g}<br>"
                        f"Status: {info.status}<extra></extra>"
                    ),
                ))
                any_trace = True
            else:
                st.warning(f"`{info.name}` (group {info.group}) — no plottable data ({info.status})")
        if any_trace:
            fig.update_layout(
                height=420,
                margin=dict(l=48, r=24, t=36, b=48),
                xaxis_title="Time [s]",
                yaxis_title="Value",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                plot_bgcolor="#f8fafc",
                paper_bgcolor="#ffffff",
                hovermode="x unified",
            )
            fig.update_xaxes(showgrid=True, gridcolor="#e2e8f0")
            fig.update_yaxes(showgrid=True, gridcolor="#e2e8f0")
            st.plotly_chart(fig, use_container_width=True)

# ---- Export ----
with tab_export:
    st.subheader("Review & convert")

    total_marked = sum(len(v) for v in st.session_state.removals.values())
    if total_marked == 0:
        st.info("No signals marked for removal. Files will be copied through unchanged on convert.")
    else:
        st.metric("Pending removals", total_marked)
        with st.expander(f"Review {total_marked} marked occurrence(s)", expanded=total_marked <= 30):
            review_rows = []
            for rel_str, rem in st.session_state.removals.items():
                for name, grp in sorted(rem):
                    review_rows.append({"File": rel_str, "Signal": name, "Group": grp})
            st.dataframe(pd.DataFrame(review_rows), hide_index=True, use_container_width=True)

    st.divider()

    export_col1, export_col2 = st.columns(2)
    with export_col1:
        csv_data = core.export_scan_csv(st.session_state.scans, st.session_state.removals)
        st.download_button(
            "⬇ Download scan report (CSV)",
            data=csv_data,
            file_name="signal_scan_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with export_col2:
        if st.session_state.result_zip:
            st.download_button(
                "⬇ Download converted files (.zip)",
                data=st.session_state.result_zip,
                file_name="converted.zip",
                mime="application/zip",
                use_container_width=True,
                type="primary",
            )

    st.divider()

    if st.button("🚀 Convert all files", type="primary", use_container_width=True):
        shutil.rmtree(DST, ignore_errors=True)
        progress = st.progress(0.0, text="Converting…")
        failures = []
        for k, (abs_path, rel) in enumerate(st.session_state.dat_files):
            try:
                core.remove_channels(abs_path, DST / rel, st.session_state.removals[str(rel)])
            except Exception as e:
                failures.append(f"{rel}: {e}")
            progress.progress((k + 1) / n_files, text=f"Converting {rel.name}…")
        progress.empty()

        if failures:
            st.error("Failed:\n" + "\n".join(failures))
        converted = sorted(DST.rglob("*.dat"))
        if converted:
            out_zip = WORK / "converted.zip"
            core.build_output_zip(SRC, DST, out_zip)
            st.session_state.result_zip = out_zip.read_bytes()
            st.success(f"✅ Converted {len(converted)} file(s). Structure and filenames preserved.")
            st.balloons()
