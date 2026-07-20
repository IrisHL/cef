"""
Aggregate per-cluster ARI summaries into Contrast Enhancement Fractions (CEF).

For each scan pair, ``compute_tdp.R`` writes a cluster-summary CSV.  This module
rolls those clusters up into the CEF as defined in the manuscript:

    CEF_prog = Σ (Size · TDP)  over "progression" clusters  / union tumour volume
    CEF_resp = Σ (Size · TDP)  over "response"    clusters  / union tumour volume

``Size · TDP`` is a cluster's guaranteed volume of truly changing voxels (the
TDP lower bound times the cluster size).  The union tumour volume is the spatial
union of the baseline and follow-up tumour masks (the ``union_vol`` column).
CEF_prog and CEF_resp are bounded in [0, 1].
"""

import re
from pathlib import Path

import pandas as pd

# Summary filenames are "{patient_id}_{YYYYMMDD}_{YYYYMMDD}_summary.csv".
# patient_id may contain hyphens but no underscores (see make_scan_pairs).
_NAME_RE = re.compile(r"^(?P<pid>.+)_(?P<bl>\d{8})_(?P<fu>\d{8})$")

CEF_COLUMNS = [
    "patient_id", "baseline_date", "followup_date",
    "n_clusters", "union_vol", "cef_prog", "cef_resp",
]


def compute_cef(summary_csv: str | Path) -> dict:
    """
    Compute CEF metrics for a single scan pair from its summary CSV.

    Parameters
    ----------
    summary_csv:
        Path to a ``{...}_summary.csv`` written by the pipeline (either a
        cluster summary or a "no significant clusters" summary).

    Returns
    -------
    dict with keys ``patient_id``, ``baseline_date``, ``followup_date``,
    ``n_clusters``, ``union_vol``, ``cef_prog``, ``cef_resp``.
    """
    summary_csv = Path(summary_csv)
    df = pd.read_csv(summary_csv)

    # Identify the pair.  The "no clusters" summary carries patient_id/date
    # columns; the cluster summary does not, so fall back to the filename.
    if {"patient_id", "baseline_date", "followup_date"} <= set(df.columns):
        pid = str(df["patient_id"].iloc[0])
        bl  = str(df["baseline_date"].iloc[0])
        fu  = str(df["followup_date"].iloc[0])
    else:
        stem = summary_csv.name.replace("_summary.csv", "")
        m = _NAME_RE.match(stem)
        pid, bl, fu = (m.group("pid"), m.group("bl"), m.group("fu")) if m else (stem, "", "")

    union_vol = float(df["union_vol"].iloc[0]) if "union_vol" in df.columns and len(df) else 0.0

    cef_prog = cef_resp = 0.0
    n_clusters = 0
    if {"Size", "TDP(lower)", "direction"} <= set(df.columns):
        clusters = df[df["Size"].notna()]
        n_clusters = len(clusters)
        if union_vol > 0 and n_clusters:
            contrib = clusters["Size"] * clusters["TDP(lower)"]
            cef_prog = float(contrib[clusters["direction"] == "progression"].sum()) / union_vol
            cef_resp = float(contrib[clusters["direction"] == "response"].sum()) / union_vol

    return {
        "patient_id": pid,
        "baseline_date": bl,
        "followup_date": fu,
        "n_clusters": n_clusters,
        "union_vol": union_vol,
        "cef_prog": cef_prog,
        "cef_resp": cef_resp,
    }


def compute_cef_dataset(results_dir: str | Path,
                        output_csv: str | Path | None = None) -> pd.DataFrame:
    """
    Compute CEF metrics for every summary in a results directory.

    Parameters
    ----------
    results_dir:
        Either the pipeline output directory (containing a ``cluster_stats``
        subdirectory) or the ``cluster_stats`` directory itself.
    output_csv:
        Optional path to write the resulting table.

    Returns
    -------
    pandas.DataFrame with one row per scan pair and the columns in
    :data:`CEF_COLUMNS`.
    """
    results_dir = Path(results_dir)
    stats_dir = results_dir / "cluster_stats"
    if not stats_dir.is_dir():
        stats_dir = results_dir  # already pointed at cluster_stats

    rows = [compute_cef(f) for f in sorted(stats_dir.glob("*_summary.csv"))]
    df = pd.DataFrame(rows, columns=CEF_COLUMNS)

    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"[cef] CEF summary written to {output_csv}")

    return df
