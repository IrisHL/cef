"""
Utilities for building scan-pair manifests from a directory of NIfTI files.

Expected naming convention
--------------------------
Files must be named  ``{patient_id}_{YYYYMMDD}.nii.gz``  (or ``.nii``).
The same stem must appear in both the images directory and the segmentations
directory so that the two can be matched automatically.

Example layout::

    data/
    ├── images/
    │   ├── patient01_20230101.nii.gz
    │   ├── patient01_20230301.nii.gz
    │   └── patient02_20230115.nii.gz
    └── segmentations/
        ├── patient01_20230101.nii.gz
        ├── patient01_20230301.nii.gz
        └── patient02_20230115.nii.gz

Pairs are always consecutive in time within a patient.
"""

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

_DATE_RE = re.compile(r"(\d{8})$")  # YYYYMMDD at end of stem


def _parse_stem(stem: str) -> tuple[str, str] | None:
    """Return (patient_id, yyyymmdd) from a stem, or None if not parseable."""
    m = _DATE_RE.search(stem)
    if m is None:
        return None
    date = m.group(1)
    patient_id = stem[: m.start()].rstrip("_")
    if not patient_id:
        return None
    return patient_id, date


def make_scan_pairs(
    images_dir: str | Path,
    segmentations_dir: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """
    Build a scan-pairs CSV from two directories of NIfTI files.

    Parameters
    ----------
    images_dir:
        Directory containing contrast-enhanced MRI scans named
        ``{patient_id}_{YYYYMMDD}.nii[.gz]``.
    segmentations_dir:
        Directory containing tumour segmentation masks with **identical stems**
        to the corresponding image files.
    output_csv:
        Optional path to write the resulting CSV.  If *None* the CSV is not
        saved to disk.

    Returns
    -------
    pandas.DataFrame with columns:
        patient_id, baseline_date, followup_date,
        baseline_path, followup_path,
        baseline_seg_path, followup_seg_path
    """
    images_dir = Path(images_dir)
    segmentations_dir = Path(segmentations_dir)

    # Collect all image files and index by stem
    image_index: dict[str, Path] = {}
    for p in sorted(images_dir.iterdir()):
        if p.suffix in {".gz", ".nii"} and ".nii" in p.name:
            stem = p.name.replace(".nii.gz", "").replace(".nii", "")
            image_index[stem] = p

    # Group by patient; only keep entries that also have a segmentation
    by_patient: dict[str, list[dict]] = defaultdict(list)
    missing_segs: list[str] = []

    for stem, img_path in image_index.items():
        parsed = _parse_stem(stem)
        if parsed is None:
            continue
        patient_id, date = parsed

        seg_path = segmentations_dir / img_path.name
        if not seg_path.exists():
            missing_segs.append(stem)
            continue

        by_patient[patient_id].append({"date": date, "img": img_path, "seg": seg_path})

    if missing_segs:
        print(
            f"[cef] Warning: {len(missing_segs)} image(s) have no matching segmentation "
            f"and were skipped (e.g. {missing_segs[0]})."
        )

    # Build consecutive pairs sorted by date
    rows = []
    skipped_single = []

    for patient_id, entries in sorted(by_patient.items()):
        entries.sort(key=lambda e: e["date"])

        if len(entries) < 2:
            skipped_single.append(patient_id)
            continue

        for i in range(len(entries) - 1):
            bl, fu = entries[i], entries[i + 1]
            rows.append(
                {
                    "patient_id": patient_id,
                    "baseline_date": bl["date"],
                    "followup_date": fu["date"],
                    "baseline_path": str(bl["img"]),
                    "followup_path": str(fu["img"]),
                    "baseline_seg_path": str(bl["seg"]),
                    "followup_seg_path": str(fu["seg"]),
                }
            )

    if skipped_single:
        print(
            f"[cef] Warning: {len(skipped_single)} patient(s) have only one timepoint "
            f"and were skipped."
        )

    df = pd.DataFrame(rows)
    print(
        f"[cef] Created {len(df)} scan pair(s) across "
        f"{df['patient_id'].nunique() if not df.empty else 0} patient(s)."
    )

    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"[cef] Saved to {output_csv}")

    return df
