"""
Build a reference ECDF from the healthy tissue of a set of scan pairs.

The ECDF captures the null distribution of intensity residuals in healthy
tissue — every foreground voxel except the tumour — pooled across a reference
population.  It is used downstream to convert per-voxel residuals into
empirical p-values.  Because the tumour is excluded, the pairs need not be
treatment-stable.
"""

import gc
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ._io import load_nifti
from .intensity import fit_ransac_model, predict_image
from .masking import load_foreground


def build_reference_distribution(
    scan_pairs_csv: str | Path,
    output_path: str | Path,
    tumor_label: int = 2,
    masks_dir: str | Path | None = None,
    residual_range: tuple[float, float] = (-500, 500),
    num_bins: int = 1000,
) -> Path:
    """
    Build a reference ECDF from the healthy-tissue residuals of scan pairs.

    For each pair, residuals are collected from foreground voxels that are not
    tumour in either timepoint; the tumour (``tumor_label``) and background are
    excluded.  The pairs therefore do not need to be treatment-stable.

    Parameters
    ----------
    scan_pairs_csv:
        Path to a CSV with columns ``baseline_path``, ``followup_path``,
        ``baseline_seg_path``, ``followup_seg_path`` (and optionally
        ``patient_id``).  Use :func:`cef.make_scan_pairs` to generate this
        file from a directory of NIfTI scans.
    output_path:
        Where to write the ``.npz`` file (``x_bins``, ``y_bins``).
    tumor_label:
        Integer label in the segmentation that marks the tumour region.
        These voxels are excluded from the reference distribution.
    masks_dir:
        Optional directory containing pre-computed foreground masks (head,
        body, breast — any binary mask).  Files must follow the same
        ``{patient_id}_{YYYYMMDD}.nii.gz`` naming convention as the images.
        When a mask is not found for a given scan, Otsu thresholding is used
        as a fallback.
    residual_range:
        (min, max) range of residuals to include in the histogram.
    num_bins:
        Number of histogram bins.

    Returns
    -------
    Path to the saved ``.npz`` file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    masks_dir = Path(masks_dir) if masks_dir else None

    scan_pairs = pd.read_csv(scan_pairs_csv)
    required = {"baseline_path", "followup_path", "baseline_seg_path", "followup_seg_path"}
    missing = required - set(scan_pairs.columns)
    if missing:
        raise ValueError(f"scan_pairs_csv is missing columns: {sorted(missing)}")

    bin_edges = np.linspace(residual_range[0], residual_range[1], num_bins + 1)
    histogram = np.zeros(num_bins, dtype=np.int64)

    for _, row in tqdm(scan_pairs.iterrows(), total=len(scan_pairs), desc="Building ECDF"):
        pid = str(row.get("patient_id", "?"))
        try:
            bl, _  = load_nifti(row["baseline_path"])
            fu, _  = load_nifti(row["followup_path"])
            bl_seg, _ = load_nifti(row["baseline_seg_path"])
            fu_seg, _ = load_nifti(row["followup_seg_path"])

            bl_fg = load_foreground(masks_dir, row["baseline_path"], bl)
            fu_fg = load_foreground(masks_dir, row["followup_path"],  fu)

            healthy = (
                bl_fg & fu_fg
                & (bl_seg != tumor_label)
                & (fu_seg != tumor_label)
            )

            if healthy.sum() == 0:
                print(f"[cef] Skipping {pid}: empty healthy mask.")
                continue

            model = fit_ransac_model(bl, fu, healthy)
            predicted = predict_image(model, bl)
            residuals = (fu - predicted).astype(np.float32)[healthy]

            hist, _ = np.histogram(residuals, bins=bin_edges)
            histogram += hist

        except Exception as exc:
            print(f"[cef] Skipping {pid}: {exc}")
        finally:
            del bl, fu, bl_seg, fu_seg
            gc.collect()

    cumulative = np.cumsum(histogram)
    if cumulative[-1] == 0:
        raise RuntimeError("No residuals were collected. Check your scan-pairs CSV and paths.")

    ecdf_y = cumulative / cumulative[-1]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    np.savez_compressed(output_path, x_bins=bin_centers, y_bins=ecdf_y)
    print(f"[cef] ECDF saved to {output_path}")
    return output_path
