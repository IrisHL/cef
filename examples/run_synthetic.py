#!/usr/bin/env python3
"""
End-to-end CEF demo on synthetic data — no real scans required.

This script shows the full cohort workflow on generated NIfTI volumes:

  1. Generate a cohort of several patients whose tumours change between baseline
     and follow-up — enhancement increasing and/or the lesion growing
     (progression), enhancement fading and/or the lesion shrinking (response),
     and a persistent unchanged lesion (stable).
  2. Build a reference ECDF from the **healthy tissue** of those same pairs (the
     tumour is excluded), then run the whole cohort through the pipeline
     (:func:`cef.build_reference_distribution`, :func:`cef.process_dataset`).
  3. Print the per-patient cluster summaries and the Contrast Enhancement
     Fractions (:func:`cef.compute_cef_dataset`).

Realism note
------------
Every tumour is already present as a hyperintense lesion at baseline; what
differs is its *enhancement* at follow-up.  Healthy tissue is a smooth spatial
field that is shared between the two scans (plus an intensity offset and noise),
so the RANSAC normalisation recovers the scan-to-scan mapping and the residual
reflects the genuine change in enhancement — exactly what CEF is designed to
detect.  It doubles as an end-to-end smoke check.

Requirements
------------
The full environment, including R and the ARIbrain package (see the project
README).  The reference/ECDF steps are pure Python, but ``process_dataset``
shells out to ``compute_tdp.R`` for the ARI clustering step.

Usage
-----
    python examples/run_synthetic.py                 # timestamped dir in the CWD
    python examples/run_synthetic.py --workdir demo  # a directory you choose
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter

import cef

SHAPE = (40, 64, 64)          # (slices, H, W)
TUMOR_LABEL = 2
FIELD_MEAN = 300.0            # mean healthy-tissue intensity
FIELD_STD = 100.0            # spatial variation of the shared anatomy field
NOISE_SD = 8.0              # per-scan acquisition noise

# Test cohort. Each tumour is present at baseline with intensity
# FIELD + `bl_delta`; at follow-up it becomes FIELD + `fu_delta` over a
# (possibly different) radius. The residual therefore reflects the *change*:
#   fu_delta > bl_delta  → progression       fu_radius > bl_radius → growth
#   fu_delta < bl_delta  → response          fu_radius < bl_radius → shrinkage
#   fu_delta = bl_delta  → stable (no significant cluster expected)
TEST_COHORT = [
    # existing lesion, enhancement increasing (progression)
    {"pid": "prog01", "center": (22, 38, 38), "bl_radius": 7, "fu_radius": 7,
     "bl_delta": 180.0, "fu_delta": 480.0},
    # existing lesion, growing AND brightening (progression)
    {"pid": "prog02", "center": (18, 30, 40), "bl_radius": 5, "fu_radius": 8,
     "bl_delta": 180.0, "fu_delta": 430.0},
    # hyperintense lesion fading (response)
    {"pid": "resp01", "center": (20, 28, 30), "bl_radius": 7, "fu_radius": 7,
     "bl_delta": 480.0, "fu_delta": 150.0},
    # hyperintense lesion fading AND shrinking (response)
    {"pid": "resp02", "center": (24, 40, 34), "bl_radius": 8, "fu_radius": 4,
     "bl_delta": 450.0, "fu_delta": 120.0},
    # persistent, unchanged lesion (stable)
    {"pid": "stable01", "center": (22, 34, 36), "bl_radius": 6, "fu_radius": 6,
     "bl_delta": 250.0, "fu_delta": 250.0},
]


def _grids():
    return np.indices(SHAPE)


def _head_mask():
    """A large ellipsoidal 'head' occupying the centre of the volume."""
    zz, yy, xx = _grids()
    cz, cy, cx = (s / 2 for s in SHAPE)
    return (
        ((zz - cz) / (SHAPE[0] * 0.40)) ** 2
        + ((yy - cy) / (SHAPE[1] * 0.40)) ** 2
        + ((xx - cx) / (SHAPE[2] * 0.40)) ** 2
    ) <= 1.0


def _tumor_mask(head, center, radius):
    if radius <= 0:
        return np.zeros(SHAPE, dtype=bool)
    zz, yy, xx = _grids()
    tz, ty, tx = center
    ball = (zz - tz) ** 2 + (yy - ty) ** 2 + (xx - tx) ** 2 <= radius ** 2
    return ball & head


def _smooth_field(rng):
    """A smooth spatial intensity field — the shared 'anatomy' of one patient."""
    raw = rng.normal(0.0, 1.0, SHAPE).astype(np.float32)
    sm = gaussian_filter(raw, sigma=4.0)
    sm = (sm - sm.mean()) / (sm.std() + 1e-8)
    return (FIELD_MEAN + FIELD_STD * sm).astype(np.float32)


def make_case(rng, *, center=None, bl_radius=0, fu_radius=0,
              bl_delta=0.0, fu_delta=0.0, with_tumor=True):
    """Return (baseline_img, followup_img, baseline_seg, followup_seg).

    Baseline and follow-up share the same smooth anatomy field; the follow-up
    additionally gets a global intensity offset (a protocol difference the
    RANSAC step normalises out) and its own noise.  Tumour voxels are raised by
    ``bl_delta`` at baseline and ``fu_delta`` at follow-up.
    """
    head = _head_mask()
    field = _smooth_field(rng)
    offset = float(rng.uniform(-15.0, 15.0))  # follow-up protocol brightness shift

    bl = np.where(head, field, 0.0).astype(np.float32)
    fu = np.where(head, field + offset, 0.0).astype(np.float32)

    bl_tumor = _tumor_mask(head, center, bl_radius) if with_tumor else np.zeros(SHAPE, bool)
    fu_tumor = _tumor_mask(head, center, fu_radius) if with_tumor else np.zeros(SHAPE, bool)
    bl[bl_tumor] += bl_delta
    fu[fu_tumor] += fu_delta

    bl += rng.normal(0.0, NOISE_SD, SHAPE).astype(np.float32)
    fu += rng.normal(0.0, NOISE_SD, SHAPE).astype(np.float32)
    bl[~head] = 0.0
    fu[~head] = 0.0

    bl_seg = np.where(bl_tumor, TUMOR_LABEL, 0).astype(np.uint8)
    fu_seg = np.where(fu_tumor, TUMOR_LABEL, 0).astype(np.uint8)
    return bl, fu, bl_seg, fu_seg


def save_nifti(array, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(array)
    img.SetSpacing((1.0, 1.0, 1.0))  # 1 mm isotropic → 0.001 cm³ / voxel
    sitk.WriteImage(img, str(path))


def write_pair(images_dir, segs_dir, pid, bl_date, fu_date, rng, **case):
    """Generate and write a baseline/follow-up image + segmentation pair."""
    bl_img, fu_img, bl_seg, fu_seg = make_case(rng, **case)
    for date, img, seg in [(bl_date, bl_img, bl_seg), (fu_date, fu_img, fu_seg)]:
        save_nifti(img, Path(images_dir) / f"{pid}_{date}.nii.gz")
        save_nifti(seg, Path(segs_dir) / f"{pid}_{date}.nii.gz")


def report(output_dir):
    """Print a compact per-patient summary of the cohort run."""
    cluster_stats = Path(output_dir) / "cluster_stats"
    summaries = sorted(cluster_stats.glob("*_summary.csv"))
    if not summaries:
        print("[demo] No summaries were produced.")
        return

    print(f"\n[demo] {len(summaries)} summary file(s) in {cluster_stats}\n")
    n_with_clusters = 0
    for csv in summaries:
        df = pd.read_csv(csv)
        name = csv.name.replace("_summary.csv", "")
        if "Size" in df.columns and df["Size"].notna().any():
            n_with_clusters += 1
            cols = [c for c in ["Size", "TDP(lower)", "direction", "mean_residual"]
                    if c in df.columns]
            print(f"● {name}: {len(df)} significant cluster(s)")
            print(df[cols].to_string(index=False))
        else:
            note = df["note"].iloc[0] if "note" in df.columns else "no significant clusters"
            print(f"○ {name}: {note}")
        print()

    print(f"[demo] {n_with_clusters}/{len(summaries)} pair(s) had significant clusters.")

    # Roll the clusters up into per-patient Contrast Enhancement Fractions.
    cef_df = cef.compute_cef_dataset(output_dir)
    print("\n[demo] Contrast Enhancement Fractions (fraction of union tumour volume):\n")
    print(cef_df[["patient_id", "cef_prog", "cef_resp"]]
          .round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None,
                    help="Directory for synthetic data + results "
                         "(default: a timestamped dir created in the current directory)")
    ap.add_argument("--seed", type=int, default=0,
                    help="Random seed for the synthetic data (default: 0)")
    args = ap.parse_args()

    if args.workdir:
        workdir = Path(args.workdir)
    else:
        # Timestamped dir under the CWD (HPC-friendly: avoids /tmp quotas).
        workdir = Path.cwd() / f"cef_synthetic_{datetime.now():%Y%m%d_%H%M%S}"
    workdir.mkdir(parents=True, exist_ok=True)
    workdir = workdir.resolve()
    rng = np.random.default_rng(args.seed)
    print(f"[demo] Working directory: {workdir}")

    # --- 1. Generate the cohort (tumours that change between timepoints) ------
    images_dir = workdir / "images"
    segs_dir   = workdir / "segmentations"
    for p in TEST_COHORT:
        write_pair(images_dir, segs_dir, p["pid"], "20230101", "20230401", rng,
                   center=p["center"], bl_radius=p["bl_radius"], fu_radius=p["fu_radius"],
                   bl_delta=p["bl_delta"], fu_delta=p["fu_delta"])

    scan_pairs_csv = workdir / "scan_pairs.csv"
    cef.make_scan_pairs(images_dir, segs_dir, output_csv=scan_pairs_csv)

    # --- 2. Reference ECDF from the healthy tissue of those same pairs --------
    # The tumour (label 2) is excluded, so the ECDF captures only normal
    # scan-to-scan variation — no separate stable cohort is needed (this mirrors
    # how the ECDF was fit in the paper).
    ecdf_path = workdir / "reference_ecdf.npz"
    cef.build_reference_distribution(
        scan_pairs_csv=scan_pairs_csv,
        output_path=ecdf_path,
        tumor_label=TUMOR_LABEL,   # masks_dir omitted → Otsu foreground
    )

    # --- 3. Run the pipeline on the cohort -----------------------------------
    results_dir = workdir / "results"
    cef.process_dataset(
        scan_pairs_csv=scan_pairs_csv,
        ecdf_path=ecdf_path,
        output_dir=results_dir,
        tumor_label=TUMOR_LABEL,
        tau=0.1,
        tdp_threshold=0.9,
        n_jobs=1,
    )

    # --- 4. Report -----------------------------------------------------------
    report(results_dir)


if __name__ == "__main__":
    main()
