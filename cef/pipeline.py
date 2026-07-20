"""
End-to-end CEF pipeline: per-patient processing and full-cohort orchestration.

``process_dataset`` runs in two stages per batch:

  1. **Python preprocessing** (parallel) — RANSAC normalisation, p-value
     computation, and saving of intermediate NIfTIs.  Each pair is
     independent so this scales linearly with ``n_jobs``.

  2. **ARI clustering** (one R call per batch) — all pairs in the batch are
     passed to ``compute_tdp.R`` in a single CSV, avoiding per-patient R
     startup overhead.  Intermediates are cleaned up after each batch,
     bounding temporary disk usage to roughly ``batch_size × file_size_per_pair``.
"""

import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from tqdm import tqdm

from ._io import load_nifti, save_nifti
from .intensity import fit_ransac_model, predict_image
from .masking import load_foreground
from .pvalues import compute_pvalues, load_ecdf


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _r_script_path() -> Path:
    return Path(__file__).parent / "r" / "compute_tdp.R"


def _dates_from_paths(baseline_path: str, followup_path: str) -> tuple[str, str]:
    def _extract(p):
        stem = Path(p).name.replace(".nii.gz", "").replace(".nii", "")
        m = re.findall(r"\d{8}", stem)
        return m[-1] if m else "unknown"
    return _extract(baseline_path), _extract(followup_path)


def _run_r(
    csv_path: str,
    output_dir: str,
    r_script: str,
    tdp_threshold: float,
    tau: float,
    connectivity: int,
    tumor_label: int,
    save_tdp: bool,
) -> None:
    cmd = [
        "Rscript", r_script,
        csv_path, output_dir,
        "--tdp_threshold", str(tdp_threshold),
        "--tau",           str(tau),
        "--connectivity",  str(connectivity),
        "--tumor_label",   str(tumor_label),
    ]
    if not save_tdp:
        cmd.append("--no-save-tdp")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(
            f"R script failed (exit {result.returncode}).\n"
            f"Command: {' '.join(cmd)}"
        )


def _prepare_patient(args: dict) -> dict | None:
    """
    Python-only preprocessing for one scan pair.

    Loads images, fits RANSAC, computes p-values, and saves intermediate
    NIfTIs.  Returns a manifest-row dict for the R step, or *None* if the
    pair is skipped.

    Accepts a single dict so the function is picklable by ProcessPoolExecutor.
    """
    patient_id        = args["patient_id"]
    baseline_path     = args["baseline_path"]
    followup_path     = args["followup_path"]
    baseline_seg_path = args["baseline_seg_path"]
    followup_seg_path = args["followup_seg_path"]
    ecdf_path         = args["ecdf_path"]
    output_dir        = Path(args["output_dir"])
    masks_dir         = Path(args["masks_dir"]) if args.get("masks_dir") else None
    tumor_label       = args["tumor_label"]
    pval_mode         = args["pval_mode"]
    cleanup           = args["cleanup"]
    overwrite         = args.get("overwrite", False)

    bl_date, fu_date = _dates_from_paths(baseline_path, followup_path)
    base_name = f"{patient_id}_{bl_date}_{fu_date}"

    summary_csv = output_dir / "cluster_stats" / f"{base_name}_summary.csv"
    if summary_csv.exists() and not overwrite:
        return None

    residuals_dir = output_dir / ("temp_residuals" if cleanup else "residuals")
    pvals_dir     = output_dir / ("temp_pvalues"   if cleanup else "pvalues")
    masks_out_dir = output_dir / "temp_foreground_masks"
    for d in (residuals_dir, pvals_dir, masks_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    residual_path = residuals_dir / f"{base_name}_residuals.nii.gz"
    pval_path     = pvals_dir     / f"{base_name}_pvalues.nii.gz"
    mask_path     = masks_out_dir / f"{base_name}_foreground.nii.gz"

    bl, bl_sitk = load_nifti(baseline_path)
    fu, _       = load_nifti(followup_path)
    bl_seg, _   = load_nifti(baseline_seg_path)
    fu_seg, _   = load_nifti(followup_seg_path)

    # All arrays must share the same spatial grid (registered inputs assumed).
    shapes = {
        "baseline":      bl.shape,
        "followup":      fu.shape,
        "baseline_seg":  bl_seg.shape,
        "followup_seg":  fu_seg.shape,
    }
    if len(set(shapes.values())) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in shapes.items())
        print(f"[cef] Skipping {patient_id}: shape mismatch ({detail}).")
        return None

    # Both images are in the baseline (fixed) space after registration,
    # so only the baseline foreground mask is valid.
    foreground = load_foreground(masks_dir, baseline_path, bl)

    # If the loaded mask has a different shape (mask not in baseline space),
    # fall back to Otsu rather than crashing.
    if foreground.shape != bl.shape:
        print(f"[cef] Foreground mask shape {foreground.shape} != image shape "
              f"{bl.shape} for {patient_id}; falling back to Otsu.")
        from .masking import create_foreground_mask
        foreground = create_foreground_mask(bl)

    healthy    = foreground & (bl_seg != tumor_label) & (fu_seg != tumor_label)

    if healthy.sum() == 0:
        print(f"[cef] Skipping {patient_id}: empty healthy-tissue mask.")
        return None

    model     = fit_ransac_model(bl, fu, healthy)
    predicted = predict_image(model, bl)
    residuals = (fu - predicted).astype(np.float32)
    residuals[~foreground] = 0

    x_bins, y_bins = load_ecdf(ecdf_path)
    pvals = compute_pvalues(residuals, x_bins, y_bins, mode=pval_mode)

    save_nifti(residuals,                   residual_path, reference_img=bl_sitk)
    save_nifti(pvals,                       pval_path,     reference_img=bl_sitk)
    save_nifti(foreground.astype(np.uint8), mask_path,     reference_img=bl_sitk)

    return {
        "patient_id":           patient_id,
        "baseline_date":        bl_date,
        "followup_date":        fu_date,
        "baseline_path":        baseline_path,
        "followup_path":        followup_path,
        "baseline_seg_path":    baseline_seg_path,
        "followup_seg_path":    followup_seg_path,
        "pvalue_path":          str(pval_path),
        "residual_path":        str(residual_path),
        "foreground_mask_path": str(mask_path),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_patient(
    patient_id: str,
    baseline_path: str,
    followup_path: str,
    baseline_seg_path: str,
    followup_seg_path: str,
    ecdf_path: str | Path,
    output_dir: str | Path,
    r_script: str | Path | None = None,
    masks_dir: str | Path | None = None,
    tdp_threshold: float = 0.9,
    tau: float = 0.1,
    connectivity: int = 26,
    tumor_label: int = 2,
    pval_mode: str = "two-sided",
    save_tdp: bool = True,
    cleanup: bool = True,
    overwrite: bool = False,
) -> Path | None:
    """
    Run the full CEF pipeline for a single scan pair.

    Parameters
    ----------
    patient_id:
        Identifier string used for output filenames.
    baseline_path, followup_path:
        Paths to registered contrast-enhanced MRI scans (NIfTI).
    baseline_seg_path, followup_seg_path:
        Paths to tumour segmentation masks.
    ecdf_path:
        Path to the reference ECDF ``.npz`` produced by
        :func:`cef.build_reference_distribution`.
    output_dir:
        Root directory for all outputs.
    r_script:
        Path to ``compute_tdp.R``.  Defaults to the bundled script.
    masks_dir:
        Optional directory of pre-computed foreground masks.  Files must
        follow the ``{patient_id}_{YYYYMMDD}.nii.gz`` naming convention.
        Falls back to Otsu thresholding when a file is not found.
    tdp_threshold:
        Minimum TDP lower bound for a cluster to be reported (default 0.9).
    tau:
        Cluster-forming significance level for ARI (``ARIBrainCluster``)
        (default 0.1).
    connectivity:
        Voxel connectivity: 6, 18, or 26 (default 26).
    tumor_label:
        Segmentation label for the tumour (default 2).
    pval_mode:
        ``"two-sided"``, ``"progression"``, or ``"response"``.
    save_tdp:
        Whether to write the TDP map NIfTI to disk.
    cleanup:
        Delete intermediate NIfTIs after the R step completes.
    overwrite:
        Reprocess pairs that already have a summary CSV (default False).

    Returns
    -------
    Path to the summary CSV, or *None* if the pair was skipped.
    """
    output_dir = Path(output_dir)
    r_script   = Path(r_script) if r_script else _r_script_path()

    manifest_row = _prepare_patient({
        "patient_id":        patient_id,
        "baseline_path":     baseline_path,
        "followup_path":     followup_path,
        "baseline_seg_path": baseline_seg_path,
        "followup_seg_path": followup_seg_path,
        "ecdf_path":         str(ecdf_path),
        "output_dir":        str(output_dir),
        "masks_dir":         str(masks_dir) if masks_dir else None,
        "tumor_label":       tumor_label,
        "pval_mode":         pval_mode,
        "cleanup":           cleanup,
        "overwrite":         overwrite,
    })

    if manifest_row is None:
        return None

    scan_csv = output_dir / f"_scan_{uuid4().hex}.csv"
    pd.DataFrame([manifest_row]).to_csv(scan_csv, index=False)

    _run_r(
        csv_path=str(scan_csv),
        output_dir=str(output_dir),
        r_script=str(r_script),
        tdp_threshold=tdp_threshold,
        tau=tau,
        connectivity=connectivity,
        tumor_label=tumor_label,
        save_tdp=save_tdp,
    )

    bl_date, fu_date = manifest_row["baseline_date"], manifest_row["followup_date"]
    summary_csv = output_dir / "cluster_stats" / f"{patient_id}_{bl_date}_{fu_date}_summary.csv"

    if not summary_csv.exists():
        raise RuntimeError(f"[cef] R did not produce a summary for {patient_id}.")

    if cleanup:
        for key in ("residual_path", "pvalue_path", "foreground_mask_path"):
            Path(manifest_row[key]).unlink(missing_ok=True)
        scan_csv.unlink(missing_ok=True)

    return summary_csv


def _run_batch(
    job_args: list[dict],
    output_dir: Path,
    r_script: Path,
    workers: int,
    tdp_threshold: float,
    tau: float,
    connectivity: int,
    tumor_label: int,
    save_tdp: bool,
    cleanup: bool,
    batch_label: str = "",
) -> tuple[int, int, int]:
    """Process one batch: parallel Python → single R call → cleanup.

    Returns (n_ok, n_skip, n_err) for this batch.
    """
    manifest_rows = []
    n_ok = n_skip = n_err = 0
    desc = f"Preprocessing {batch_label}".strip()

    if workers == 1:
        for args in tqdm(job_args, desc=desc, leave=False):
            try:
                result = _prepare_patient(args)
                if result is None:
                    n_skip += 1
                else:
                    manifest_rows.append(result)
            except Exception as exc:
                print(f"[cef] Error for {args['patient_id']}: {exc}")
                n_err += 1
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_prepare_patient, args): args["patient_id"]
                       for args in job_args}
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=desc, leave=False):
                pid = futures[future]
                try:
                    result = future.result()
                    if result is None:
                        n_skip += 1
                    else:
                        manifest_rows.append(result)
                except Exception as exc:
                    print(f"[cef] Error for {pid}: {exc}")
                    n_err += 1

    if manifest_rows:
        manifest_csv = output_dir / f"_manifest_{uuid4().hex}.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)

        print(f"[cef] {batch_label} Running R on {len(manifest_rows)} pair(s)...")
        r_ok = True
        try:
            _run_r(
                csv_path=str(manifest_csv),
                output_dir=str(output_dir),
                r_script=str(r_script),
                tdp_threshold=tdp_threshold,
                tau=tau,
                connectivity=connectivity,
                tumor_label=tumor_label,
                save_tdp=save_tdp,
            )
        except RuntimeError as exc:
            r_ok = False
            if "exit -9" in str(exc):
                print(f"[cef] {batch_label} R was killed by the OOM killer (exit -9). "
                      f"Pairs without a summary CSV will be retried on next run.")
            else:
                print(f"[cef] {batch_label} R failed: {exc}")
        finally:
            if cleanup:
                for row in manifest_rows:
                    for key in ("residual_path", "pvalue_path", "foreground_mask_path"):
                        Path(row[key]).unlink(missing_ok=True)
                manifest_csv.unlink(missing_ok=True)

        if not r_ok:
            # Count per-pair outcomes based on which summaries were written
            # before R was killed; the rest will be retried on next run.
            for row in manifest_rows:
                summary = (output_dir / "cluster_stats" /
                           f"{row['patient_id']}_{row['baseline_date']}_"
                           f"{row['followup_date']}_summary.csv")
                if summary.exists():
                    n_ok += 1
                else:
                    n_err += 1
            return n_ok, n_skip, n_err

    return len(manifest_rows), n_skip, n_err


def process_dataset(
    scan_pairs_csv: str | Path,
    ecdf_path: str | Path,
    output_dir: str | Path,
    r_script: str | Path | None = None,
    masks_dir: str | Path | None = None,
    tdp_threshold: float = 0.9,
    tau: float = 0.1,
    connectivity: int = 26,
    tumor_label: int = 2,
    pval_mode: str = "two-sided",
    save_tdp: bool = True,
    cleanup: bool = True,
    n_jobs: int = 1,
    batch_size: int = 50,
    overwrite: bool = False,
) -> None:
    """
    Run the CEF pipeline for every row in a scan-pairs CSV.

    Parameters
    ----------
    n_jobs:
        Number of parallel workers for Python preprocessing.
        ``1`` (default) runs sequentially.  ``-1`` uses all CPUs.
    batch_size:
        Number of pairs per R call (default 50).  Smaller values reduce
        peak temporary disk usage; larger values reduce R startup overhead.
    overwrite:
        If *False* (default), pairs that already have a summary CSV are
        skipped.  Set to *True* to reprocess everything from scratch.

    All other parameters mirror :func:`process_patient`.
    """
    scan_pairs = pd.read_csv(scan_pairs_csv)
    required = {
        "patient_id", "baseline_path", "followup_path",
        "baseline_seg_path", "followup_seg_path",
    }
    missing = required - set(scan_pairs.columns)
    if missing:
        raise ValueError(f"scan_pairs_csv is missing columns: {sorted(missing)}")

    output_dir = Path(output_dir)
    r_script   = Path(r_script) if r_script else _r_script_path()
    workers    = os.cpu_count() if n_jobs == -1 else n_jobs

    all_args = [
        {
            "patient_id":        str(row["patient_id"]),
            "baseline_path":     row["baseline_path"],
            "followup_path":     row["followup_path"],
            "baseline_seg_path": row["baseline_seg_path"],
            "followup_seg_path": row["followup_seg_path"],
            "ecdf_path":         str(ecdf_path),
            "output_dir":        str(output_dir),
            "masks_dir":         str(masks_dir) if masks_dir else None,
            "tumor_label":       tumor_label,
            "pval_mode":         pval_mode,
            "cleanup":           cleanup,
            "overwrite":         overwrite,
        }
        for _, row in scan_pairs.iterrows()
    ]

    batches    = [all_args[i:i + batch_size] for i in range(0, len(all_args), batch_size)]
    n_batches  = len(batches)
    n_ok = n_skip = n_err = 0

    for batch_idx, batch in enumerate(tqdm(batches, desc="Batches"), start=1):
        ok, skip, err = _run_batch(
            job_args=batch,
            output_dir=output_dir,
            r_script=r_script,
            workers=workers,
            tdp_threshold=tdp_threshold,
            tau=tau,
            connectivity=connectivity,
            tumor_label=tumor_label,
            save_tdp=save_tdp,
            cleanup=cleanup,
            batch_label=f"[batch {batch_idx}/{n_batches}]",
        )
        n_ok += ok; n_skip += skip; n_err += err

    print(f"\n[cef] Done — ok: {n_ok}  skipped: {n_skip}  errors: {n_err}")

    # Roll the per-pair cluster summaries up into Contrast Enhancement Fractions.
    # Non-fatal: the per-pair results are already on disk if this step fails.
    try:
        from .quantify import compute_cef_dataset
        compute_cef_dataset(output_dir, output_csv=output_dir / "cef_summary.csv")
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[cef] Warning: could not write CEF summary: {exc}")
