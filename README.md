# cef — Contrast Enhancement Fraction for Tumour Response Assessment

`cef` detects and quantifies spatially heterogeneous tumour response in
longitudinal contrast-enhanced MRI by applying All-Resolution Inference (ARI)
to voxel-wise intensity residuals.

> ⚠️ **For research purposes only — not for clinical use.** 

The method has three stages:

1. **Reference distribution** — fit a population-level ECDF of intensity
   residuals in healthy tissue (foreground minus the tumour segmentation),
   pooled across scan pairs, or re-use an existing one.
2. **Per-pair p-values** — normalise each scan pair with a RANSAC linear model,
   then convert residuals to empirical p-values using the reference ECDF.
3. **ARI clustering** — identify clusters with a guaranteed
   True Discovery Proportion (TDP) lower bound; summarise as the
   *Contrast Enhancement Fraction* (CEF).

## Requirements

- Python ≥ 3.11
- R ≥ 4.3
- Registered scan pairs (see below)

## Installation

**1. Create the conda environment**

```bash
conda env create -f environment.yml
conda activate cef
```

**2. Install ARIbrain**

```r
Rscript -e 'install.packages("remotes", repos="https://cloud.r-project.org"); remotes::install_github("wdweeda/ARIbrain")'
```

## Try it on synthetic data

Once the environment (including ARIbrain) is set up, you can test the whole
pipeline end-to-end on generated data — no real scans required:

```bash
python examples/run_synthetic.py
```

This generates a small synthetic cohort (progression, response, and stable cases),
builds a reference ECDF from the healthy tissue of those same pairs, runs them
through the pipeline, and prints the per-patient cluster summaries. Output is
written to a timestamped directory created in the current working directory. See
[`examples/README.md`](examples/README.md) for details.

## Data preparation

### Scan-pairs manifest

All pipeline functions take a `scan_pairs.csv` as input.  You can either
generate it automatically from a directory of NIfTI files, or create it
manually if your data is organised differently.

#### Option A — Generate automatically

Name your files **`{patient_id}_{YYYYMMDD}.nii.gz`** and use the same stem
in both the images and segmentations directories:

```
data/
├── images/
│   ├── patient01_20230101.nii.gz
│   ├── patient01_20230301.nii.gz
│   └── patient02_20230115.nii.gz
└── segmentations/
    ├── patient01_20230101.nii.gz
    ├── patient01_20230301.nii.gz
    └── patient02_20230115.nii.gz
```

- `patient_id` may contain letters, numbers, and hyphens — no underscores
  (the last underscore before the 8-digit date is the delimiter).
- Dates must be `YYYYMMDD`.
- Images and masks must already be **co-registered**.

```python
import cef

cef.make_scan_pairs(
    images_dir="data/images",
    segmentations_dir="data/segmentations",
    output_csv="scan_pairs.csv",
)
```

Pairs are created from consecutive timepoints per patient, sorted by date.

#### Option B — Create manually

If your data is organised differently, create the CSV yourself.  The required
columns are:

| Column | Description |
|---|---|
| `patient_id` | Patient identifier string |
| `baseline_date` | Baseline scan date (`YYYYMMDD`) |
| `followup_date` | Follow-up scan date (`YYYYMMDD`) |
| `baseline_path` | Absolute path to the baseline contrast-enhanced MRI (NIfTI) |
| `followup_path` | Absolute path to the follow-up contrast-enhanced MRI (NIfTI) |
| `baseline_seg_path` | Absolute path to the baseline tumour segmentation mask (NIfTI) |
| `followup_seg_path` | Absolute path to the follow-up tumour segmentation mask (NIfTI) |

## Usage

### Step 1 — Build the reference distribution

The reference ECDF captures the null distribution of intensity residuals in
**healthy tissue** — every foreground voxel except the tumour.  Tumour voxels
(`tumor_label`) and background are excluded, so the residuals reflect only
normal scan-to-scan variation.

Because the tumour is excluded, the pairs used here do **not** need to be
treatment-stable: in the paper the ECDF was fit on the healthy tissue of the
study cohort's own scan pairs.  A dedicated cohort of stable pairs (no active
treatment response) can be used instead, but is not required.  The same
`scan_pairs.csv` format is used.

```python
cef.build_reference_distribution(
    scan_pairs_csv="reference_pairs.csv",
    output_path="reference_ecdf.npz",
    tumor_label=2,
    masks_dir="data/masks",  # optional; uses Otsu thresholding if omitted
)
```

### Step 2 — Run the pipeline

#### Command line

```bash
# Default run:
python run.py

# With pre-computed foreground masks:
python run.py --masks-dir /path/to/masks

# Different cohort:
python run.py --scan-pairs data/scan_pairs/sts.csv \
              --ecdf data/ecdfs/sts-ecdf.npz \
              --output data/results/sts \
              --masks-dir /path/to/masks

# Tune ARI parameters:
python run.py --tdp-threshold 0.8 --tau 0.2 --connectivity 18

# Dry run — check paths without processing:
python run.py --dry-run
```

Failed or unprocessed pairs are retried automatically on re-run (existing
summaries are skipped).  Use `--overwrite` to reprocess everything from scratch.

#### Python API — single pair

```python
cef.process_patient(
    patient_id="patient01",
    baseline_path="data/images/patient01_20230101.nii.gz",
    followup_path="data/images/patient01_20230301.nii.gz",
    baseline_seg_path="data/segmentations/patient01_20230101.nii.gz",
    followup_seg_path="data/segmentations/patient01_20230301.nii.gz",
    ecdf_path="reference_ecdf.npz",
    output_dir="results/patient01",
    masks_dir="data/masks",  # optional; uses Otsu thresholding if omitted
)
```

#### Python API — full cohort

```python
cef.process_dataset(
    scan_pairs_csv="scan_pairs.csv",
    ecdf_path="reference_ecdf.npz",
    output_dir="results",
    masks_dir="data/masks",  # optional; uses Otsu thresholding if omitted
)
```

### Output

For each scan pair the pipeline writes a summary CSV to
`{output_dir}/cluster_stats/{patient_id}_{bl_date}_{fu_date}_summary.csv`
containing one row per significant ARI cluster with columns:

| Column | Description |
|---|---|
| `Size` | Cluster size in voxels |
| `TDP(lower)` | TDP lower bound (≥ `tdp_threshold`) |
| `direction` | `"progression"` or `"response"` |
| `mean_residual` | Mean intensity residual in the cluster |
| `baseline_tumor_volume` | Baseline tumour volume in voxels |
| `followup_tumor_volume` | Follow-up tumour volume in voxels |
| `union_vol` | Union volume of both masks in voxels |
| `baseline_cm3` | Baseline tumour volume in cm³ |
| `followup_cm3` | Follow-up tumour volume in cm³ |
| `union_cm3` | Union volume in cm³ |

Optionally, a TDP map NIfTI is saved to `{output_dir}/tdp_maps/`.

### Contrast Enhancement Fraction

`process_dataset` then rolls the per-cluster summaries up into the **Contrast
Enhancement Fraction** and writes `{output_dir}/cef_summary.csv` (one row per
scan pair):

```
CEF_prog = Σ (Size · TDP)  over progression clusters  / union tumour volume
CEF_resp = Σ (Size · TDP)  over response    clusters  / union tumour volume
```

`Size · TDP` is a cluster's guaranteed volume of truly changing voxels, and the
union tumour volume is the spatial union of the baseline and follow-up masks.
`cef_prog` and `cef_resp` are bounded in [0, 1].

You can also compute these directly from summary CSVs:

```python
import cef

cef.compute_cef("results/cluster_stats/patient01_20230101_20230301_summary.csv")
cef.compute_cef_dataset("results", output_csv="results/cef_summary.csv")
```

## Key parameters

| Parameter | Default | Description |
|---|---|---|
| `tdp_threshold` | `0.9` | Minimum TDP lower bound (γ) for a cluster to be reported |
| `tau` | `0.1` | Cluster-forming significance level (τ) for ARI (`ARIBrainCluster`) |
| `connectivity` | `26` | Voxel connectivity for clustering: 6, 18, or 26 |
| `pval_mode` | `"two-sided"` | `"two-sided"`, `"progression"`, or `"response"` |
| `tumor_label` | `2` | Segmentation label for the tumour |
| `masks_dir` | `None` | Directory of pre-computed foreground masks; falls back to Otsu if not set |
