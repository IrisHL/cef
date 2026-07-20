"""
Foreground masking via adaptive Otsu thresholding.

Used when no pre-computed foreground masks are available.  For each 2-D slice
a Gaussian-smoothed Otsu threshold separates foreground from background; the
largest connected component per slice is kept after hole-filling.

If you already have foreground/body/head masks, pass their directory as
``masks_dir`` to :func:`cef.pipeline.process_patient` instead.
"""

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    gaussian_filter,
    label,
)
from skimage.filters import threshold_otsu

from ._io import load_nifti


def load_foreground(
    masks_dir,
    img_path: str,
    img_data,
):
    """
    Return a foreground mask for one scan.

    Loads from *masks_dir* if a matching file is found there; falls back to
    :func:`create_foreground_mask` (Otsu) otherwise.

    Matching strategy (in order):
    1. Exact filename match (``{masks_dir}/{img_filename}``).
    2. Stem-prefix glob: the image stem (without ``.nii.gz``) is used as a
       prefix pattern — useful when mask filenames share a
       ``{patient_id}_{YYYYMMDD}`` prefix with the image but differ in suffix.
    """
    if masks_dir is not None:
        from pathlib import Path
        masks_dir = Path(masks_dir)
        img_name  = Path(img_path).name

        # 1. Exact match
        candidate = masks_dir / img_name
        if candidate.exists():
            data, _ = load_nifti(candidate)
            return data > 0

        # 2. Prefix glob: use only the {patient_id}_{YYYYMMDD} prefix so that
        #    image suffixes like _T1C do not prevent a match.
        import re
        stem = img_name
        for ext in (".nii.gz", ".nii"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        m = re.search(r"^(.*_\d{8})", stem)
        prefix = m.group(1) if m else stem
        matches = sorted(masks_dir.glob(f"{prefix}*.nii.gz")) + \
                  sorted(masks_dir.glob(f"{prefix}*.nii"))
        if matches:
            data, _ = load_nifti(matches[0])
            return data > 0

        print(f"[cef] Mask not found for {img_name}; using Otsu.")
    return create_foreground_mask(img_data)


def create_foreground_mask(
    image_data: np.ndarray,
    base_sigma: float = 1.5,
    sigma_scale: float = 0.02,
    min_component_fraction: float = 0.001,
    max_component_fraction: float = 0.6,
) -> np.ndarray:
    """
    Create a foreground mask from a 3-D MRI volume using Otsu thresholding.

    Parameters
    ----------
    image_data:
        3-D array (slices × H × W).
    base_sigma:
        Base Gaussian smoothing sigma applied before thresholding.
    sigma_scale:
        Adaptive sigma increment per unit of slice variance.
    min_component_fraction, max_component_fraction:
        Size bounds for accepted connected components as a fraction of slice
        area.  Components outside this range are discarded.

    Returns
    -------
    Boolean 3-D mask of the same shape as *image_data*.
    """
    vmin, vmax = image_data.min(), image_data.max()
    if vmax - vmin < 1e-9:
        return np.zeros_like(image_data, dtype=bool)
    norm = (image_data - vmin) / (vmax - vmin)

    output = np.zeros_like(norm, dtype=bool)
    slice_area = norm.shape[1] * norm.shape[2]
    min_size = max(int(min_component_fraction * slice_area), 1)
    max_size = int(max_component_fraction * slice_area)

    for i in range(norm.shape[0]):
        sl = norm[i]
        if sl.max() < 0.1 or sl.mean() < 0.02:
            continue

        smoothed = gaussian_filter(sl, sigma=base_sigma + sigma_scale * np.var(sl))
        try:
            # 0.8× relaxes the threshold slightly to avoid clipping tissue at
            # low-contrast boundaries (e.g. brain edges near skull).
            tissue = smoothed > threshold_otsu(smoothed) * 0.8
        except ValueError:
            continue

        cleaned = binary_fill_holes(tissue)
        cleaned = binary_dilation(cleaned, iterations=1)
        cleaned = binary_erosion(cleaned, iterations=1)

        labeled, n = label(cleaned)
        if n == 0:
            continue

        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0

        valid = [
            lbl for lbl in np.argsort(sizes)[::-1]
            if min_size <= sizes[lbl] <= max_size
        ]
        if not valid:
            continue

        final = np.logical_or.reduce([labeled == lbl for lbl in valid[:3]])
        if final.sum() > min_size:
            output[i] = final

    return output
