"""
Empirical p-value computation from a pre-built ECDF.

The ECDF is stored as a ``.npz`` file with keys ``x_bins`` and ``y_bins``
produced by :func:`cef.reference.build_reference_distribution`.
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d


def load_ecdf(npz_path: str | Path):
    """Load ECDF bins from a ``.npz`` file. Returns ``(x_bins, y_bins)``."""
    data = np.load(npz_path)
    return data["x_bins"], data["y_bins"]


def compute_pvalues(
    residuals: np.ndarray,
    x_bins: np.ndarray,
    y_bins: np.ndarray,
    mode: str = "two-sided",
) -> np.ndarray:
    """
    Compute empirical p-values from residuals and a reference ECDF.

    Parameters
    ----------
    residuals:
        3-D array of voxel-wise intensity residuals (follow-up minus predicted).
    x_bins, y_bins:
        ECDF arrays from :func:`load_ecdf`.
    mode:
        ``"two-sided"``  – detects both progression and response.
        ``"progression"`` – one-sided; small p where residual > 0.
        ``"response"``    – one-sided; small p where residual < 0.

    Returns
    -------
    Float32 array of the same shape as *residuals*.
    """
    ecdf = interp1d(x_bins, y_bins, bounds_error=False, fill_value=(0.0, 1.0))
    cdf_vals = ecdf(residuals).astype(np.float32)

    if mode == "two-sided":
        return (2.0 * np.minimum(cdf_vals, 1.0 - cdf_vals)).astype(np.float32)
    elif mode == "progression":
        return (1.0 - cdf_vals).astype(np.float32)
    elif mode == "response":
        return cdf_vals
    else:
        raise ValueError(f"mode must be 'two-sided', 'progression', or 'response'; got {mode!r}")
