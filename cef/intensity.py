"""
RANSAC-based intensity normalisation between two registered scans.

The follow-up scan is predicted from the baseline using a RANSAC linear model
fitted on healthy (non-tumour) tissue voxels.  Residuals represent intensity
change uncorrelated with global signal drift.
"""

import numpy as np
from sklearn.linear_model import RANSACRegressor, LinearRegression


def fit_ransac_model(
    baseline: np.ndarray,
    followup: np.ndarray,
    mask: np.ndarray,
    max_trials: int = 100,
) -> RANSACRegressor:
    """
    Fit a RANSAC linear model on healthy-tissue voxels.

    Parameters
    ----------
    baseline, followup:
        3-D arrays of equal shape (registered scan pair).
    mask:
        Boolean array selecting the healthy-tissue voxels to fit on
        (tumour region excluded).
    max_trials:
        Maximum RANSAC iterations.

    Returns
    -------
    Fitted ``RANSACRegressor``.
    """
    bl = baseline[mask].reshape(-1, 1)
    fu = followup[mask].reshape(-1, 1)

    initial_fit = LinearRegression().fit(bl, fu)
    residuals = np.abs(fu - initial_fit.predict(bl))
    q1, q3 = np.percentile(residuals, [25, 75])
    threshold = max(q3 + 1.5 * (q3 - q1), 1e-6)

    ransac = RANSACRegressor(
        min_samples=max(int(0.1 * len(bl)), 2),
        residual_threshold=float(threshold),
        max_trials=max_trials,
        random_state=42,
    )
    ransac.fit(bl, fu)
    return ransac


def predict_image(model: RANSACRegressor, baseline: np.ndarray) -> np.ndarray:
    """
    Apply a fitted RANSAC model to the full baseline volume.

    Returns an array of the same shape as *baseline* with predicted follow-up
    intensities.
    """
    flat = baseline.flatten().reshape(-1, 1)
    return model.predict(flat).reshape(baseline.shape)
