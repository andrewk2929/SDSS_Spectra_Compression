"""
Stage 4: PCA baseline.

Standard PCA/SVD on the flattened (n_stars, n_wavelength) matrix -- this
method ignores the Stage 3 block structure entirely, by spec design, since
it's the "no spectral-region structure" baseline the Tucker variants are
compared against.

Parameter accounting (verified by hand, see Stage 4 checkpoint):
  - mean vector: n_wavelength
  - components (Vt, top-k right singular vectors): k * n_wavelength
  - scores (U*S, the per-star coefficients): n_stars * k
  n_params_used = n_wavelength + k * n_wavelength + n_stars * k
"""

import numpy as np


def pca_compress(data: np.ndarray, rank: int):
    """
    data: (n_stars, n_wavelength)
    rank: number of principal components (k)
    Returns (reconstructed, n_params_used).
    """
    n_stars, n_wavelength = data.shape
    mean = data.mean(axis=0)
    centered = data - mean

    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    k = rank
    U_k, S_k, Vt_k = U[:, :k], S[:k], Vt[:k, :]

    scores = U_k * S_k  # (n_stars, k)
    reconstructed = mean + scores @ Vt_k

    n_params_used = n_wavelength + k * n_wavelength + n_stars * k
    return reconstructed, n_params_used
