"""
Stage 4: Per-subclass adaptive-rank Tucker decomposition.

For each spectral subclass present in `labels`, runs HOSVD on that subclass's
sub-tensor alone and picks, per mode, the minimum rank that retains at least
`energy_threshold` fraction of that mode's singular-value energy. Each
subclass is then Tucker-decomposed independently at its own (generally
different) rank and the reconstructions are reassembled in the original star
order.

Per kickoff decision: SVD-based init throughout (tensorly's tucker() with
init='svd'); HOSVD rank selection itself is also deterministic (plain SVD of
each mode's unfolding), so this whole method is fully deterministic -- no
random seed needed, logged as such.

Parameter accounting: each subclass s with n_s stars and ranks (r1_s, r2_s,
r3_s) costs r1_s*r2_s*r3_s + n_s*r1_s + block_width*r2_s + n_blocks*r3_s
(same formula as global Tucker, applied per subclass). n_params_used_total is
the sum across all subclasses -- this is intentionally allowed to be larger
than a single global-Tucker call at "the same" nominal rank, since paying
more total parameters to give rare subclasses their own factor matrices is
exactly the tradeoff this method exists to test.
"""

import numpy as np
import tensorly as tl
from tensorly.decomposition import tucker

INIT_METHOD = "svd"


def _hosvd_energy_rank(tensor: np.ndarray, mode: int, energy_threshold: float) -> int:
    unfolded = tl.unfold(tensor, mode)
    singular_values = np.linalg.svd(unfolded, compute_uv=False)
    total_energy = np.sum(singular_values ** 2)
    if total_energy == 0:
        return 1
    cumulative = np.cumsum(singular_values ** 2) / total_energy
    rank = int(np.searchsorted(cumulative, energy_threshold) + 1)
    # cap at the TRUE number of singular values (min of both unfolding
    # dims), not just this mode's own dimension. QA Issue 19: for a tiny
    # subclass, unfolded.shape[0] (this mode's dimension) can exceed
    # unfolded.shape[1] (the other two modes' product), so capping at
    # shape[0] alone doesn't clamp to the true max rank. Empirically
    # confirmed (QA_STATUS.md) this never changed the selected rank for any
    # real subclass at any threshold ever used in this project -- fixed for
    # correctness, re-verified below to reproduce identical results.
    return min(rank, unfolded.shape[0], unfolded.shape[1])


def adaptive_tucker_compress(tensor: np.ndarray, labels: np.ndarray, energy_threshold: float):
    """
    tensor: (n_stars, block_width, n_blocks)
    labels: (n_stars,) subclass label per star
    Returns (reconstructed, n_params_used_total).
    """
    n_stars = tensor.shape[0]
    reconstructed = np.empty_like(tensor)
    n_params_used_total = 0

    for subclass in np.unique(labels):
        idx = np.flatnonzero(labels == subclass)
        sub_tensor = tensor[idx]

        ranks = tuple(_hosvd_energy_rank(sub_tensor, mode, energy_threshold) for mode in range(3))
        core, factors = tucker(sub_tensor, rank=list(ranks), init=INIT_METHOD)
        recon_sub = tl.tucker_to_tensor((core, factors))
        reconstructed[idx] = recon_sub

        r1, r2, r3 = ranks
        n_s, block_width, n_blocks = sub_tensor.shape
        n_params_used_total += (r1 * r2 * r3) + (n_s * r1) + (block_width * r2) + (n_blocks * r3)

    return reconstructed, n_params_used_total
