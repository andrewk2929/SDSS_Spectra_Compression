"""
Stage 4: Block-independent compression (per-region SVD, rank varies by block).

Renamed from "tucker_blockwise" after Stage 4 review: what's implemented here
is not Tucker decomposition. Each block is compressed with its own truncated
SVD on that block's (n_stars, block_width) slice alone -- there's no shared
factor matrix or core tensor coupling the blocks together, unlike
tucker_global and tucker_adaptive, which both use real 3-way Tucker
decomposition with shared structure across the block mode. This is 35
independent per-region compressions, not a 3-way decomposition with a
block-varying rank within shared structure. Kept as implemented (it's a
legitimate, defensible design on its own terms) -- just named accurately.

A true block-rank-varying 3-way Tucker (shared structure across blocks, with
per-block rank allocation within that shared structure) would be a harder,
unimplemented extension -- noted as future work, not built here.

Parameter accounting, same scores+components convention as pca_baseline.py
(no separate singular-value term; it's folded into the scores):
  - per block b: r_b * (n_stars + block_width)
  n_params_used = sum over blocks of r_b * (n_stars + block_width)
"""

import numpy as np


def block_independent_compress(tensor: np.ndarray, block_ranks: list):
    """
    tensor: (n_stars, block_width, n_blocks)
    block_ranks: list of length n_blocks, one rank per block
    Returns (reconstructed, n_params_used).
    """
    n_stars, block_width, n_blocks = tensor.shape
    if len(block_ranks) != n_blocks:
        raise ValueError(f"block_ranks has {len(block_ranks)} entries, expected {n_blocks}")

    reconstructed = np.empty_like(tensor)
    n_params_used = 0

    for b in range(n_blocks):
        r = block_ranks[b]
        block_matrix = tensor[:, :, b]
        U, S, Vt = np.linalg.svd(block_matrix, full_matrices=False)
        scores = U[:, :r] * S[:r]
        components = Vt[:r, :]
        reconstructed[:, :, b] = scores @ components
        n_params_used += r * (n_stars + block_width)

    return reconstructed, n_params_used
