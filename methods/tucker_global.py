"""
Stage 4: Global fixed-rank Tucker decomposition.

Operates on the full Stage 3 tensor (n_stars, block_width, n_blocks) with one
rank per mode, shared across every star and every block.

Per kickoff decision: SVD-based (deterministic) init is used for every Tucker
decomposition project-wide unless there's a specific reason not to; tensorly's
tucker() defaults to init='svd' but it's passed explicitly here so it's never
silently dependent on a library default.

Parameter accounting (verified by hand, see Stage 4 checkpoint):
  - core tensor: r1 * r2 * r3
  - factor matrices: n_stars*r1 + block_width*r2 + n_blocks*r3
  n_params_used = r1*r2*r3 + n_stars*r1 + block_width*r2 + n_blocks*r3
"""

import tensorly as tl
from tensorly.decomposition import tucker

INIT_METHOD = "svd"


def tucker_compress(tensor, ranks: tuple):
    """
    tensor: (n_stars, block_width, n_blocks)
    ranks: (r1, r2, r3) -- one rank per mode
    Returns (reconstructed, n_params_used).
    """
    core, factors = tucker(tensor, rank=list(ranks), init=INIT_METHOD)
    reconstructed = tl.tucker_to_tensor((core, factors))

    r1, r2, r3 = ranks
    n_stars, block_width, n_blocks = tensor.shape
    n_params_used = (r1 * r2 * r3) + (n_stars * r1) + (block_width * r2) + (n_blocks * r3)
    return reconstructed, n_params_used
