"""
Stage 4 checkpoint: run each compression method once on a ~100-star subset
at one arbitrary rank/budget. Confirms shapes, finite/reasonable error, and
n_params_used. Every run is logged to results/sweep_results.csv per
performance-tracking-spec.md. Does NOT persist reconstructed arrays to disk
(disk-budget rule from the Stage 4 kickoff notes) -- only metrics are kept.
"""

import time
from pathlib import Path

import numpy as np

from common import RunRecord, compute_metrics, log_run, now_iso, clear_previous_run, SWEEP_RESULTS_PATH
from pca_baseline import pca_compress
from tucker_global import tucker_compress
from tucker_adaptive import adaptive_tucker_compress
from block_independent import block_independent_compress

DATA_DIR = Path(__file__).parent.parent / "data"
TENSOR_DIR = Path(__file__).parent.parent / "tensor"

N_SUBSET = 100
SEED = 0

# Provenance tag -- see methods/common.py::clear_previous_run, QA Issue 2.
DATASET_VERSION = "checkpoint_100subset"


def load_subset():
    processed = np.load(DATA_DIR / "processed_spectra.npz")
    tensor_data = np.load(TENSOR_DIR / "spectral_tensor.npz")

    flux = processed["flux"]
    subclass = processed["subclass"]
    tensor = tensor_data["tensor"]
    assert tensor.shape[0] == flux.shape[0], "tensor and flux matrix row counts diverged"

    n_subset = N_SUBSET
    if flux.shape[0] < N_SUBSET:
        print(
            f"WARNING: dataset has only {flux.shape[0]} stars, fewer than the "
            f"requested checkpoint subset of {N_SUBSET}. Using all {flux.shape[0]} "
            f"stars instead (this is a small-dataset/fixture accommodation, not "
            f"an error)."
        )
        n_subset = flux.shape[0]

    rng = np.random.default_rng(SEED)
    idx = rng.choice(flux.shape[0], size=n_subset, replace=False)
    return flux[idx], tensor[idx], subclass[idx]


def main():
    clear_previous_run(SWEEP_RESULTS_PATH, DATASET_VERSION)
    flux_subset, tensor_subset, subclass_subset = load_subset()
    n_stars, n_wavelength = flux_subset.shape
    _, block_width, n_blocks = tensor_subset.shape
    print(f"Checkpoint subset: {n_stars} stars, flux matrix {flux_subset.shape}, tensor {tensor_subset.shape}")

    # ---- PCA ----
    pca_rank = 10
    t0 = time.perf_counter()
    pca_recon, pca_params = pca_compress(flux_subset, pca_rank)
    pca_runtime = time.perf_counter() - t0
    assert pca_recon.shape == flux_subset.shape
    pca_metrics = compute_metrics(flux_subset, pca_recon)
    print(f"\nPCA (k={pca_rank}): n_params={pca_params}, runtime={pca_runtime:.3f}s, metrics={pca_metrics}")
    assert np.isfinite(pca_recon).all()
    log_run(RunRecord(
        method="pca", timestamp=now_iso(), n_stars=n_stars, rank_config=f"k={pca_rank}",
        n_params_stored=pca_params, init_method="deterministic-SVD", runtime_seconds=pca_runtime,
        dataset_version=DATASET_VERSION, **pca_metrics,
    ))

    # ---- Tucker global ----
    tucker_ranks = (20, 20, 5)
    t0 = time.perf_counter()
    tg_recon, tg_params = tucker_compress(tensor_subset, tucker_ranks)
    tg_runtime = time.perf_counter() - t0
    assert tg_recon.shape == tensor_subset.shape
    tg_metrics = compute_metrics(tensor_subset, tg_recon)
    print(f"\nTucker global (ranks={tucker_ranks}): n_params={tg_params}, runtime={tg_runtime:.3f}s, metrics={tg_metrics}")
    assert np.isfinite(tg_recon).all()
    log_run(RunRecord(
        method="tucker_global", timestamp=now_iso(), n_stars=n_stars, rank_config=str(tucker_ranks),
        n_params_stored=tg_params, init_method="svd", runtime_seconds=tg_runtime,
        dataset_version=DATASET_VERSION, **tg_metrics,
    ))

    # ---- by-hand verification for tucker_global (kickoff item 3) ----
    r1, r2, r3 = tucker_ranks
    core_params = r1 * r2 * r3
    factor_params = n_stars * r1 + block_width * r2 + n_blocks * r3
    by_hand_total = core_params + factor_params
    print("\nBy-hand n_params_used verification for Tucker global:")
    print(f"  ranks = (r1={r1}, r2={r2}, r3={r3}); tensor shape = ({n_stars}, {block_width}, {n_blocks})")
    print(f"  core tensor:     r1*r2*r3            = {r1}*{r2}*{r3}             = {core_params}")
    print(f"  factor U1:       n_stars*r1          = {n_stars}*{r1}            = {n_stars * r1}")
    print(f"  factor U2:       block_width*r2      = {block_width}*{r2}            = {block_width * r2}")
    print(f"  factor U3:       n_blocks*r3         = {n_blocks}*{r3}              = {n_blocks * r3}")
    print(f"  total = {core_params} + {n_stars * r1} + {block_width * r2} + {n_blocks * r3} = {by_hand_total}")
    print(f"  function returned n_params_used      = {tg_params}")
    assert by_hand_total == tg_params, "by-hand arithmetic does not match function output!"
    print("  MATCH")

    # ---- Tucker adaptive ----
    energy_threshold = 0.95
    t0 = time.perf_counter()
    ta_recon, ta_params = adaptive_tucker_compress(tensor_subset, subclass_subset, energy_threshold)
    ta_runtime = time.perf_counter() - t0
    assert ta_recon.shape == tensor_subset.shape
    ta_metrics = compute_metrics(tensor_subset, ta_recon)
    n_subclasses = len(np.unique(subclass_subset))
    print(f"\nTucker adaptive (energy={energy_threshold}, {n_subclasses} subclasses in subset): "
          f"n_params={ta_params}, runtime={ta_runtime:.3f}s, metrics={ta_metrics}")
    assert np.isfinite(ta_recon).all()
    log_run(RunRecord(
        method="tucker_adaptive", timestamp=now_iso(), n_stars=n_stars, rank_config="per-subclass HOSVD",
        energy_threshold=str(energy_threshold), n_params_stored=ta_params, init_method="svd",
        runtime_seconds=ta_runtime, dataset_version=DATASET_VERSION, **ta_metrics,
    ))

    # ---- Block-independent compression (per-region SVD; not Tucker -- see methods/block_independent.py) ----
    block_ranks = [5] * n_blocks
    t0 = time.perf_counter()
    tb_recon, tb_params = block_independent_compress(tensor_subset, block_ranks)
    tb_runtime = time.perf_counter() - t0
    assert tb_recon.shape == tensor_subset.shape
    tb_metrics = compute_metrics(tensor_subset, tb_recon)
    print(f"\nBlock-independent compression (rank={block_ranks[0]} per block, {n_blocks} blocks): "
          f"n_params={tb_params}, runtime={tb_runtime:.3f}s, metrics={tb_metrics}")
    assert np.isfinite(tb_recon).all()
    log_run(RunRecord(
        method="block_independent", timestamp=now_iso(), n_stars=n_stars, rank_config=f"uniform r={block_ranks[0]}",
        block_boundaries="see tensor/block_map.csv", n_params_stored=tb_params, init_method="svd",
        runtime_seconds=tb_runtime, dataset_version=DATASET_VERSION, **tb_metrics,
    ))

    print("\nStage 4 checkpoint complete. All shapes matched, all errors finite, n_params_used verified by hand.")


if __name__ == "__main__":
    main()
