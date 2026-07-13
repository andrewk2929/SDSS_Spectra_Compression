"""
Robustness check (run as its own stage by reproduce_all.py, separate from
the main matched-budget sweep): re-filter the already sky-line-masked,
S/N>=1.0 dataset down to a stricter S/N>=2.0, rebuild the
tensor, and rerun the same matched-budget sweep. Purpose: check whether the
core "adaptive rank allocation helps rare subclasses" finding survives a
stricter, smaller-sample S/N cutoff, or whether it was sensitive to exactly
where the S/N>=1.0 line was drawn. Results logged to separate
results/*_robustness_sn2.csv files, not mixed into the main sweep log, since
this is a one-off check, not a permanent dataset variant.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "methods"))
sys.path.insert(0, str(Path(__file__).parent.parent / "tensor"))
sys.path.insert(0, str(Path(__file__).parent))
from common import compute_metrics, clear_previous_run, now_iso  # noqa: E402
from pca_baseline import pca_compress  # noqa: E402
from tucker_global import tucker_compress  # noqa: E402
from tucker_adaptive import adaptive_tucker_compress  # noqa: E402
from block_independent import block_independent_compress  # noqa: E402
from build_tensor import build_blocks, BLOCK_WIDTH  # noqa: E402
from run_comparison import (  # noqa: E402
    find_best_pca_k, find_best_tucker_global_ranks, find_best_block_independent_rank,
    log_per_subclass, TARGET_BUDGETS,
)

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"
SWEEP_OUT = RESULTS_DIR / "sweep_results_robustness_sn2.csv"
SUBCLASS_OUT = RESULTS_DIR / "per_subclass_results_robustness_sn2.csv"

# Provenance tag -- see methods/common.py::clear_previous_run, QA Issue 2.
# SWEEP_OUT is already overwritten fresh each run (not append-only); tagged
# for consistency/auditability. SUBCLASS_OUT uses log_per_subclass_to below,
# which IS append-only, so it needs the clear-before-write treatment.
DATASET_VERSION = "sn2.0"

ADAPTIVE_CANDIDATE_THRESHOLDS = [
    0.5, 0.7, 0.8, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93,
    0.95, 0.955, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995,
]


def build_tensor_from_flux(flux, wavelength):
    blocks = build_blocks(wavelength)
    n_blocks = len(blocks)
    n_stars = flux.shape[0]
    tensor = np.empty((n_stars, BLOCK_WIDTH, n_blocks), dtype=np.float64)
    for b, (label, start, end) in enumerate(blocks):
        tensor[:, :, b] = flux[:, start:end]
    return tensor


def main():
    processed = np.load(DATA_DIR / "processed_spectra.npz")
    sn = processed["sn_median"]
    mask = sn >= 2.0
    flux = processed["flux"][mask]
    wavelength = processed["wavelength"]
    subclass = processed["subclass"][mask]

    print(f"S/N>=2.0 robustness subset: {mask.sum()}/{len(sn)} stars kept")

    tensor = build_tensor_from_flux(flux, wavelength)
    n_stars, n_wavelength = flux.shape
    _, block_width, n_blocks = tensor.shape
    print(f"Tensor: {tensor.shape}, {len(np.unique(subclass))} subclasses")

    # Replace only this run's own prior rows -- see
    # methods/common.py::clear_previous_run, QA Issue 2.
    clear_previous_run(SUBCLASS_OUT, DATASET_VERSION)

    sweep_rows = []

    print("Calibrating tucker_adaptive thresholds...")
    adaptive_cache = {}
    for thr in ADAPTIVE_CANDIDATE_THRESHOLDS:
        t0 = time.perf_counter()
        recon, p = adaptive_tucker_compress(tensor, subclass, thr)
        runtime = time.perf_counter() - t0
        adaptive_cache[thr] = (p, recon, runtime)
        print(f"  threshold={thr}: n_params={p}, runtime={runtime:.1f}s")

    for target in TARGET_BUDGETS:
        print(f"\n=== Budget target: {target} ===")

        k = find_best_pca_k(target, n_stars, n_wavelength)
        recon, p = pca_compress(flux, k)
        m = compute_metrics(flux, recon)
        print(f"PCA: k={k}, n_params={p}, rel_frob={m['relative_frobenius_error']:.4f}")
        sweep_rows.append({"method": "pca", "n_params_stored": p, "rank_config": f"k={k}", "n_stars": n_stars, "dataset_version": DATASET_VERSION, **m})
        log_per_subclass_to(SUBCLASS_OUT, "pca", p, flux, recon, subclass, n_stars, DATASET_VERSION)

        ranks = find_best_tucker_global_ranks(target, n_stars, block_width, n_blocks)
        recon, p = tucker_compress(tensor, ranks)
        m = compute_metrics(tensor, recon)
        print(f"Tucker global: ranks={ranks}, n_params={p}, rel_frob={m['relative_frobenius_error']:.4f}")
        sweep_rows.append({"method": "tucker_global", "n_params_stored": p, "rank_config": str(ranks), "n_stars": n_stars, "dataset_version": DATASET_VERSION, **m})
        log_per_subclass_to(SUBCLASS_OUT, "tucker_global", p, tensor, recon, subclass, n_stars, DATASET_VERSION)

        best_thr = min(adaptive_cache, key=lambda t: abs(adaptive_cache[t][0] - target))
        p, recon, _ = adaptive_cache[best_thr]
        m = compute_metrics(tensor, recon)
        print(f"Tucker adaptive: energy={best_thr}, n_params={p}, rel_frob={m['relative_frobenius_error']:.4f}")
        sweep_rows.append({"method": "tucker_adaptive", "n_params_stored": p, "rank_config": f"energy={best_thr}", "n_stars": n_stars, "dataset_version": DATASET_VERSION, **m})
        log_per_subclass_to(SUBCLASS_OUT, "tucker_adaptive", p, tensor, recon, subclass, n_stars, DATASET_VERSION)

        r = find_best_block_independent_rank(target, n_stars, block_width, n_blocks)
        recon, p = block_independent_compress(tensor, [r] * n_blocks)
        m = compute_metrics(tensor, recon)
        print(f"Block-independent: r={r}, n_params={p}, rel_frob={m['relative_frobenius_error']:.4f}")
        sweep_rows.append({"method": "block_independent", "n_params_stored": p, "rank_config": f"r={r}", "n_stars": n_stars, "dataset_version": DATASET_VERSION, **m})
        log_per_subclass_to(SUBCLASS_OUT, "block_independent", p, tensor, recon, subclass, n_stars, DATASET_VERSION)

    pd.DataFrame(sweep_rows).to_csv(SWEEP_OUT, index=False)
    print(f"\nSaved to {SWEEP_OUT} and {SUBCLASS_OUT}")


def log_per_subclass_to(path, method, n_params, original, reconstructed, labels, n_stars=None, dataset_version=""):
    import csv
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "method", "n_params_stored", "subclass", "n_spectra_in_subclass",
                "rmse_subclass", "relative_frobenius_error_subclass",
                "n_stars", "dataset_version", "timestamp",
            ])
        ts = now_iso()
        n_stars = n_stars if n_stars is not None else len(labels)
        for subclass_val in np.unique(labels):
            m = compute_metrics(original[labels == subclass_val], reconstructed[labels == subclass_val])
            writer.writerow([
                method, n_params, subclass_val, int((labels == subclass_val).sum()),
                m["rmse_global"], m["relative_frobenius_error"],
                n_stars, dataset_version, ts,
            ])


if __name__ == "__main__":
    main()
