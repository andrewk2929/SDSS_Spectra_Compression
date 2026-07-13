"""
Stage 5: matched-budget sweep across all 4 methods on the full dataset
(2220 stars, after the sky-line/S/N-floor data-quality fix -- see
results/RESEARCH_LOG.md; 2306 stars was the pre-fix era, still present in
results/*_BEFORE_contamination_fix.csv for comparison only). Produces ~5
roughly matched total-parameter-count budgets per
method (exact matches aren't required -- the actual n_params_used for every
run is what gets reported, never adjusted to look more matched than it is).

Per the Stage 5 kickoff notes:
  - Every run logged to results/sweep_results.csv (global metrics) and
    results/per_subclass_results.csv (per-subclass breakdown), at every
    budget, not just headline ones.
  - No reconstructed arrays persisted to disk -- metrics only.
  - Monotonicity (error should decrease as budget increases) is checked
    per method as the sweep runs; any violation is logged to
    results/ANOMALIES.md and the run is reported, not silently smoothed over.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "methods"))
from common import RunRecord, compute_metrics, log_run, now_iso, clear_previous_run  # noqa: E402
from pca_baseline import pca_compress  # noqa: E402
from tucker_global import tucker_compress  # noqa: E402
from tucker_adaptive import adaptive_tucker_compress  # noqa: E402
from block_independent import block_independent_compress  # noqa: E402

DATA_DIR = Path(__file__).parent.parent / "data"
TENSOR_DIR = Path(__file__).parent.parent / "tensor"
RESULTS_DIR = Path(__file__).parent.parent / "results"
PER_SUBCLASS_PATH = RESULTS_DIR / "per_subclass_results.csv"
ANOMALIES_PATH = RESULTS_DIR / "ANOMALIES.md"

TARGET_BUDGETS = [85_000, 170_000, 340_000, 600_000, 880_000]

# Provenance tag distinguishing this dataset/pipeline-state from any other
# era that might share a results CSV (the Stage 4 checkpoint's 100-star
# subset, the pre-contamination-fix 2306-star era). Re-running this stage
# replaces only rows tagged with this exact version, never other eras'
# rows -- see methods/common.py::clear_previous_run.
DATASET_VERSION = "sn1.0_skymasked_2220"

# Candidate energy thresholds for tucker_adaptive's calibration scan -- run
# once each (full Tucker decomposition, not just the rank-selection step) so
# every candidate's *actual* n_params_used is known before picking the 5
# nearest to TARGET_BUDGETS. Avoids re-running a threshold more than once.
ADAPTIVE_CANDIDATE_THRESHOLDS = [
    0.5, 0.7, 0.8, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93,
    0.95, 0.955, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995,
]


def log_per_subclass(method, n_params, original, reconstructed, labels,
                      n_stars=None, dataset_version="", path=None):
    path = path or PER_SUBCLASS_PATH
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
        for subclass in np.unique(labels):
            mask = labels == subclass
            m = compute_metrics(original[mask], reconstructed[mask])
            writer.writerow([
                method, n_params, subclass, int(mask.sum()),
                m["rmse_global"], m["relative_frobenius_error"],
                n_stars, dataset_version, ts,
            ])


def check_monotonic(method, history):
    """history: list of (n_params, relative_frobenius_error) in the order run.
    Returns True if error is non-increasing as n_params increases (after
    sorting by n_params); logs and reports a violation otherwise."""
    ordered = sorted(history, key=lambda x: x[0])
    for (p1, e1), (p2, e2) in zip(ordered, ordered[1:]):
        if e2 > e1:
            msg = (
                f"MONOTONICITY VIOLATION for {method}: relative_frobenius_error went "
                f"from {e1:.4f} (n_params={p1}) up to {e2:.4f} (n_params={p2}) -- "
                "error increased even though budget increased."
            )
            print(f"\n!!! {msg}")
            with open(ANOMALIES_PATH, "a") as f:
                f.write(f"\n## {now_iso()} -- {method}\n{msg}\nFull history: {ordered}\n")
            return False
    return True


def pca_params(k, n_stars, n_wavelength):
    return n_wavelength + k * n_wavelength + n_stars * k


def find_best_pca_k(target, n_stars, n_wavelength, k_max=300):
    best_k, best_diff = 1, float("inf")
    for k in range(1, k_max + 1):
        diff = abs(pca_params(k, n_stars, n_wavelength) - target)
        if diff < best_diff:
            best_diff, best_k = diff, k
    return best_k


def tucker_global_params(r1, r2, r3, n_stars, block_width, n_blocks):
    return r1 * r2 * r3 + n_stars * r1 + block_width * r2 + n_blocks * r3


def find_best_tucker_global_ranks(target, n_stars, block_width, n_blocks, r_max=400):
    """
    Search a single-parameter family: r1=r2=r3=r, each independently capped at
    its own mode's dimension (n_stars, block_width, n_blocks) once r exceeds it.
    This keeps every mode meaningfully resolved as the budget grows, rather
    than letting an unconstrained 3D grid search land on a degenerate corner
    (e.g. one mode maxed out at full rank/no compression while another mode
    is stuck at rank 1) just because that corner happens to be numerically
    closest to the target -- found exactly that failure mode on the first
    sweep attempt (see results/RESEARCH_LOG.md, Stage 5 entry).
    """
    best, best_diff = None, float("inf")
    for r in range(1, r_max + 1):
        r1, r2, r3 = min(r, n_stars), min(r, block_width), min(r, n_blocks)
        diff = abs(tucker_global_params(r1, r2, r3, n_stars, block_width, n_blocks) - target)
        if diff < best_diff:
            best_diff, best = diff, (r1, r2, r3)
    return best


def block_independent_params(r, n_stars, block_width, n_blocks):
    return r * (n_stars + block_width) * n_blocks


def find_best_block_independent_rank(target, n_stars, block_width, n_blocks, r_max=100):
    best_r, best_diff = 1, float("inf")
    for r in range(1, r_max + 1):
        diff = abs(block_independent_params(r, n_stars, block_width, n_blocks) - target)
        if diff < best_diff:
            best_diff, best_r = diff, r
    return best_r


def main():
    flux = np.load(DATA_DIR / "processed_spectra.npz")["flux"]
    processed = np.load(DATA_DIR / "processed_spectra.npz")
    subclass = processed["subclass"]
    tensor = np.load(TENSOR_DIR / "spectral_tensor.npz")["tensor"]
    assert tensor.shape[0] == flux.shape[0] == len(subclass)

    n_stars, n_wavelength = flux.shape
    _, block_width, n_blocks = tensor.shape
    print(f"Full dataset: {n_stars} stars, flux {flux.shape}, tensor {tensor.shape}, "
          f"{len(np.unique(subclass))} subclasses")
    print(f"Target budgets: {TARGET_BUDGETS}\n")

    # Replace only this run's own prior rows (same dataset_version), not
    # other eras sharing these files (Stage 4 checkpoint, pre-fix 2306-star
    # era) -- see methods/common.py::clear_previous_run, QA Issue 2.
    from common import SWEEP_RESULTS_PATH  # noqa: E402
    clear_previous_run(SWEEP_RESULTS_PATH, DATASET_VERSION)
    clear_previous_run(PER_SUBCLASS_PATH, DATASET_VERSION)

    history = {"pca": [], "tucker_global": [], "tucker_adaptive": [], "block_independent": []}

    # ---- Calibrate tucker_adaptive's achievable n_params once, reused for all 5 targets ----
    print("Calibrating tucker_adaptive energy thresholds (one full run per candidate)...")
    adaptive_cache = {}
    for thr in ADAPTIVE_CANDIDATE_THRESHOLDS:
        t0 = time.perf_counter()
        recon, p = adaptive_tucker_compress(tensor, subclass, thr)
        runtime = time.perf_counter() - t0
        adaptive_cache[thr] = (p, recon, runtime)
        print(f"  threshold={thr}: n_params={p}, runtime={runtime:.1f}s")

    for target in TARGET_BUDGETS:
        print(f"\n=== Budget target: {target} ===")

        # ---- PCA ----
        k = find_best_pca_k(target, n_stars, n_wavelength)
        t0 = time.perf_counter()
        recon, p = pca_compress(flux, k)
        runtime = time.perf_counter() - t0
        m = compute_metrics(flux, recon)
        print(f"PCA: k={k}, n_params={p}, runtime={runtime:.1f}s, rel_frob={m['relative_frobenius_error']:.4f}")
        log_run(RunRecord(
            method="pca", timestamp=now_iso(), n_stars=n_stars, rank_config=f"k={k}",
            n_params_stored=p, init_method="deterministic-SVD", runtime_seconds=runtime,
            dataset_version=DATASET_VERSION, **m,
        ))
        log_per_subclass("pca", p, flux, recon, subclass, n_stars=n_stars, dataset_version=DATASET_VERSION)
        history["pca"].append((p, m["relative_frobenius_error"]))

        # ---- Tucker global ----
        ranks = find_best_tucker_global_ranks(target, n_stars, block_width, n_blocks)
        t0 = time.perf_counter()
        recon, p = tucker_compress(tensor, ranks)
        runtime = time.perf_counter() - t0
        m = compute_metrics(tensor, recon)
        print(f"Tucker global: ranks={ranks}, n_params={p}, runtime={runtime:.1f}s, rel_frob={m['relative_frobenius_error']:.4f}")
        log_run(RunRecord(
            method="tucker_global", timestamp=now_iso(), n_stars=n_stars, rank_config=str(ranks),
            n_params_stored=p, init_method="svd", runtime_seconds=runtime,
            dataset_version=DATASET_VERSION, **m,
        ))
        log_per_subclass("tucker_global", p, tensor, recon, subclass, n_stars=n_stars, dataset_version=DATASET_VERSION)
        history["tucker_global"].append((p, m["relative_frobenius_error"]))

        # ---- Tucker adaptive (pick nearest pre-calibrated threshold) ----
        best_thr = min(adaptive_cache, key=lambda t: abs(adaptive_cache[t][0] - target))
        p, recon, runtime = adaptive_cache[best_thr]
        m = compute_metrics(tensor, recon)
        print(f"Tucker adaptive: energy_threshold={best_thr}, n_params={p}, runtime={runtime:.1f}s, rel_frob={m['relative_frobenius_error']:.4f}")
        log_run(RunRecord(
            method="tucker_adaptive", timestamp=now_iso(), n_stars=n_stars, rank_config="per-subclass HOSVD",
            energy_threshold=str(best_thr), n_params_stored=p, init_method="svd",
            runtime_seconds=runtime, dataset_version=DATASET_VERSION, **m,
        ))
        log_per_subclass("tucker_adaptive", p, tensor, recon, subclass, n_stars=n_stars, dataset_version=DATASET_VERSION)
        history["tucker_adaptive"].append((p, m["relative_frobenius_error"]))

        # ---- Block-independent compression ----
        r = find_best_block_independent_rank(target, n_stars, block_width, n_blocks)
        t0 = time.perf_counter()
        recon, p = block_independent_compress(tensor, [r] * n_blocks)
        runtime = time.perf_counter() - t0
        m = compute_metrics(tensor, recon)
        print(f"Block-independent: r={r}/block, n_params={p}, runtime={runtime:.1f}s, rel_frob={m['relative_frobenius_error']:.4f}")
        log_run(RunRecord(
            method="block_independent", timestamp=now_iso(), n_stars=n_stars, rank_config=f"uniform r={r}",
            block_boundaries="see tensor/block_map.csv", n_params_stored=p, init_method="svd",
            runtime_seconds=runtime, dataset_version=DATASET_VERSION, **m,
        ))
        log_per_subclass("block_independent", p, tensor, recon, subclass, n_stars=n_stars, dataset_version=DATASET_VERSION)
        history["block_independent"].append((p, m["relative_frobenius_error"]))

    print("\n=== Monotonicity check (relative_frobenius_error vs n_params, per method) ===")
    all_ok = True
    for method, hist in history.items():
        ok = check_monotonic(method, hist)
        ordered = sorted(hist, key=lambda x: x[0])
        print(f"{method}: {'OK' if ok else 'VIOLATION'} -- {[(p, round(e, 4)) for p, e in ordered]}")
        all_ok = all_ok and ok

    print(f"\nAll methods monotonic: {all_ok}")
    print("\nStage 5 sweep complete.")


if __name__ == "__main__":
    main()
