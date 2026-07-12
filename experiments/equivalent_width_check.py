"""
Stage 6: equivalent-width preservation check.

For each of the 3 required lines (Ca II K, Na D, H-alpha), computes
equivalent width on the original vs. reconstructed spectrum, per method, at
the mid-range (~340k param) headline budget already established in Stage 5
-- reusing the exact configs already logged in results/sweep_results.csv
rather than choosing new ones.

Per-line, not global, exclusion: EW is a local measurement (unlike RMSE,
which averages over the whole spectrum), so a single noise spike inside a
line's integration window can produce a nonsensical EW for that one star
even though the star is fine for the main analysis. Stars whose local
window around a given line shows max|flux|>10 are excluded from THAT
line's EW calculation only, logged with a reason -- found to disproportio-
nately affect Na D (89/2220 stars >5, 17 >10) vs Ca II K (20/1) and H-alpha
(22/2); see results/RESEARCH_LOG.md.

No reconstructed arrays are persisted to disk (Stage 4/5 disk-budget rule
still applies) -- only the computed EW values and % errors.
"""

import ast
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from specutils import Spectrum1D, SpectralRegion
from specutils.fitting import fit_generic_continuum
from specutils.analysis import equivalent_width
from specutils.manipulation import extract_region

sys.path.insert(0, str(Path(__file__).parent.parent / "methods"))
from pca_baseline import pca_compress  # noqa: E402
from tucker_global import tucker_compress  # noqa: E402
from tucker_adaptive import adaptive_tucker_compress  # noqa: E402
from block_independent import block_independent_compress  # noqa: E402

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data"
TENSOR_DIR = Path(__file__).parent.parent / "tensor"
RESULTS_DIR = Path(__file__).parent.parent / "results"
OUTPUT_PATH = RESULTS_DIR / "equivalent_width_results.csv"
EXCLUDED_PATH = RESULTS_DIR / "equivalent_width_excluded.csv"

HEADLINE_BUDGET_TARGET = 340000


def load_method_configs(n_stars: int) -> dict:
    """Read the actual headline-budget (~340k) configs for THIS dataset
    directly from the just-produced results/sweep_results.csv, instead of a
    hardcoded snapshot from one specific past run.

    Previously this was a dict literal frozen from the author's own
    2220-star run; on any other dataset size the hardcoded k/ranks/
    threshold/rank would silently reconstruct at whatever n_params those
    values happened to produce for the NEW dataset (not ~340k), and the
    bare `assert p == cfg["n_params"]` would then fail with no explanation
    (QA Issue 4). Reading from sweep_results.csv instead means Stage 6
    always analyzes the actual headline-budget run Stage 5 just did, on any
    dataset size -- so this now works standalone rather than only for the
    one dataset it was written against.
    """
    sweep_path = RESULTS_DIR / "sweep_results.csv"
    if not sweep_path.exists():
        raise RuntimeError(
            f"{sweep_path} not found. Stage 6 (equivalent-width check) analyzes "
            "the headline-budget configs Stage 5 already found -- run "
            "experiments/run_comparison.py first."
        )
    sweep = pd.read_csv(sweep_path)
    sweep = sweep[sweep.n_stars == n_stars]
    if sweep.empty:
        raise RuntimeError(
            f"No rows in {sweep_path} with n_stars={n_stars}. Stage 5 "
            f"(experiments/run_comparison.py) must be run on this exact "
            f"{n_stars}-star dataset before Stage 6 can pick a headline budget "
            f"for it -- results from a different-sized dataset can't be reused."
        )

    configs = {}
    for method in ["pca", "tucker_global", "tucker_adaptive", "block_independent"]:
        rows = sweep[sweep.method == method]
        if rows.empty:
            raise RuntimeError(
                f"No {sweep_path} rows for method={method!r}, n_stars={n_stars}. "
                "Stage 5 did not log a run for this method on this dataset."
            )
        nearest = rows.loc[(rows.n_params_stored - HEADLINE_BUDGET_TARGET).abs().idxmin()]
        configs[method] = {"n_params": int(nearest.n_params_stored), "rank_config": nearest.rank_config}
        if method == "tucker_adaptive":
            configs[method]["energy_threshold"] = float(nearest.energy_threshold)
    return configs

# (line_name, line_core_min, line_core_max, fit_window_min, fit_window_max)
# Fit window must stay within that line's dedicated block (see
# tensor/block_map.csv) so the Tucker-family methods' reconstruction is valid
# there: CaII_K_H block [3901.3, 4000.3], NaD block [5842.7, 5941.8],
# Halpha block [6512.9, 6611.9].
#                  line_core_min, line_core_max, fit_min, fit_max, extra_exclude_regions
# CaII_K's fit window [3905,3998] also contains the separate Ca II H line
# (3968.47A) -- without excluding it too, the "continuum" polynomial fit gets
# biased by H's own absorption, producing absurd EW values (continuum
# estimate touching zero/negative within the K core). Found this by tracing
# why CaII_K was uniquely the worst-behaved line; see RESEARCH_LOG.md.
LINES = [
    ("CaII_K", 3923.0, 3943.0, 3905.0, 3998.0, [(3958.0, 3978.0)]),
    ("NaD", 5883.0, 5903.0, 5846.0, 5938.0, []),
    ("Halpha", 6552.0, 6573.0, 6516.0, 6608.0, []),
]

# Local-noise exclusion: same max|flux| threshold used throughout this
# project's contamination diagnostics (see RESEARCH_LOG.md).
MAX_LOCAL_FLUX = 10.0


# A fitted "continuum" that's near-zero or negative within the line core is
# not a valid normalization reference -- dividing by it produces enormous or
# sign-flipped EW values that have nothing to do with the actual line
# strength. Found this by tracing the single most extreme EW_original value
# in the dataset (-28117 A for a CaII_K measurement) directly to a continuum
# fit that dipped to -0.0102 inside the line core. This is the precise,
# mechanistic failure condition, not a percentile-based guess.
MIN_VALID_CONTINUUM = 0.2


class ContinuumFitFailure(Exception):
    pass


def measure_ew(wavelength, flux, line_core_min, line_core_max, fit_min, fit_max, extra_exclude_regions=()):
    spec = Spectrum1D(spectral_axis=wavelength * u.AA, flux=flux * u.dimensionless_unscaled)
    fit_region = SpectralRegion(fit_min * u.AA, fit_max * u.AA)
    sub = extract_region(spec, fit_region)
    exclude_regions = [SpectralRegion(line_core_min * u.AA, line_core_max * u.AA)]
    exclude_regions += [SpectralRegion(lo * u.AA, hi * u.AA) for lo, hi in extra_exclude_regions]
    cont_fit = fit_generic_continuum(sub, exclude_regions=exclude_regions)
    cont_flux = cont_fit(spec.spectral_axis)

    core_mask = (spec.spectral_axis.value >= line_core_min) & (spec.spectral_axis.value <= line_core_max)
    if cont_flux.value[core_mask].min() < MIN_VALID_CONTINUUM:
        raise ContinuumFitFailure(
            f"continuum fit drops to {cont_flux.value[core_mask].min():.3f} within the line core "
            f"(< {MIN_VALID_CONTINUUM}); not a valid normalization reference"
        )

    norm_spec = Spectrum1D(spectral_axis=spec.spectral_axis, flux=spec.flux / cont_flux)
    ew = equivalent_width(norm_spec, regions=SpectralRegion(line_core_min * u.AA, line_core_max * u.AA))
    return float(ew.value)


def _check_params(method, p, cfg):
    if p != cfg["n_params"]:
        raise RuntimeError(
            f"{method}: reconstructing with the exact rank_config logged in "
            f"sweep_results.csv ({cfg['rank_config']!r}) produced n_params={p}, "
            f"but that CSV logged n_params={cfg['n_params']} for this same "
            f"config. This method is deterministic, so this mismatch means "
            f"something changed between when Stage 5 ran and now (code change, "
            f"or the loaded dataset differs from the one Stage 5 swept) -- "
            f"re-run experiments/run_comparison.py before Stage 6."
        )


def reconstruct_all_methods(flux, tensor, subclass, configs):
    reconstructions = {}

    cfg = configs["pca"]
    k = int(cfg["rank_config"].replace("k=", ""))
    recon, p = pca_compress(flux, k)
    _check_params("pca", p, cfg)
    reconstructions["pca"] = ("flux", recon)

    cfg = configs["tucker_global"]
    ranks = ast.literal_eval(cfg["rank_config"])
    recon, p = tucker_compress(tensor, ranks)
    _check_params("tucker_global", p, cfg)
    reconstructions["tucker_global"] = ("tensor", recon)

    cfg = configs["tucker_adaptive"]
    recon, p = adaptive_tucker_compress(tensor, subclass, cfg["energy_threshold"])
    _check_params("tucker_adaptive", p, cfg)
    reconstructions["tucker_adaptive"] = ("tensor", recon)

    cfg = configs["block_independent"]
    rank = int(cfg["rank_config"].replace("uniform r=", ""))
    n_blocks = tensor.shape[2]
    recon, p = block_independent_compress(tensor, [rank] * n_blocks)
    _check_params("block_independent", p, cfg)
    reconstructions["block_independent"] = ("tensor", recon)

    return reconstructions


def main():
    processed = np.load(DATA_DIR / "processed_spectra.npz")
    flux = processed["flux"]
    wavelength = processed["wavelength"]
    subclass = processed["subclass"]
    tensor_data = np.load(TENSOR_DIR / "spectral_tensor.npz")
    tensor = tensor_data["tensor"]
    block_map = pd.read_csv(TENSOR_DIR / "block_map.csv").set_index("label")

    n_stars = flux.shape[0]
    print(f"Computing equivalent widths for {n_stars} stars, headline budget ~{HEADLINE_BUDGET_TARGET}")

    configs = load_method_configs(n_stars)
    print("Reconstructing all 4 methods at the headline budget...")
    reconstructions = reconstruct_all_methods(flux, tensor, subclass, configs)

    block_for_line = {"CaII_K": "CaII_K_H", "NaD": "NaD", "Halpha": "Halpha"}

    results_rows = []
    excluded_rows = []

    for line_name, core_min, core_max, fit_min, fit_max, extra_exclude in LINES:
        block_label = block_for_line[line_name]
        pixel_start = int(block_map.loc[block_label, "pixel_start"])
        pixel_end = int(block_map.loc[block_label, "pixel_end"])
        block_index = int(block_map.loc[block_label, "block_index"])
        local_wl = wavelength[pixel_start:pixel_end]

        local_window_mask = (local_wl >= fit_min) & (local_wl <= fit_max)
        original_local = flux[:, pixel_start:pixel_end]
        max_local_flux = np.abs(original_local[:, local_window_mask]).max(axis=1)
        bad_stars = max_local_flux > MAX_LOCAL_FLUX
        print(f"{line_name}: excluding {bad_stars.sum()}/{n_stars} stars (local noise spike > {MAX_LOCAL_FLUX})")

        for i in np.flatnonzero(bad_stars):
            excluded_rows.append({
                "line_name": line_name, "star_index": i, "subclass": subclass[i],
                "reason": f"local noise spike in EW window, max|flux|={max_local_flux[i]:.2f}",
            })

        candidate_idx = np.flatnonzero(~bad_stars)

        ew_original = np.full(n_stars, np.nan)
        fit_failed = []
        for i in candidate_idx:
            try:
                ew_original[i] = measure_ew(local_wl, original_local[i], core_min, core_max, fit_min, fit_max, extra_exclude)
            except ContinuumFitFailure as e:
                fit_failed.append(i)
                excluded_rows.append({
                    "line_name": line_name, "star_index": i, "subclass": subclass[i],
                    "reason": f"original spectrum: {e}",
                })

        good_idx = np.array([i for i in candidate_idx if i not in set(fit_failed)])
        print(f"{line_name}: {len(fit_failed)} more excluded for continuum-fit failure on the original spectrum")

        for method, (kind, recon) in reconstructions.items():
            if kind == "flux":
                recon_local = recon[:, pixel_start:pixel_end]
            else:
                recon_local = recon[:, :, block_index]

            recon_fit_failures = 0
            for i in good_idx:
                ew_orig_i = ew_original[i]
                try:
                    ew_recon_i = measure_ew(local_wl, recon_local[i], core_min, core_max, fit_min, fit_max, extra_exclude)
                except ContinuumFitFailure:
                    recon_fit_failures += 1
                    continue
                if abs(ew_orig_i) < 1e-6:
                    continue  # percent error undefined for ~zero EW; handled via exclusion, not division
                pct_error = abs(ew_orig_i - ew_recon_i) / abs(ew_orig_i) * 100.0
                results_rows.append({
                    "line_name": line_name, "method": method, "star_index": i, "subclass": subclass[i],
                    "ew_original": ew_orig_i, "ew_reconstructed": ew_recon_i, "percent_error": pct_error,
                })
            print(f"  {method}: {recon_fit_failures}/{len(good_idx)} reconstructed-spectrum continuum-fit failures")

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(OUTPUT_PATH, index=False)
    pd.DataFrame(excluded_rows).to_csv(EXCLUDED_PATH, index=False)
    print(f"\nSaved {len(results_df)} EW measurements to {OUTPUT_PATH}")
    print(f"Saved {len(excluded_rows)} exclusion records to {EXCLUDED_PATH}")

    print("\nSummary: mean and median % error per method per line")
    summary = results_df.groupby(["line_name", "method"])["percent_error"].agg(["mean", "median", "count"])
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
