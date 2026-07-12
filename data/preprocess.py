"""
Stage 2: Preprocessing

Loads each cached real SDSS spectrum, converts loglam -> linear wavelength,
masks bad pixels via and_mask, resamples every spectrum onto one shared
wavelength grid (FluxConservingResampler), and normalizes by median flux.

Two kinds of rows are excluded from the main OBAFGKM tensor -- not dropped
silently, but logged with an explicit reason to data/excluded_subclasses.csv:
  1. Subclass-taxonomy exclusions (non-stellar classes, ambiguous SDSS
     template matches) -- see subclass_grouping.classify_subclass.
  2. Wavelength-coverage exclusions: a spectrum whose native coverage doesn't
     span the Ca II K -> Halpha range can't contribute to a shared analysis
     grid without forcing that gap onto every other star too.

Checkpoint: saves an overlay plot of 5 spectra from different subclasses to
data/checkpoint_stage2_spectra.png for visual confirmation.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.io import fits
import matplotlib.pyplot as plt
from specutils import Spectrum1D
from specutils.manipulation import FluxConservingResampler

from subclass_grouping import classify_subclass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
DATA_DIR = Path(__file__).parent
MANIFEST_PATH = DATA_DIR / "manifest.csv"
EXCLUDED_PATH = DATA_DIR / "excluded_subclasses.csv"
OUTPUT_PATH = DATA_DIR / "processed_spectra.npz"
CHECKPOINT_PLOT_PATH = DATA_DIR / "checkpoint_stage2_spectra.png"

# Required coverage so every kept star contributes to all 3 required absorption
# lines (Ca II K/H ~3933/3968, Na D ~5890/5896, H-alpha ~6563) plus margin.
REQUIRED_WL_MIN = 3900.0
REQUIRED_WL_MAX = 6600.0

GRID_STEP_ANGSTROM = 1.0  # matches the native SDSS blue-end pixel scale (~0.92 A/pix)

# Above this fraction of bad pixels (and_mask + sky-line, combined -- see
# below), interpolation stops "filling small gaps" and starts fabricating
# most of the spectrum's shape. There's a natural gap in the real distribution
# between 20% and 30% bad-pixel fraction (only 3/3000 spectra fall in that
# range), so 30% is a clean, non-arbitrary cut.
MAX_BAD_PIXEL_FRACTION = 0.3

# Known uncorrected night-sky auroral emission residuals: and_mask doesn't
# flag these (it only catches pipeline-known defects like cosmic rays and bad
# columns, not imperfect sky subtraction), but they're real, well-documented
# contaminants that showed up as extreme outlier spikes (up to +-1900 in
# normalized flux) once divided by a star's own small/noisy median flux.
# Found by tracing the wavelengths of every extreme-outlier spike across the
# dataset and seeing them cluster at exactly these positions -- see
# results/RESEARCH_LOG.md. Deliberately does NOT include the Na D region
# (5890/5896 A): checked several of the Na-D-region outliers pixel-by-pixel
# and they show a genuine (noise-amplified, not injected) stellar absorption
# doublet at the right positions, not a sky artifact -- masking it would
# delete real signal Stage 6 needs.
SKY_LINES_ANGSTROM = [5577.34, 6300.30, 6363.78]
SKY_LINE_HALFWIDTH = 3.0

# Minimum S/N for inclusion. Below S/N=1.0, the real signal and the noise are
# the same size -- per-star median-flux normalization on a noise-dominated
# spectrum amplifies whatever's there (sky-line residual or just noise) into
# huge fake spikes. S/N=1.0 is the standard "marginally detected" boundary in
# spectroscopy, not a round number picked because it looked clean. A stricter
# cutoff (~3.75) fully eliminates the contamination, but disproportionately
# removes cool/red stars (intrinsically fainter, so systematically lower S/N)
# -- M5 alone would drop from 192 to 17 stars -- which would break the
# rare-subclass analysis this project exists to run. See
# results/RESEARCH_LOG.md for the full tradeoff table.
MIN_SN_MEDIAN = 1.0


def load_spectrum(fits_path: str):
    with fits.open(fits_path) as hdul:
        loglam = hdul["COADD"].data["loglam"].astype(np.float64)
        flux = hdul["COADD"].data["flux"].astype(np.float64)
        and_mask = hdul["COADD"].data["and_mask"]
    wavelength = 10 ** loglam
    return wavelength, flux, and_mask


def sky_line_mask(wavelength: np.ndarray) -> np.ndarray:
    bad = np.zeros(len(wavelength), dtype=bool)
    for line in SKY_LINES_ANGSTROM:
        bad |= np.abs(wavelength - line) <= SKY_LINE_HALFWIDTH
    return bad


def interpolate_bad_pixels(wavelength: np.ndarray, flux: np.ndarray, bad: np.ndarray) -> np.ndarray:
    if not bad.any():
        return flux
    good = ~bad
    cleaned = flux.copy()
    cleaned[bad] = np.interp(wavelength[bad], wavelength[good], flux[good])
    return cleaned


def classify_and_load(manifest: pd.DataFrame):
    """Single pass: classify subclass, and for rows that pass, load+clean the
    spectrum so we never open a FITS file twice. Returns (kept_rows, excluded_rows)."""
    kept_rows = []
    excluded_rows = []

    for _, row in manifest.iterrows():
        base_type, reason = classify_subclass(row.subclass)
        if reason is not None:
            excluded_rows.append({
                "plate": row.plate, "mjd": row.mjd, "fiberID": row.fiberID,
                "subclass": row.subclass, "reason": reason,
            })
            continue

        if row.sn_median < MIN_SN_MEDIAN:
            excluded_rows.append({
                "plate": row.plate, "mjd": row.mjd, "fiberID": row.fiberID,
                "subclass": row.subclass,
                "reason": (
                    f"S/N below {MIN_SN_MEDIAN} (marginally-detected threshold; normalization "
                    "on noise-dominated spectra produces unreliable artifacts)"
                ),
            })
            continue

        # local_fits_path is stored relative to the repo root so the
        # manifest is portable across clones; resolve it from here rather
        # than trusting the process's CWD. (Older manifests may still carry
        # an absolute path from before this fix -- Path() passes those
        # through unchanged.)
        fits_path = ROOT / row.local_fits_path
        wavelength, flux, and_mask = load_spectrum(fits_path)
        wl_min, wl_max = wavelength.min(), wavelength.max()
        if wl_min > REQUIRED_WL_MIN or wl_max < REQUIRED_WL_MAX:
            excluded_rows.append({
                "plate": row.plate, "mjd": row.mjd, "fiberID": row.fiberID,
                "subclass": row.subclass,
                "reason": (
                    f"insufficient wavelength coverage ({wl_min:.1f}-{wl_max:.1f} A); "
                    f"does not span the required {REQUIRED_WL_MIN:.0f}-{REQUIRED_WL_MAX:.0f} A range"
                ),
            })
            continue

        bad = (and_mask != 0) | sky_line_mask(wavelength)
        bad_fraction = bad.mean()
        if bad_fraction > MAX_BAD_PIXEL_FRACTION:
            excluded_rows.append({
                "plate": row.plate, "mjd": row.mjd, "fiberID": row.fiberID,
                "subclass": row.subclass,
                "reason": (
                    f"too many bad pixels ({bad_fraction * 100:.0f}%) to interpolate "
                    "without fabricating most of the spectrum"
                ),
            })
            continue

        cleaned_flux = interpolate_bad_pixels(wavelength, flux, bad)
        kept_rows.append({
            "plate": row.plate, "mjd": row.mjd, "fiberID": row.fiberID,
            "subclass": base_type, "sn_median": row.sn_median,
            "wavelength": wavelength, "flux": cleaned_flux,
        })

    return kept_rows, excluded_rows


def resample_all(kept_rows: list) -> tuple:
    common_min = max(r["wavelength"].min() for r in kept_rows)
    common_max = min(r["wavelength"].max() for r in kept_rows)
    n_points = int(round((common_max - common_min) / GRID_STEP_ANGSTROM))
    shared_grid = np.linspace(common_min, common_max, n_points) * u.AA
    logger.info(f"Shared wavelength grid: [{common_min:.2f}, {common_max:.2f}] A, {n_points} points")

    resampler = FluxConservingResampler()
    flux_matrix = np.empty((len(kept_rows), n_points), dtype=np.float64)

    for i, r in enumerate(kept_rows):
        spec = Spectrum1D(
            spectral_axis=r["wavelength"] * u.AA,
            flux=r["flux"] * u.Unit("1e-17 erg / (s cm2 AA)"),
        )
        resampled = resampler(spec, shared_grid)
        flux = resampled.flux.value
        flux_matrix[i] = flux / np.median(flux)

        if (i + 1) % 500 == 0:
            logger.info(f"  Resampled {i + 1}/{len(kept_rows)}")

    return flux_matrix, shared_grid.value


def save_checkpoint_plot(flux_matrix, wavelength, subclasses, sn_medians, plates, fiberids):
    """Visual sanity check that spectra look like real stars (continuum + lines).
    Many real SDSS spectra are dominated by noise at low S/N -- that's genuine
    data, not a bug, but it makes a poor pick for *this* plot's purpose, so we
    draw from the upper half of the S/N distribution to actually see the shape."""
    rng = np.random.default_rng(0)
    subclasses = np.array(subclasses)
    sn_medians = np.array(sn_medians)

    sn_cutoff = np.median(sn_medians)
    high_sn_mask = sn_medians >= sn_cutoff
    candidate_subclasses = list(dict.fromkeys(subclasses[high_sn_mask]))
    chosen_subclasses = rng.choice(candidate_subclasses, size=min(5, len(candidate_subclasses)), replace=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    for sc in chosen_subclasses:
        idx = int(rng.choice(np.flatnonzero((subclasses == sc) & high_sn_mask)))
        ax.plot(wavelength, flux_matrix[idx],
                label=f"{sc} S/N={sn_medians[idx]:.1f} (plate {plates[idx]}, fiber {fiberids[idx]})",
                linewidth=0.8)

    ax.set_xlabel("Wavelength (A)")
    ax.set_ylabel("Normalized flux (median = 1)")
    ax.set_title("Stage 2 checkpoint: 5 resampled spectra, different subclasses (S/N >= median)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHECKPOINT_PLOT_PATH, dpi=150)
    plt.close(fig)
    logger.info(f"Checkpoint plot saved to {CHECKPOINT_PLOT_PATH}")


def main():
    logger.info("Starting Stage 2: Preprocessing")

    manifest = pd.read_csv(MANIFEST_PATH)
    logger.info(f"Loaded manifest with {len(manifest)} rows")

    kept_rows, excluded_rows = classify_and_load(manifest)
    logger.info(f"Kept {len(kept_rows)} rows for the main OBAFGKM tensor, excluded {len(excluded_rows)}")

    excluded_df = pd.DataFrame(excluded_rows)
    excluded_df.to_csv(EXCLUDED_PATH, index=False)
    logger.info(f"Excluded rows logged to {EXCLUDED_PATH}")
    print("\nExclusion reason counts:")
    print(excluded_df["reason"].apply(lambda r: r.split(";")[0].split("(")[0].strip()).value_counts())

    flux_matrix, wavelength = resample_all(kept_rows)

    if np.isnan(flux_matrix).any():
        raise RuntimeError("NaNs present in resampled flux matrix -- stopping, not papering over it")

    subclasses = [r["subclass"] for r in kept_rows]
    sn_medians = [r["sn_median"] for r in kept_rows]
    plates = [r["plate"] for r in kept_rows]
    mjds = [r["mjd"] for r in kept_rows]
    fiberids = [r["fiberID"] for r in kept_rows]

    np.savez(
        OUTPUT_PATH,
        flux=flux_matrix,
        wavelength=wavelength,
        subclass=np.array(subclasses),
        sn_median=np.array(sn_medians),
        plate=np.array(plates),
        mjd=np.array(mjds),
        fiberID=np.array(fiberids),
    )
    logger.info(f"Saved processed spectra to {OUTPUT_PATH}: flux shape {flux_matrix.shape}")

    subclass_counts = pd.Series(subclasses).value_counts()
    print("\nFinal subclass distribution in processed tensor:")
    print(f"Unique subclasses: {len(subclass_counts)}, total stars: {len(subclasses)}")
    print(subclass_counts.head(20))

    save_checkpoint_plot(flux_matrix, wavelength, subclasses, sn_medians, plates, fiberids)

    logger.info("Stage 2 complete. Proceeding to Stage 3 (no manual confirmation gate -- review the checkpoint output above if running stages individually).")


if __name__ == "__main__":
    main()
