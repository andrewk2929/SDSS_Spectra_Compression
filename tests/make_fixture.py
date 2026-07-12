"""
Synthetic SDSS-format fixture generator for pipeline testing.

Generates ~80 spectra with the exact COADD schema that Stage 2 (preprocess.py)
expects, plus a manifest.csv with local_fits_path columns that work with the
current (pre-Phase-1) pipeline.

Run from the repo root:
    python tests/make_fixture.py

Outputs:
    tests/fixture_cache/spec-PPPP-MMMMM-FFFF.fits   (~80 FITS files)
    tests/fixture_manifest.csv                        (manifest, local paths)

The subclass mix is realistic SDSS SpecObj output, including:
  - Clean OBAFGKM base types ("F9", "M5", "K3" ...)
  - Cross-match annotated labels ("F0IV (81937)", "K3V (32147)" ...)
  - Ambiguous slash-separated labels ("F3/F5V (30743)") → excluded by pipeline
  - Non-stellar labels ("WDcooler", "CV")             → excluded by pipeline
  - Bare letter without digit ("G0.5" treated as letter-only) → excluded
  All exclusion-path entries are included intentionally to exercise
  the classify_and_load exclusion logic.

Spectral model:
  - Log-linear (SDSS-standard) loglam grid, 4603 pixels, step=1e-4
  - Planck-approximate continuum scaled by effective temperature
  - Absorption features at Ca II K (3933 Å), Na D (5890 Å), Hα (6563 Å)
    with depths tuned to each spectral type
  - Sky-line residual injected at 5577 Å (to exercise sky-mask in preprocess)
  - Gaussian white noise scaled to the target S/N
  - and_mask nonzero for sky-line pixels and a random ~2% bad-pixel fraction
  - A handful of spectra have S/N < 1 (should be excluded by the S/N floor)
  - A handful have > 30% bad pixels (should be excluded by bad-pixel filter)
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from astropy.io import fits
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT   = Path(__file__).parent.parent
CACHE_DIR   = Path(__file__).parent / "fixture_cache"
MANIFEST_OUT = Path(__file__).parent / "fixture_manifest.csv"

LOGLAM_START = 3.5569
LOGLAM_STOP  = 4.0171
LOGLAM_STEP  = 1e-4
NPIX = 4603                   # matches the real COADD files we inspected

# ---------------------------------------------------------------------------
# Star definitions
# Key: (plate, mjd, fiberID, raw_subclass_label, sn_median, force_bad_frac)
#   raw_subclass_label  uses realistic SDSS SpecObj naming
#   force_bad_frac=None → random 0.01–0.05; a value >0.3 triggers the
#                          bad-pixel exclusion path
# ---------------------------------------------------------------------------
STARS = [
    # ---- F9: 10 stars; will be degenerate at low energy thresholds ----
    (1001, 54000,  1, "F9",           12.5, None),
    (1001, 54000,  2, "F9",           18.3, None),
    (1001, 54000,  3, "F9",           25.7, None),
    (1001, 54000,  4, "F9",           34.1, None),
    (1001, 54000,  5, "F9",           45.8, None),
    (1001, 54000,  6, "F9",           61.2, None),
    (1001, 54000,  7, "F9",            8.4, None),
    (1001, 54000,  8, "F9",            5.1, None),
    (1001, 54000,  9, "F9",           77.0, None),
    (1001, 54000, 10, "F9",           50.3, None),

    # ---- F5: 8 stars ----
    (1001, 54000, 11, "F5",           14.2, None),
    (1001, 54000, 12, "F5",           22.9, None),
    (1001, 54000, 13, "F5",           31.6, None),
    (1001, 54000, 14, "F5",           40.0, None),
    (1001, 54000, 15, "F5",           55.8, None),
    (1001, 54000, 16, "F5",            9.7, None),
    (1001, 54000, 17, "F5",            6.3, None),
    (1001, 54000, 18, "F5",           88.4, None),

    # ---- A0: 6 stars ----
    (1001, 54000, 21, "A0",           10.1, None),
    (1001, 54000, 22, "A0",           20.5, None),
    (1001, 54000, 23, "A0",           33.7, None),
    (1001, 54000, 24, "A0",           48.9, None),
    (1001, 54000, 25, "A0",           62.1, None),
    (1001, 54000, 26, "A0",            7.8, None),

    # ---- M5: 7 stars; non-degenerate, high wavelength-mode rank ----
    (1002, 54100, 31, "M5",            3.4, None),
    (1002, 54100, 32, "M5",            5.9, None),
    (1002, 54100, 33, "M5",            8.2, None),
    (1002, 54100, 34, "M5",           12.0, None),
    (1002, 54100, 35, "M5",           16.5, None),
    (1002, 54100, 36, "M5",            2.1, None),
    (1002, 54100, 37, "M5",           23.8, None),

    # ---- K3: 7 stars; low r2 → large NaD bias ----
    (1002, 54100, 41, "K3",           13.7, None),
    (1002, 54100, 42, "K3",           21.4, None),
    (1002, 54100, 43, "K3",           30.0, None),
    (1002, 54100, 44, "K3",           42.3, None),
    (1002, 54100, 45, "K3",           58.6, None),
    (1002, 54100, 46, "K3",            9.1, None),
    (1002, 54100, 47, "K3",           70.2, None),

    # ---- K5: 6 stars ----
    (1002, 54100, 51, "K5",           11.8, None),
    (1002, 54100, 52, "K5",           19.3, None),
    (1002, 54100, 53, "K5",           28.5, None),
    (1002, 54100, 54, "K5",           37.1, None),
    (1002, 54100, 55, "K5",           52.4, None),
    (1002, 54100, 56, "K5",            6.9, None),

    # ---- G2: 5 stars ----
    (1002, 54100, 61, "G2",           15.0, None),
    (1002, 54100, 62, "G2",           24.7, None),
    (1002, 54100, 63, "G2",           35.8, None),
    (1002, 54100, 64, "G2",           49.2, None),
    (1002, 54100, 65, "G2",            8.6, None),

    # ---- M3: 4 stars ----
    (1003, 54200, 71, "M3",            4.5, None),
    (1003, 54200, 72, "M3",            7.8, None),
    (1003, 54200, 73, "M3",           11.9, None),
    (1003, 54200, 74, "M3",           19.6, None),

    # ---- M1: 4 stars ----
    (1003, 54200, 81, "M1",            3.8, None),
    (1003, 54200, 82, "M1",            6.4, None),
    (1003, 54200, 83, "M1",           10.7, None),
    (1003, 54200, 84, "M1",           18.3, None),

    # ---- K1: 3 stars ----
    (1003, 54200, 91, "K1",           14.3, None),
    (1003, 54200, 92, "K1",           25.8, None),
    (1003, 54200, 93, "K1",           38.1, None),

    # ---- G8: 3 stars ----
    (1003, 54200, 101, "G8",          16.2, None),
    (1003, 54200, 102, "G8",          27.5, None),
    (1003, 54200, 103, "G8",          39.0, None),

    # ---- Subdwarf-prefixed labels — exercises the sd:? regex branch ----
    # "sdF8"  → strip "sd", no colon → base type F8
    # "sd:K2" → strip "sd:", colon present → base type K2
    # Both should be ACCEPTED (single spectral-type digit present, OBAFGKM letter)
    (1003, 54200, 105, "sdF8",          14.7, None),   # → F8
    (1003, 54200, 106, "sdF8",          22.4, None),   # → F8 (rare, n=2)
    (1003, 54200, 107, "sd:K2",         18.9, None),   # → K2
    (1003, 54200, 108, "sd:K2",         31.5, None),   # → K2 (rare, n=2)

    # ---- Cross-match annotated (realistic SDSS labels) ----
    # These should be accepted and resolved to base types by subclass_grouping
    (1003, 54200, 111, "F0IV (81937)",     33.2, None),  # → F0
    (1003, 54200, 112, "F0IV (81937)",     21.8, None),  # → F0
    (1003, 54200, 113, "F0IV (81937)",     14.0, None),  # → F0
    (1003, 54200, 121, "K3V (32147)",      29.4, None),  # → K3
    (1003, 54200, 122, "K3V (32147)",      41.7, None),  # → K3
    (1003, 54200, 123, "K3V (32147)",      15.6, None),  # → K3
    (1003, 54200, 131, "M5III (221615)",    6.8, None),  # → M5
    (1003, 54200, 132, "M5III (221615)",   11.3, None),  # → M5
    (1003, 54200, 133, "M4.5:III (123657)",  5.2, None), # → M4.5

    # ---- Rare subclasses (n < 20 after pipeline exclusions) ----
    (1004, 54300, 141, "B5",          18.9, None),
    (1004, 54300, 142, "B5",          28.3, None),
    (1004, 54300, 143, "B5",           9.4, None),
    (1004, 54300, 151, "A5",          22.1, None),
    (1004, 54300, 152, "A5",          35.7, None),

    # ---- EXCLUSION PATHS (intentional) ----

    # Ambiguous slash-separated labels → excluded (ambiguous template match)
    (1004, 54300, 161, "F3/F5V (30743)",  15.0, None),
    (1004, 54300, 162, "F3/F5V (30743)",  22.3, None),

    # Non-stellar → excluded
    (1004, 54300, 171, "WDcooler",     2.4, None),
    (1004, 54300, 172, "WDcooler",     5.8, None),
    (1004, 54300, 173, "CV",          0.9, None),

    # No resolved spectral subtype digit → excluded ("G0.5" has a digit
    # but the regex should match it; "OB" is a bare two-letter ambiguous label)
    (1004, 54300, 181, "OB",           8.1, None),   # ambiguous O or B

    # S/N < 1.0 → excluded by MIN_SN_MEDIAN floor
    (1004, 54300, 191, "K5",           0.4, None),
    (1004, 54300, 192, "G2",           0.7, None),

    # > 30% bad pixels → excluded by MAX_BAD_PIXEL_FRACTION
    (1004, 54300, 201, "F9",          12.0, 0.45),  # force_bad_frac=0.45
    (1004, 54300, 202, "M5",           8.3, 0.38),  # force_bad_frac=0.38
]


# ---------------------------------------------------------------------------
# Spectral type parameters
# ---------------------------------------------------------------------------
# Effective temperature and absorption line depths per OBAFGKM letter.
# Depths are relative to the local continuum (0=no absorption, 1=full removal).
_TYPE_PARAMS = {
    #        Teff    CaIIK  NaD   Ha    TiO
    "O": (40000,  0.00,  0.00, 0.30, 0.00),
    "B": (15000,  0.02,  0.01, 0.50, 0.00),
    "A": ( 9000,  0.08,  0.04, 0.80, 0.00),
    "F": ( 6700,  0.25,  0.12, 0.40, 0.00),
    "G": ( 5800,  0.45,  0.25, 0.20, 0.00),
    "K": ( 4700,  0.60,  0.50, 0.10, 0.05),
    "M": ( 3600,  0.35,  0.70, 0.05, 0.30),
}
# Absorption line centres and widths (Å)
_LINES = {
    "CaIIK": (3933.66, 8.0),
    "NaD":   (5892.94, 6.0),   # midpoint of doublet
    "Ha":    (6562.79, 7.0),
}
_TIO_CENTRES = [4800.0, 5168.0, 6191.0, 7054.0]   # rough TiO band centres


def _make_spectrum(
    subclass_letter: str,
    sn_median: float,
    force_bad_frac: float | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (loglam, flux, ivar, and_mask) arrays for one synthetic spectrum."""
    loglam = np.arange(LOGLAM_START, LOGLAM_STOP + LOGLAM_STEP / 2, LOGLAM_STEP,
                        dtype=np.float32)[:NPIX]
    wavelength = 10.0 ** loglam.astype(np.float64)

    teff, depth_caiik, depth_nad, depth_ha, depth_tio = _TYPE_PARAMS.get(
        subclass_letter, _TYPE_PARAMS["G"]
    )

    # Planck-like continuum: B(λ) ∝ λ^-5 / (exp(hc/λkT) - 1), approximated
    # as a power law for speed; normalised to ~1 at 5500 Å
    hc_over_k = 1.4388e8  # hc/k in Å·K
    x = hc_over_k / (wavelength * teff)
    continuum = wavelength ** -5 / (np.exp(np.clip(x, 0, 80)) - 1.0)
    continuum /= continuum[(np.abs(wavelength - 5500)).argmin()]

    flux = continuum.copy()

    # Absorption features
    for key, (wl_c, sigma) in _LINES.items():
        depth = {"CaIIK": depth_caiik, "NaD": depth_nad, "Ha": depth_ha}[key]
        if depth > 0:
            profile = depth * np.exp(-0.5 * ((wavelength - wl_c) / sigma) ** 2)
            flux *= (1.0 - profile)

    # TiO bands (M and K stars)
    if depth_tio > 0:
        for wl_c in _TIO_CENTRES:
            flux *= (1.0 - depth_tio * np.exp(-0.5 * ((wavelength - wl_c) / 80) ** 2))

    # Sky-line emission residual at 5577 Å (injected *after* continuum/absorption)
    sky_mask = np.abs(wavelength - 5577.34) < 3.5
    flux[sky_mask] += 0.25 * continuum.mean()   # 25% continuum level residual

    # Scale flux to a plausible SDSS unit (~1e-17 erg/s/cm²/Å) and add noise
    flux *= 1.0e-17 * sn_median           # rough scaling so median ~S/N counts
    noise_sigma = 1.0e-17                  # 1 unit noise → S/N ~ flux level
    noise = rng.normal(0.0, noise_sigma, len(flux))
    flux = (flux + noise).astype(np.float32)

    # ivar: set to 0 at sky-line and random-bad pixels, else 1/sigma²
    ivar_val = np.float32(noise_sigma ** -2)
    ivar = np.full(len(flux), ivar_val, dtype=np.float32)
    ivar[sky_mask] = 0.0

    # and_mask: flag sky-line region + a random bad-pixel fraction
    and_mask = np.zeros(len(flux), dtype=np.int32)
    and_mask[sky_mask] = 1024  # SDSS BRIGHTSKY flag

    if force_bad_frac is not None:
        n_bad = int(force_bad_frac * NPIX)
        bad_idx = rng.choice(NPIX, size=n_bad, replace=False)
        and_mask[bad_idx] |= 4   # SDSS NOSKY flag (generic bad)
        ivar[bad_idx] = 0.0
    else:
        frac = rng.uniform(0.01, 0.05)
        n_bad = int(frac * NPIX)
        bad_idx = rng.choice(NPIX, size=n_bad, replace=False)
        and_mask[bad_idx] |= 4
        ivar[bad_idx] = 0.0

    return loglam, flux, ivar, and_mask


def _write_fits(plate: int, mjd: int, fiberid: int, subclass: str,
                sn_median: float, force_bad_frac: float | None,
                rng: np.random.Generator, cache_dir: Path) -> Path:
    """Generate one FITS file matching the slimmed SDSS COADD schema."""
    # Derive spectral-type letter from the raw label (best-effort for flux shape)
    letter = "G"  # default
    for ch in subclass.upper():
        if ch in "OBAFGKM":
            letter = ch
            break

    loglam, flux, ivar, and_mask = _make_spectrum(letter, sn_median, force_bad_frac, rng)

    # PRIMARY HDU — must contain at minimum PLATEID, MJD, FIBERID
    primary_hdu = fits.PrimaryHDU()
    h = primary_hdu.header
    h["TELESCOP"] = "SDSS 2.5-M"
    h["FLAVOR"]   = "science"
    h["MJD"]      = mjd
    h["PLATEID"]  = plate
    h["FIBERID"]  = fiberid

    # COADD binary table — exact column set that load_spectrum() reads
    col_flux    = fits.Column(name="flux",     format="E", array=flux)
    col_loglam  = fits.Column(name="loglam",   format="E", array=loglam)
    col_ivar    = fits.Column(name="ivar",     format="E", array=ivar)
    col_andmask = fits.Column(name="and_mask", format="J", array=and_mask)
    col_ormask  = fits.Column(name="or_mask",  format="J",
                               array=np.zeros(NPIX, dtype=np.int32))
    col_wdisp   = fits.Column(name="wdisp",    format="E",
                               array=np.ones(NPIX, dtype=np.float32) * 1.5)
    col_sky     = fits.Column(name="sky",      format="E",
                               array=np.zeros(NPIX, dtype=np.float32))
    col_model   = fits.Column(name="model",    format="E", array=flux.copy())

    coadd_hdu = fits.BinTableHDU.from_columns([
        col_flux, col_loglam, col_ivar, col_andmask,
        col_ormask, col_wdisp, col_sky, col_model,
    ], name="COADD")

    hdul = fits.HDUList([primary_hdu, coadd_hdu])
    fname = cache_dir / f"spec-{plate:04d}-{mjd:05d}-{fiberid:04d}.fits"
    hdul.writeto(fname, overwrite=True)
    return fname


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)   # fixed seed → reproducible

    manifest_rows = []
    n_written = 0
    for plate, mjd, fiberid, raw_subclass, sn_median, force_bad_frac in STARS:
        fpath = _write_fits(
            plate, mjd, fiberid, raw_subclass, sn_median, force_bad_frac, rng, CACHE_DIR
        )
        manifest_rows.append({
            "plate":          plate,
            "mjd":            mjd,
            "fiberID":        fiberid,
            "subclass":       raw_subclass,
            "sn_median":      sn_median,
            # Absolute path so the current (pre-Phase-1) pipeline can read it
            "local_fits_path": str(fpath.resolve()),
        })
        n_written += 1

    df = pd.DataFrame(manifest_rows)
    df.to_csv(MANIFEST_OUT, index=False)

    print(f"Wrote {n_written} FITS files to {CACHE_DIR}")
    print(f"Wrote manifest to {MANIFEST_OUT}")
    print()
    print("Subclass distribution in fixture (all entries including excluded):")
    print(df["subclass"].value_counts().to_string())
    print()
    print("S/N distribution:")
    print(df["sn_median"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
