# Known Issues

This is a public, honest list of rough edges in the code, found during a
pre-publication hardening pass (a "hostile reviewer" QA audit followed by
three rounds of fixes: a live figure/text contradiction, reproducibility
fixes to make a fresh clone actually work, and provenance/dedup fixes to
the results CSVs). None of these affect any number reported in
`report/summary.md` or `results/FINDINGS.md` — each was checked directly
against the real 2220-star dataset and confirmed not to have fired. They
are deferred because they're edge cases that don't touch a published
result, not because they aren't real.

If you hit one of these while extending or re-running this pipeline on a
different dataset, this is where to look first.

## Data pipeline (`data/`)

- **No per-file error handling in Stage 2 (`preprocess.py`).** One
  corrupted or truncated cached FITS file crashes the whole preprocessing
  run with an unhelpful `OSError`, rather than being skipped and logged
  like every other exclusion reason.
- **Duplicate manifest rows are silently double-counted.** `manifest.csv`
  has no uniqueness check on `(plate, mjd, fiberID)`; a duplicated row
  enters the tensor and every downstream statistic twice.
- **`classify_subclass` crashes on NaN/non-string input** (`TypeError`),
  and its regex is start-anchored only, so a malformed trailing suffix on
  an otherwise-valid subclass string is silently accepted rather than
  rejected.
- **Empty exclusion list crashes Stage 2** (`KeyError: 'reason'`) — the
  *cleanest* possible run (nothing excluded) is the one edge case that
  currently fails.
- **Per-star median-flux normalization has no guard for median ≤ 0**, and
  the downstream sanity check uses `np.isnan` where `np.isfinite` is
  needed, so a ±inf value would pass through undetected. Not observed on
  any of the 2220 real spectra (all post-normalization medians are exactly
  1.0), but the guard itself is missing.
- **The shared wavelength grid is not exactly 1.0 Å/pixel** as documented
  — a `linspace` off-by-one makes it ~1.0002 Å/pixel. Precision-only, not
  results-breaking.
- **Non-atomic npz writes.** `preprocess.py` and `tensor/build_tensor.py`
  write directly to the final `.npz` path; an interruption mid-write
  leaves a corrupt file that later stages report as an opaque
  `zipfile.BadZipFile`, with no hint about which file or how to recover.
- **`fetch_sdss.py` has three related fragilities**: (a) `response.text`
  is read before checking whether the SQL query actually returned a
  response; (b) it depends on `astroquery.sdss.SDSS._parse_result`, a
  private API that could change without notice; (c) in the batched
  download path, an equal-count-but-wrong-order response from astroquery
  would be written to disk under the wrong filenames with no checksum
  against the FITS header's own PLATEID/MJD/FIBERID to catch it.

## Compression methods (`methods/`)

- **Silent parameter-count overstatement when a requested rank exceeds
  the data's actual dimensions**, in both `pca_baseline.py` and
  `block_independent.py`: numpy silently truncates the returned
  components, but the reported `n_params_used` still reflects the
  originally-requested (larger) rank. Not triggered at any of the 5 real
  budgets (the actual ranks used are far below the dimensional caps), but
  there's no explicit guard, so a budget extension could hit it silently.
- **`compute_metrics` raises `ZeroDivisionError` on an all-zero input**,
  and `tucker_adaptive`'s energy threshold parameter isn't range-validated
  (a threshold outside `(0, 1]` is silently accepted and produces a
  degenerate or full-rank result rather than an error).

## Sweep orchestration (`experiments/`)

- **No tolerance or dedup guard on adaptive-Tucker budget matching**
  (`run_comparison.py`, `robustness_sn2.py`): the "pick the nearest
  calibrated threshold" logic could in principle log the same
  configuration under two different nominal budget labels if the
  candidate threshold list is too coarse for a given dataset. All 10 real
  budgets (main + robustness) are confirmed genuinely distinct.
- **`equivalent_width_check.py` has no shape-consistency check** between
  `processed_spectra.npz` and `spectral_tensor.npz` (unlike
  `run_comparison.py` and `stage4_checkpoint.py`, which do assert this) —
  re-running Stage 2 without re-running Stage 3 could silently misalign
  star labels rather than crash loudly.
- **EW method comparison aggregates over per-method-different star
  subsets.** A reconstruction that fails continuum fitting for one method
  is dropped from that method's summary only, not from all methods'
  summaries jointly — a mild survivor-bias risk in the mean/median %
  error tables. Separately, stars skipped for near-zero true EW
  (`|EW_original| < 1e-6`) are not logged to the exclusions CSV despite a
  comment claiming they are.
- **Global warning suppression in the EW stage**
  (`warnings.filterwarnings("ignore")`) silences every numpy/astropy
  warning during the most numerically delicate part of the pipeline
  (polynomial continuum fitting), including genuine fit-convergence
  warnings that would be worth seeing.
- **~1.4 GB of reconstructions held in memory simultaneously** during the
  22-candidate adaptive-Tucker threshold calibration. Fine at the current
  2220-star scale on a 16 GB machine; would need to cache only
  `(n_params, runtime)` per candidate and recompute the ≤5 winning
  reconstructions to scale further.
- **`figure2_per_subclass_degenerate`'s degeneracy lookup treats a
  genuinely *missing* subclass as a truthy `NaN`** if one is ever absent
  from `degenerate_subclass_analysis.csv` at the plotted budget (distinct
  from the *duplicate*-row case, which is now guarded — see
  `results/RESEARCH_LOG.md`, 2026-07-13 entry). Not triggered: no
  subclass is currently missing from that file at any budget.
- **Several hardcoded subclass lists** (`eval/plots.py` figures 5 and 6)
  are specific to the 2220-star dataset's actual composition. They now
  warn and skip rather than crash if a listed subclass is absent from a
  different dataset (fixed during the reproducibility pass), but the
  lists themselves would need re-deriving, not just guarding, to mean
  anything on a materially different dataset.

## Housekeeping

- **`requirements.txt` has some old pins** (e.g. `astroquery==0.4.6`,
  needed for the private-API dependency above) and no documented
  `python_requires` — works cleanly in the documented venv, less cleanly
  installed elsewhere.
- **Minor performance issues**: an O(n²) subclass-size mask pattern in
  `task2_mean_centering.py`, `run_comparison.main` loading
  `processed_spectra.npz` twice, and `_is_valid_cache_file` re-opening
  every cached FITS file on every warm Stage-1 run. None of these are
  slow enough at the current dataset size to matter in practice.

## What's already been fixed, for contrast

So this list doesn't read as if nothing was ever addressed: absolute
machine-specific paths in the manifest, Stage 1 skipping downloads
whenever a manifest already existed, a non-deterministic SQL query,
Stage 6's hardcoded per-dataset configs, the HOSVD rank-cap off-by-one, a
missing generator script for a headline analysis artifact, three pipeline
stages that were never wired into `reproduce_all.py`, a stale figure
contradicting its own caption, and — the most serious one — a bootstrap
script that didn't reproduce its own published output, were all found and
fixed. Full account in `results/RESEARCH_LOG.md`.
