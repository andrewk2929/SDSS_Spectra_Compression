# Tucker Decomposition vs. PCA for SDSS Stellar Spectra Compression

An empirical comparison of four spectral compression methods — PCA,
Tucker (global), Tucker (adaptive per-subclass), and block-independent
compression — on 2220 real SDSS DR17 stellar spectra, focused on whether
rank allocation strategy matters for underrepresented spectral subclasses.

## Headline findings

- **Tucker (adaptive) is the only method whose rare-subclass reconstruction
  disadvantage does not widen with parameter budget — and the only one
  whose gap is statistically distinguishable from zero.** PCA, Tucker
  (global), and block-independent compression all show the same pattern in
  their point estimates: rare subclasses start roughly equal with common
  ones at low budget, then fall progressively further behind as more
  budget is spent. Tucker (adaptive) stays flat and slightly favourable to
  rare subclasses across the entire budget range. Robust under a stricter
  S/N≥2.0 re-check. **Bootstrap 95% CIs (subclass-level, 1000 resamples)
  show the other three methods' gaps are not distinguishable from zero at
  any of the 5 budgets tested — only Tucker (adaptive)'s gap clears
  significance (4 of 5 budgets).** See `report/summary.md` Section 3.

- **The mechanism is population-blind energy-threshold rank selection
  producing degenerate flat-line reconstructions for some large subclasses,
  not a deliberate resource-allocation effect — confirmed by direct
  intervention, not just inference.** F9 (282 stars), F5 (180), K1 (128),
  A0 (113), G2 (57), and K7 (43) all collapse to a single shared flat
  template at low-to-mid budgets because the energy threshold (applied to
  uncentered data) is trivially satisfied by the DC/mean direction for
  low-variance subclasses. A mean-centering control experiment on these 6
  subclasses eliminated the collapse completely at two independent budgets
  (6/6 degenerate uncentered → 0/6 degenerate centered). This is a
  domain-specific instance of a known class of HOSVD rank-selection
  fragility; see `report/summary.md` Section 4.

- **Aggregate reconstruction error (relative Frobenius norm) cannot detect
  this failure.** Degenerate reconstructions score better on this metric
  than genuinely-compressed subclasses, because uncentered data has its
  DC/mean level dominate the squared-error budget. Equivalent-width
  measurement exposed the failure that the sweep's RMSE metric missed.

- **Na D and H-alpha reconstruction fidelity have two distinct,
  mechanistically different failure modes, not one shared bias.** Na D
  bias is driven by per-subclass wavelength-mode rank (r=0.521: low-rank
  subclasses like K3 get −3.23 Å bias); H-alpha bias is driven by
  intrinsic line depth per stellar type, not rank (partial correlation
  rules rank out: r=0.174, p=0.416 once EW_orig is controlled for). Ca II
  K's apparent ~98% failure is entirely explained by the degenerate-rank
  mechanism above, not a separate line-fidelity issue. (An earlier framing
  describing all 3 lines as sharing one "roughly constant absolute bias"
  was found to be wrong and explicitly retracted — see `report/summary.md`
  Section 5.)

Full account with corrected numbers, mechanism explanations, and
limitations honestly stated: **`report/summary.md`**.

## How to reproduce

```bash
# 1. Set up environment (Python 3.10+ recommended)
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the full pipeline
python reproduce_all.py
```

**First run** downloads ~3000 SDSS DR17 FITS spectra from the SDSS server
(~438 MB). `data/manifest.csv` is included in the repository, so no
re-querying of SDSS SQL is needed — the script just downloads the
individual spectrum files and skips any already present in `data/fits_cache/`.
`local_fits_path` in the manifest is stored relative to the repo root, so
the manifest is portable across clones (it was previously baked in as the
author's absolute machine path — fixed).

**`data/manifest.csv` as committed is the canonical sample used for every
number in this project.** Use it, don't delete it, if you want to reproduce
the paper's exact numbers. If you delete it and let Stage 1 re-query SDSS
from scratch, the query now has a deterministic `ORDER BY plate, mjd,
fiberID` (previously `SELECT TOP 3000` with no ordering, which SQL Server
does not guarantee is stable), so a fresh query against an *unchanged* SDSS
DR17 `SpecObj` table is expected to reselect the same 3000 rows in the same
order — but this is not an ironclad guarantee against upstream reprocessing
or catalog updates on SDSS's end. The committed manifest is the actual
source of truth, not a re-run of the query.

Expected total wall time:

| Scenario | Approximate time |
|---|---|
| Fresh clone, no FITS cache | 3–4 hours (network-dominated) |
| FITS cache present, no processed files | 60–75 min |
| All intermediate files present | <5 min (just figures) |

The pipeline is fully deterministic (SVD-based init throughout, no random
seeds). Re-running overwrites `results/` CSVs and `eval/` figures in place.

**Known gap**: `reproduce_all.py` does not currently invoke
`experiments/generate_degeneracy_analysis.py`,
`experiments/task1_bootstrap.py`, or `experiments/task2_mean_centering.py`
— the degeneracy-analysis CSVs, the bootstrap CIs, the mean-centering
control results, `eval/fig9_bootstrap_gap_cis.png`,
`eval/fig10_mean_centering_causal.png`, and the two `eval/fig_nad_*.png`
figures must currently be regenerated by running those three scripts
directly. Fixing this (wiring them into `reproduce_all.py`) is tracked as
a known issue, not yet done.

## Where to find what

| File / directory | Contents |
|---|---|
| `report/summary.md` | Written summary of all findings (8 sections, fully source-traced) |
| `results/FINDINGS.md` | Current-understanding source of truth; gets overwritten as understanding improves |
| `results/RESEARCH_LOG.md` | Chronological log of decisions, bugs found, and corrections; append-only |
| `results/sweep_results.csv` | Global error per method × budget (main sweep, n=2220) |
| `results/per_subclass_results.csv` | Per-subclass error per method × budget |
| `results/degenerate_subclass_analysis.csv` | Per-subclass HOSVD rank + degeneracy flag at each budget (generated by `experiments/generate_degeneracy_analysis.py`) |
| `results/equivalent_width_results.csv` | Per-star EW measurements (Stage 6) |
| `results/*_BEFORE_contamination_fix.csv` | Pre-fix contaminated-data results kept for Section 6 comparison |
| `results/*_robustness_sn2.csv` | S/N≥2.0 robustness-check results |
| `results/bootstrap_gap_cis.csv` | Subclass-level bootstrap 95% CIs on the headline rare-vs-common gap |
| `results/task2_mean_centering_results.csv`, `results/task2_focus_subclass_ranks.csv` | Mean-centering causal control experiment (Mechanism 1) |
| `eval/fig[1-10]_*.png`, `eval/fig_nad_*.png` | All paper figures. Regenerate ALL of them with `python eval/make_all_figures.py` (the single canonical entry point -- do not run `plots.py` or `generate_degeneracy_analysis.py` separately, that's what let one figure go stale before). Check whether committed figures are current with `python eval/verify_figures_current.py`. |
| `data/manifest.csv` | SDSS DR17 query result (3000 rows); FITS files downloaded against this |
| `data/excluded_subclasses.csv` | Stars excluded from analysis, with reasons |
| `methods/` | Compression method implementations (PCA, Tucker variants, block-independent) |
| `experiments/` | Sweep, evaluation, bootstrap, and mean-centering scripts (Stages 5, 6, robustness check, pre-publication verification) |
| `tensor/block_map.csv` | Wavelength block definitions (35 blocks: named feature + continuum) |
| `tests/` | Fixture-based pipeline test (synthetic FITS, no network required) |

## Hardware and runtime

Tested on a 2021 MacBook Pro (Apple M1, 16 GB RAM).

| Step | Time |
|---|---|
| Stage 1: FITS download, first run (~50 Mb/s network) | ~25 min |
| Stage 2: Preprocessing, 2220 spectra | ~5 min |
| Stage 5: Full matched-budget sweep + robustness check | ~35 min |
| Stage 6: Equivalent-width evaluation | ~5 min |
| Stage 7: Figures (fig6 re-runs Tucker per-subclass sweep) | ~3 min |

## A note on correction history

This project was investigated iteratively, not from a single pre-registered
analysis plan, and was revised more than once under continued scrutiny.
Two substantial corrections stand out: (1) a causal claim about the
degenerate-rank mechanism was found to be backwards while building the
final figures — caught because a chart made immediately obvious what
tables had hidden for an entire stage, which led to a standing rule
requiring every causal claim to be confirmed against a plot before being
written down as resolved; (2) a later "roughly constant absolute bias"
explanation for the Na D / H-alpha equivalent-width failure was found to
conflate two different mechanisms and was explicitly retracted after
per-subclass analysis. A subsequent pre-publication verification pass
added bootstrap confidence intervals to the headline comparison and a
direct causal (mean-centering) test of the degenerate-rank mechanism.
All corrections are documented in `results/RESEARCH_LOG.md`; the current
corrected understanding is in `results/FINDINGS.md`.

## Known issues

**[`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)** is a public, honest list of code
robustness gaps found during a pre-publication QA pass — edge-case crashes,
missing input validation, and similar — that were deliberately deferred
because none of them touch any number reported in `report/summary.md` or
`results/FINDINGS.md` (each was checked directly against the real dataset
and confirmed not to have fired). Worth reading before extending this
pipeline to a different dataset.

Paper in progress

## References

Full citations in `report/summary.md` → References. Key:

- Hasegawa & Okada (2025). TARST: A Robust and Non-Iterative Tensor
  Decomposition Method with Automatic Thresholding. arXiv:2505.06203.
- Kim & You (2023). PCA, SVD, and Centering of Data. arXiv:2307.15213.
- Gu, Ding & Han (2011). On Trivial Solution and Scale Transfer Problems
  in Graph Regularized NMF. IJCAI 2011.
