# Tucker Decomposition vs. PCA for SDSS Stellar Spectra Compression (Research Comparison)

An empirical comparison of four spectral compression methods — PCA,
Tucker (global), Tucker (adaptive per-subclass), and block-independent
compression — on 2220 real SDSS DR17 stellar spectra, focused on whether
rank allocation strategy matters for underrepresented spectral subclasses.

## Headline findings

- **Tucker (adaptive) is the only method whose rare-subclass reconstruction
  disadvantage does not widen with parameter budget.** PCA, Tucker (global),
  and block-independent compression all show the same pattern: rare
  subclasses start roughly equal with common ones at low budget, then fall
  progressively further behind as more budget is spent. Tucker (adaptive)
  stays flat and slightly favourable to rare subclasses across the entire
  budget range. Robust under a stricter S/N≥2.0 re-check.

- **The mechanism is population-blind energy-threshold rank selection
  producing degenerate flat-line reconstructions for some large subclasses,
  not a deliberate resource-allocation effect.** Specifically, F9 (282
  stars), F5 (180), K1 (128), A0 (113), G2 (57), and K7 (43) all collapse
  to a single shared flat template at low-to-mid budgets because the energy
  threshold (applied to uncentered data) is trivially satisfied by the
  DC/mean direction for low-variance subclasses. This is a domain-specific
  instance of a known class of HOSVD rank-selection fragility; see
  `report/summary.md` Section 4.

- **Aggregate reconstruction error (relative Frobenius norm) cannot detect
  this failure.** Degenerate reconstructions score better on this metric
  than genuinely-compressed subclasses, because uncentered data has its
  DC/mean level dominate the squared-error budget. Equivalent-width
  measurement exposed the failure that the sweep's RMSE metric missed.

- **Tucker (adaptive) also shows a systematic ~0.5–0.75 Å amplitude
  underestimation of absorption lines, independent of the degenerate-rank
  issue.** This affects Ca II K, Na D, and Hα in non-degenerate subclasses;
  Tucker (adaptive) recovers only ~41% of true Hα line strength on average,
  while the other three methods are essentially unbiased.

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

Expected total wall time:

| Scenario | Approximate time |
|---|---|
| Fresh clone, no FITS cache | 3–4 hours (network-dominated) |
| FITS cache present, no processed files | 60–75 min |
| All intermediate files present | <5 min (just figures) |

The pipeline is fully deterministic (SVD-based init throughout, no random
seeds). Re-running overwrites `results/` CSVs and `eval/` figures in place.

## Where to find what

| File / directory | Contents |
|---|---|
| `report/summary.md` | Written summary of all findings (8 sections, fully source-traced) |
| `results/FINDINGS.md` | Current-understanding source of truth; gets overwritten as understanding improves |
| `results/RESEARCH_LOG.md` | Chronological log of decisions, bugs found, and corrections; append-only |
| `results/sweep_results.csv` | Global error per method × budget (main sweep, n=2220) |
| `results/per_subclass_results.csv` | Per-subclass error per method × budget |
| `results/degenerate_subclass_analysis.csv` | Per-subclass HOSVD rank + degeneracy flag at each budget |
| `results/equivalent_width_results.csv` | Per-star EW measurements (Stage 6) |
| `results/*_BEFORE_contamination_fix.csv` | Pre-fix contaminated-data results kept for Section 6 comparison |
| `results/*_robustness_sn2.csv` | S/N≥2.0 robustness-check results |
| `eval/fig[1-8]_*.png` | All paper figures (`eval/plots.py` documents what each shows) |
| `data/manifest.csv` | SDSS DR17 query result (3000 rows); FITS files downloaded against this |
| `data/excluded_subclasses.csv` | Stars excluded from analysis, with reasons |
| `methods/` | Compression method implementations (PCA, Tucker variants, block-independent) |
| `experiments/` | Sweep and evaluation scripts (Stages 5, 6, and robustness check) |
| `tensor/block_map.csv` | Wavelength block definitions (35 blocks: named feature + continuum) |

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
analysis plan. One substantial correction was made while building the final
figures: a causal claim about the degenerate-rank mechanism was found to be
backwards — caught because a chart made immediately obvious what tables had
hidden for an entire stage. A standing rule was added requiring every causal
claim to be confirmed against a plot before being written down as resolved.
All corrections are documented in `results/RESEARCH_LOG.md`; the current
corrected understanding is in `results/FINDINGS.md`.

## References

Full citations in `report/summary.md` → References. Key:

- Hasegawa & Okada (2025). TARST: A Robust and Non-Iterative Tensor
  Decomposition Method with Automatic Thresholding. arXiv:2505.06203.
- Kim & You (2023). PCA, SVD, and Centering of Data. arXiv:2307.15213.
- Gu, Ding & Han (2011). On Trivial Solution and Scale Transfer Problems
  in Graph Regularized NMF. IJCAI 2011.
