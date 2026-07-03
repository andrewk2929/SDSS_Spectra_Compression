# Tucker Decomposition vs. PCA for SDSS Stellar Spectra Compression

Every number below traces to a file under `results/`, `data/`, or `tensor/`.
The full chronological reasoning, including the bugs found and the
corrections made along the way, is in `results/RESEARCH_LOG.md`;
`results/FINDINGS.md` is the current-understanding source of truth this
summary is built from. Figures are in `eval/`.

## 1. Research question

For a fixed parameter budget, does Tucker decomposition reconstruct SDSS
stellar spectra more accurately than PCA -- and, more specifically, does
*rank allocation strategy* (global, adaptive per-subclass, or
block-independent) matter most for underrepresented spectral subclasses,
and by what mechanism? This project does not find that "Tucker beats PCA"
in any simple sense; it finds two specific, mechanistically-explained
effects, detailed in Sections 4 and 5. One of those findings turned out to
be methodological rather than astronomical: relative Frobenius error, the
standard aggregate reconstruction-error metric used throughout the tensor-
compression literature, cannot reliably detect a degenerate (flat-line,
structureless) reconstruction when the underlying data isn't mean-centered
-- a finding with implications beyond this dataset, detailed in Section 4.

## 2. Data and methods

**Data**: 3000 SDSS DR17 stellar spectra (`CLASS='STAR'`, populated
`SUBCLASS`), reduced to **2220 stars across 46 base spectral-type
subclasses** (e.g. `F9`, `K5`, `G2`) after excluding non-stellar/exotic
classes, ambiguous template matches, spectra with too many bad pixels, and
spectra with S/N below 1.0 (table and exact counts: `results/FINDINGS.md`
Section 1). Two real, previously-undetected data-quality issues were found
and fixed during this project: uncorrected night-sky emission residuals
(masked at 5577.34/6300.30/6363.78 A) and a per-star normalization
instability at very low S/N (S/N>=1.0 floor) -- full account in
`results/RESEARCH_LOG.md`. Spectra are resampled onto a shared 3835-7530 A
grid and split into 35 wavelength blocks (4 named absorption-feature blocks
-- Ca II K/H, H-beta, Na D, H-alpha -- plus 31 continuum blocks).

**Methods compared**, at 5 matched parameter budgets (~85k/170k/340k/600k/
880k stored values), full 2220-star dataset:
- **PCA** (`methods/pca_baseline.py`): standard truncated SVD on the
  flattened (star x wavelength) matrix. The Eckart-Young-optimal rank-k
  approximation for this matrix, used as the baseline.
- **Tucker (global)** (`methods/tucker_global.py`): one shared 3-way
  Tucker decomposition (SVD-init, deterministic) across the whole dataset,
  with the rank search corrected mid-project after a bug was found (see
  `results/RESEARCH_LOG.md`, "Stage 5 kickoff" entry) to use an
  equal-rank-per-mode family rather than an unconstrained grid search that
  produced degenerate rank tuples.
- **Tucker (adaptive)** (`methods/tucker_adaptive.py`): an independent
  Tucker decomposition per spectral subclass, with per-subclass rank
  chosen by an HOSVD energy threshold.
- **Block-independent compression** (`methods/block_independent.py`): an
  independent truncated SVD per wavelength block. **This is explicitly not
  Tucker decomposition** -- it was originally implemented and named as
  "block-wise Tucker," but on review there is no shared core tensor or
  shared factor matrix coupling the 35 blocks together, just 35 separate
  per-region compressions. It was renamed to avoid misrepresenting it; the
  method itself was kept as implemented, since it's a legitimate baseline
  on its own terms. A true block-rank-varying 3-way Tucker (shared
  structure across blocks, with per-block rank allocation *within* that
  shared structure) is a harder, unimplemented extension -- see Section 8.

All 4 methods' parameter counts were verified by hand against their
formulas before any sweep was trusted (`results/RESEARCH_LOG.md`, Stage 4
entry). The matched-budget sweep was logged in full
(`results/sweep_results.csv`, `results/per_subclass_results.csv`) per
`performance-tracking-spec.md`, including every intermediate budget, not
just endpoints.

## 3. Headline empirical pattern

Splitting subclasses into "rare" (<20 stars, 21 of 46 subclasses, 112
stars total) and "common," and tracking the gap in mean relative Frobenius
error between them across the budget sweep: **Tucker (adaptive) is the
only one of the 4 methods whose rare-subclass disadvantage does not widen
as budget increases.** The other 3 methods all show the same pattern: rare
and common subclasses start roughly comparable at the lowest budget, then
rare subclasses fall increasingly behind as more budget becomes available
(Figure `eval/fig3_headline_gap.png`):

| n_params (~) | PCA | Tucker (global) | **Tucker (adaptive)** | Block-independent |
|---|---|---|---|---|
| 85k | -0.0132 | -0.0073 | **-0.0293** | -0.0227 |
| 170k | +0.0038 | +0.0075 | **-0.0290** | +0.0075 |
| 340k | +0.0223 | +0.0255 | **-0.0247** | +0.0270 |
| 600k | +0.0247 | +0.0248 | **-0.0309** | +0.0247 |
| 880k | +0.0348 | +0.0332 | **-0.0267** | +0.0332 |

**Negative = rare subclasses reconstruct better than common ones; positive
= rare subclasses do worse.**

(gap = mean rare-subclass relative Frobenius error minus mean
non-degenerate-common-subclass error; "common" = every subclass with >=20
stars that is not a degenerate reconstruction at that budget -- see Section
4 for why that qualifier matters and is not optional. Source:
`results/sweep_results.csv` + `results/per_subclass_results.csv` +
`results/degenerate_subclass_analysis.csv`.)

This pattern is consistent with a "rich get richer" dynamic for the other
3 methods: a basis fit by least-squares over (or within a block across)
the whole dataset increasingly specializes toward the populous subclasses
as more budget lets it fit them better, leaving rare subclasses relatively
further behind. Tucker (adaptive) does not show this because each subclass
gets an independent decomposition -- there is no shared basis for the
common subclasses to capture a growing share of.

**Robustness**: this pattern was re-verified on a stricter S/N>=2.0 subset
(1945 stars, independently re-deriving which subclasses count as
"non-degenerate common" for that subset) and replicates cleanly, if
anything more starkly (Tucker (adaptive) gap -0.013 to -0.019 throughout;
the other 3 methods widen from about +0.02 to +0.045-0.047). Source:
`results/sweep_results_robustness_sn2.csv` +
`results/per_subclass_results_robustness_sn2.csv` +
`results/degenerate_subclass_analysis_robustness_sn2.csv`.

## 4. Mechanism 1: population-blind rank selection produces degenerate, flat-line reconstructions for some large subclasses -- and a metric that can't detect it

### Prior work context

Cumulative-energy-threshold rank selection for HOSVD and Tucker
decomposition is standard practice across applied tensor decomposition
(e.g., Clark 2026 uses a 99.99% cumulative-variance threshold in
demographic mortality modeling; Gopalan & Wikle 2021 in
spatio-temporal environmental emulation; Wang et al. 2020 in MRI
denoising), and is what we used here. The fragility of this approach is
also a recognized issue: the threshold is an analyst-chosen hyperparameter,
results depend on it, and it does not adapt to noise. Recent work has
proposed remedies, including noise-aware automatic thresholding based on
the Marchenko-Pastur distribution (Hasegawa & Okada 2025 -- TARST), though
the domain-specific failure modes that motivate such remedies can vary.

Our finding in Section 4 is an empirical case study, not a new theorem:
we demonstrate a *specific* failure mode of standard energy-threshold
selection -- that it is blind to subclass population size, and that on
per-subclass uncentered data this produces degenerate rank-1
reconstructions for some (not all) large subclasses -- in a domain, and
with a diagnostic approach (feature-level equivalent-width measurement
catching what aggregate error metrics missed), that is new to stellar
spectra compression. The failure mechanism itself (energy thresholds
applied to uncentered data can collapse to the DC direction) is
consistent with the known class of rank-selection fragility problems;
we do not claim to have discovered a previously unknown phenomenon.

Per-subclass HOSVD energy-threshold rank selection does not know or care
how many stars are in a subclass. For a genuinely small subclass, the
forced-low star-axis rank happens to be mathematically exact (a rank equal
to a subclass's star count loses zero information on that axis) --
harmless by construction. For **some, not all, large subclasses**
specifically `F9` (282 stars), `F5` (180), `K1` (128), `A0` (113), `G2`
(57), and `K7` (43) -- the *same* energy threshold also produces a
degenerate rank (wavelength-mode or block-mode rank <=1), but for them it
is not exact: the reconstruction collapses to a single shared flat
template with no real spectral structure for every star in that subclass.
(`M5`, `K3`, `K5`, and most other large subclasses are never or rarely
degenerate -- this is not simply "common subclasses fail.") Across the
whole dataset, the fraction of stars behind a degenerate reconstruction
ranges from 65.8% at the lowest budget down to 29.2% at the highest
(`results/degenerate_subclass_analysis.csv`). Figure
`eval/fig5_degenerate_constant_error.png` shows this directly: these
subclasses' error is flat across the entire budget sweep (the
reconstruction literally doesn't change once degenerate) and sits below
every non-degenerate subclass's declining curve.

**This was originally misattributed as the cause of Section 3's pattern.
It is not -- it is closer to the opposite.** Degenerate reconstructions
score *deceptively well* on relative Frobenius error: this dataset is
normalized but never mean-centered, so the metric's squared-error budget is
dominated by how well a reconstruction matches each star's mean/DC flux
level, not by whether real line or continuum structure is captured. A flat
line that matches the dominant (uncentered) DC direction -- exactly what a
degenerate rank-1 HOSVD fit is biased toward producing for a
low-coefficient-of-variation subclass -- scores well despite carrying zero
real information. Direct evidence: `F9`'s relative Frobenius error is
*exactly* 0.1298 at every one of the 5 budgets, and that constant value is
*lower* than `M5`'s (0.36 down to 0.20, a genuinely-compressed subclass
that improves with budget as expected). Mixing degenerate and
non-degenerate subclasses into one "common" average (the original
analysis) understates rather than explains the rare-subclass advantage --
correcting for this, as done in Section 3, makes the finding *stronger*
and more consistent, not weaker.

### An associated diagnostic observation: relative Frobenius error on uncentered data can mask a degenerate reconstruction

It is well established that omitting mean-centering before SVD or PCA
causes the first component to primarily reflect the data mean rather than
variance structure (e.g., Kim & You 2023), and that trivial or degenerate
solutions in matrix factorization are a recognized concern (Gu et al.
2011). To our knowledge, however, the specific causal chain we observed
here -- that relative Frobenius reconstruction error on *uncentered* data
can actively *reward* a degenerate/flat-line reconstruction (by giving high
marks for predicting the DC/mean level alone, which dominates the
squared-norm budget) -- has not been previously formalized as a distinct
failure mode or a practical diagnostic recommendation in the tensor
decomposition literature. We flag it here as a practical observation with
potential relevance beyond this dataset: **relative Frobenius error on
uncentered data cannot be relied on to detect a degenerate/flat-line
reconstruction.** A structure-sensitive metric is required. This is
exactly what happened here: equivalent width (Section 5) caught the
`F9`/`F5` degenerate-rank failure, via a clearly bad Ca II K result, that
the aggregate RMSE-based sweep alone did not and could not flag. Anyone
evaluating a tensor- or matrix-compression method by aggregate
reconstruction error alone, on uncentered data, should treat a
suspiciously-good score with the same scrutiny as a suspiciously-bad one.

Figure `eval/fig2_per_subclass_degenerate.png` shows this directly: at the
~340k headline budget, degenerate subclasses (red) have visibly *lower*
error than most non-degenerate ones (blue), with the rare-subclass mean
(dashed line) sitting below the non-degenerate-common mean (dotted line).

Having ruled out Mechanism 1 as an explanation for Section 3's actual
finding, a separate controlled test was run to confirm what *does* explain
the non-degenerate-subclass side of the rare-class advantage -- specifically
testing, and ruling out, an alternative explanation that rare subclasses
might simply have intrinsically simpler spectra (a different question from
the degenerate-rank discussion above, not a re-statement of it). Forcing
the star-axis rank to be mathematically exact for both rare and common
subclasses alike (removing the star-axis effect for everyone) and sweeping
wavelength/block rank from 1-20 showed `F9` and `F5` are actually the
*most* wavelength-compressible subclasses tested -- more compressible than
5 sampled rare subclasses (`A9`, `F6`, `A1`, `B5`, `A5`), not less (Figure
`eval/fig6_k_sweep_compressibility.png`; raw sweep:
`results/star_axis_k_sweep.csv`). Rare subclasses are not intrinsically
simpler spectra; this dataset's rare population is mostly hot A/B-type
stars (only 6/112 rare stars are M-type), not smooth low-complexity M
dwarfs. The rare-class advantage is attributable to the star-axis
insulation mechanism specifically (full table: `results/FINDINGS.md`
Section 2).

## 5. Mechanism 2: systematic, fixed-size amplitude underestimation, independent of Mechanism 1

Restricting to **non-degenerate** subclasses only (so Mechanism 1 cannot
be the explanation), Tucker (adaptive)'s equivalent-width reconstruction
for Ca II K, Na D, and H-alpha (at the ~340k headline budget) shows a
real, separate problem for 2 of the 3 lines:

| Line | PCA | Tucker (global) | Block-independent | **Tucker (adaptive)** |
|---|---|---|---|---|
| Ca II K (median %) | 32.76% | 31.67% | 21.72% | **25.80%** (not worse) |
| Na D (median %) | 27.22% | 25.30% | 26.30% | **48.33%** |
| H-alpha (median %) | 43.16% | 42.58% | 50.22% | **81.06%** |

Ca II K is *not* a separate problem -- once degenerate subclasses are
excluded, Tucker (adaptive) is competitive with (better than 2 of 3)
methods on this line, confirming the original ~98% Ca II K failure was
Mechanism 1, not a Ca-II-K-specific issue. Na D and H-alpha, however, show
a real, independent problem that survives exclusion of degenerate
subclasses entirely.

Checking error *direction*, not just magnitude (`results/RESEARCH_LOG.md`,
"H-alpha mechanism resolved" entry): Tucker (adaptive) shows a systematic,
one-directional bias toward *underestimating* line depth on all 3 lines,
while the other 3 methods are unbiased (signed error centered near zero,
~50/50 split between over- and under-estimation):

| Line | Tucker (adaptive) mean signed error | mean true EW | % of true line strength recovered |
|---|---|---|---|
| Ca II K | -0.75 A | 6.44 A | 88.3% |
| Na D | -0.47 A | 3.16 A | 85.0% |
| H-alpha | -0.74 A | 1.25 A | **40.7%** |

The absolute bias is roughly **constant** across all 3 lines (~0.47-0.75
A -- Ca II K and H-alpha are nearly identical at -0.75/-0.74 A, Na D
somewhat lower at -0.47 A; "roughly constant" is fair, not exact, see
Figure `eval/fig7_mechanism2_scale_dependence.png`) -- H-alpha is not a
mechanistically special case, it simply has the smallest intrinsic
equivalent width of the 3 required lines in these spectra, so the same
fixed-size absolute underestimation removes a much larger fraction of it.
Tucker (adaptive) recovers under half the true H-alpha line strength on
average, while every other method is essentially unbiased on every line.
Figure `eval/fig4_signed_error_bias.png` shows the underlying distributions
directly: Tucker (adaptive)'s distribution (green) is visibly shifted
negative relative to the other 3 methods' zero-centered distributions, most
visibly for H-alpha.

Plausible mechanism (consistent with the evidence, not independently
re-verified beyond it): a low-rank wavelength-mode basis acts like a
low-pass filter, attenuating sharp/deep features by a roughly fixed
absolute amount regardless of which line -- consistent with most
non-degenerate subclasses receiving a within-block rank well below Tucker
(global)'s shared r2=71 at the same budget.

## 6. What did NOT hold up

Two previously-reported findings, from before a data-contamination bug was
found and fixed (uncorrected sky-line residuals + low-S/N normalization
blowups), turned out to be substantially artifacts of that contamination,
not genuine method differences -- reported here with equal prominence to
the positive findings, not as a footnote. Figure
`eval/fig8_contamination_before_after.png` shows both directly.

**"PCA dominates the global comparison"** -- did not hold up. Before the
fix, PCA's relative Frobenius error ranged 0.167 (low budget) down to
0.029 (high budget), apparently dominating every other method. After the
fix, PCA and Tucker (global) are nearly tied at every budget (e.g. at 880k:
0.172 vs 0.167 -- Tucker (global) actually edges ahead). The original gap
was likely PCA's SVD capturing the energy of a handful of extreme
contaminated pixels (the fastest way to reduce squared error under that
metric), not genuinely superior reconstruction of real spectral structure.

**"Block-independent compression fails rare subclasses worst"** -- did not
hold up. Before the fix, its rare-minus-common gap (+0.145 to +0.172) was
roughly double every other method's. After the fix, it tracks PCA/Tucker
(global) closely and is not distinguishable from them as a uniquely bad
performer for rare subclasses (full numbers: `results/FINDINGS.md` Section
3).

Net effect on the global sweep: before the fix, the 4 methods spanned
relative Frobenius error 0.028-0.632 across the budget range; after, they
cluster in 0.17-0.29. Most of that spread was contamination, not real
method-to-method difference.

## 7. Limitations

- **This was an iterative, exploratory investigation, not a single
  pre-registered test.** Numbers in this summary reflect the result of
  multiple rounds of checking, correcting, and re-checking (documented in
  full in `results/RESEARCH_LOG.md`) -- including one substantial
  correction made *while building this report's own figures* (Mechanism
  1's role in Section 3's pattern was initially mischaracterized as
  causal when it is closer to the opposite; see `results/RESEARCH_LOG.md`,
  2026-06-28). A standing rule was added afterward (`results/FINDINGS.md`
  introduction) requiring every causal claim to be checked against an
  actual plot, not just a table, and every existing claim in this document
  was retroactively audited against that rule (all held up; see
  `results/FINDINGS.md` for the per-claim audit results). Readers should
  weigh this as exploratory evidence refined under scrutiny, not a single
  confirmatory experiment.
- **Sample sizes for several subclasses used in mechanism-confirmation
  tests were small.** The controlled wavelength-domain-compressibility test
  (Section 4) used 4 common and 5 rare subclasses (8-17 stars in the
  smaller rare subclasses), not all 46 -- not yet verified to generalize.
- **The contaminated-data comparison (Section 6) could not be fully
  re-verified under the corrected "non-degenerate-common" definition.**
  The contaminated tensor was overwritten during the Stage 2 fix; a proxy
  for identifying its degenerate subclasses (cross-budget error variance)
  did not reproduce a reliable signature, likely because the contamination
  itself distorted per-subclass statistics unpredictably. This does not
  affect any current claim (that dataset is already superseded for the
  contamination itself), but the comparison's exact magnitude should be
  read with that caveat.
- **Block-independent compression's rank-allocation strategy (uniform rank
  per block) and Tucker (global)'s rank-search strategy (equal rank per
  mode) were both defensible interpretive choices, not the only possible
  ones, and not spec-mandated.** A different choice for either could
  plausibly shift Section 6's exact numbers; not expected to change the
  qualitative conclusions, but not stress-tested against alternatives.
- **H-alpha's amplitude-underestimation mechanism (Section 5) is
  consistent with the evidence but not independently re-verified** beyond
  the signed-error and absolute-EW-scale analysis presented.

## 8. Future work

- **A true block-rank-varying 3-way Tucker decomposition**: shared core
  tensor and factor matrices across all 35 blocks (unlike
  block-independent compression), but with per-block rank allocation
  *within* that shared structure, rather than one fixed rank for the whole
  block mode (as in Tucker (global)) or fully independent per-block models
  (as in block-independent compression). Motivated directly by both this
  project's renaming decision and the gap between the two existing
  block-aware methods.
- **A rank-selection rule that explicitly accounts for subclass population
  size**, directly motivated by Mechanism 1: since the failure mode is
  specifically that the energy threshold is blind to population size and
  data centering, a rule that either mean-centers per-subclass data before
  computing the energy threshold, or imposes a minimum rank scaled to
  population size, would plausibly eliminate the degenerate-flat-line
  failure mode while preserving the genuine star-axis-insulation benefit
  for small subclasses. Not built or tested here.
- **A structure-sensitive diagnostic for degenerate reconstructions**,
  usable during a sweep rather than only after the fact via equivalent
  width -- e.g. flagging any per-subclass (or per-block) decomposition
  whose wavelength-mode or block-mode rank is at or near 1, automatically,
  rather than relying on a downstream feature-level check to catch it.
- **Investigate Mechanism 2's root cause directly** (Section 5) by
  inspecting the actual within-block wavelength-mode basis vectors for
  non-degenerate subclasses, rather than inferring a low-pass-filter
  explanation from aggregate symptoms.

## References

Clark, S. J. (2026). "Multi-dimensional Mortality (MDMx): Sex-Age-Specific
  Model Life Tables, Fitting, Prediction from Summary Mortality Indicators,
  and Forecasting." arXiv:2603.20518.

Gopalan, G., & Wikle, C. K. (2021). "A higher-order singular value
  decomposition tensor emulator for spatio-temporal simulators." Journal of
  Agricultural, Biological, and Environmental Statistics, 27(1).
  arXiv:2010.03985.

Gu, Q., Ding, C., & Han, J. (2011). "On Trivial Solution and Scale
  Transfer Problems in Graph Regularized NMF." Proceedings of the
  International Joint Conference on Artificial Intelligence (IJCAI 2011),
  pp. 1288-1293.

Hasegawa, H., & Okada, Y. (2025). "A Robust and Non-Iterative Tensor
  Decomposition Method with Automatic Thresholding." arXiv:2505.06203.

Kim, D., & You, K. (2023). "PCA, SVD, and Centering of Data."
  arXiv:2307.15213.

Wang, L., Xiao, D., Hou, W. S., Wu, X. Y., & Chen, L. (2020). "A Modified
  Higher-Order Singular Value Decomposition Framework With Adaptive
  Multilinear Tensor Rank Approximation for Three-Dimensional Magnetic
  Resonance Rician Noise Removal." Frontiers in Oncology, 10.
  PMC7518100.
