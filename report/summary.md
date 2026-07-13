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

**Statistical significance (bootstrap 95% CIs, added 2026-07-04).** The
table above reports point estimates only. A subclass-level bootstrap
(resample which subclasses land in the rare/common groups, with
replacement, 1000 resamples per method x budget) checks whether each gap
is actually distinguishable from zero:

| n_params (~) | PCA | Tucker (global) | **Tucker (adaptive)** | Block-independent |
|---|---|---|---|---|
| 85k | -0.013 [-0.063, 0.035] | -0.007 [-0.054, 0.035] | **-0.029 [-0.062, 0.002]** | -0.023 [-0.075, 0.027] |
| 170k | +0.004 [-0.046, 0.046] | +0.007 [-0.033, 0.049] | **-0.029 [-0.057, -0.008]** | +0.008 [-0.038, 0.048] |
| 340k | +0.022 [-0.027, 0.067] | +0.025 [-0.014, 0.066] | **-0.025 [-0.045, -0.005]** | +0.027 [-0.017, 0.068] |
| 600k | +0.025 [-0.017, 0.065] | +0.025 [-0.018, 0.066] | **-0.031 [-0.047, -0.015]** | +0.025 [-0.019, 0.060] |
| 880k | +0.035 [-0.009, 0.079] | +0.033 [-0.008, 0.074] | **-0.027 [-0.042, -0.011]** | +0.033 [-0.005, 0.073] |

(bracket = 95% CI; **bold** = CI excludes zero. Source:
`results/bootstrap_gap_cis.csv`. Figure: `eval/fig9_bootstrap_gap_cis.png`.
Regenerated 2026-07-13 after a script/methodology mismatch was found and
fixed -- point estimates unchanged exactly, CI bounds shifted by
~±0.002-0.005 from a different RNG draw sequence, no significance verdict
changed. See `results/RESEARCH_LOG.md`.)

**This is where the headline claim needs to be read carefully.** PCA,
Tucker (global), and Block-independent's gaps are **not** distinguishable
from zero at *any* of the 5 budgets -- their point estimates trend from
roughly zero toward positive as budget grows, but the uncertainty
(21 rare and 11-21 common subclasses feeding each mean) is wide enough
that this trend does not clear statistical significance at any single
budget. Tucker (adaptive)'s gap **does** clear significance (CI excludes
zero) at 4 of 5 budgets -- every budget except the lowest (85k), where the
upper CI bound sits at essentially zero (+0.002). The part of the
headline claim that survives statistical testing is specifically: *Tucker
(adaptive) is the only one of the 4 methods whose rare-subclass gap is
reliably different from zero, and it is reliably negative.* The claim that
the other 3 methods' gaps *widen* with budget is a real pattern in the
point estimates but should be read as suggestive, not statistically
confirmed, given this sample size.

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

**Confirmed by direct intervention, not just inference (2026-07-04).**
Everything above establishes the degenerate-rank mechanism inferentially --
the energy-threshold-on-uncentered-data argument is *consistent with* the
observed pattern. A mean-centering control experiment tested it directly:
for the 6 confirmed-degenerate focus subclasses (`F9`, `F5`, `K1`, `A0`,
`G2`, `K7`), subtract each subclass's own mean spectrum before the
per-subclass rank search and Tucker fit, add it back after reconstruction.
Run at both the ~85k and ~340k budgets: **6/6 focus subclasses are
degenerate (wavelength-mode rank r2=1) uncentered, at both budgets; 0/6 are
degenerate centered, at both budgets** (r2 rises to 38-80 once centered).
Mean-centering eliminates the collapse completely and reproducibly (Figure
`eval/fig10_mean_centering_causal.png`; full ranks:
`results/task2_focus_subclass_ranks.csv`).

**This experiment's gap number must not be read as a re-test of Section
3's headline comparison -- the sign is opposite, for a specific, non-
contradictory reason.** Centering is not run at a matched parameter budget:
centered reconstructions cost 9-23x more parameters to reach the same
energy threshold (e.g. nominal "~85k" is 82,499 params uncentered vs.
1,933,528 centered), because a real per-subclass fit at adequate rank is
intrinsically more expensive to store than a degenerate rank-1 template
plus a shared mean is cheap. Because of this, the rare-minus-common gap
computed *within* this experiment comes out **positive** at both budgets
(+0.023 at ~85k, +0.015 at ~340k; `results/task2_mean_centering_results.csv`)
-- the opposite sign from Section 3's negative headline `tucker_adaptive`
gap. This is not a contradiction: Section 3's negative gap depends on
comparing rare and common subclasses at a *matched* budget, where the
singleton/near-singleton star-axis-exactness advantage protects rare
subclasses; this experiment does not hold budget fixed across the
rare/common split, so that protection is not operating the same way here.
**This experiment's only valid conclusion is the causal one: mean-centering
eliminates the degenerate rank-1 collapse.** The headline rare-vs-common
comparison is addressed separately, at matched budgets, with the bootstrap
CIs in Section 3.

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

## 5. Mechanism 2: per-subclass line-fidelity failure, with two distinct mechanisms for Na D and H-alpha

**(Correction 2026-07-03: an earlier version of this section stated that Tucker (adaptive) shows "roughly constant absolute bias (~0.47-0.75 A) across all 3 lines" and attributed H-alpha's severity to its small EW scale. This framing is retracted. Per-subclass analysis showed the population-mean biases are similar by coincidence, not because there is a single shared mechanism. The correct, more complex account follows.)**

Restricting to **non-degenerate** subclasses only (so Mechanism 1 cannot
be the explanation), Tucker (adaptive)'s equivalent-width reconstruction
for Ca II K, Na D, and H-alpha (at the ~340k headline budget) shows a
real, separate problem for 2 of the 3 lines:

| Line | PCA | Tucker (global) | Block-independent | **Tucker (adaptive)** |
|---|---|---|---|---|
| Ca II K (median %) | 32.76% | 31.67% | 21.72% | **25.80%** (not worse) |
| Na D (median %) | 27.22% | 25.30% | 26.30% | **48.33%** |
| H-alpha (median %) | 43.16% | 42.58% | 50.22% | **81.06%** |

Ca II K is not a separate problem: once degenerate subclasses are excluded,
Tucker (adaptive) is competitive or better on Ca II K, confirming the
original ~98% headline was Mechanism 1. Na D and H-alpha show a real,
independent problem, but it has different drivers per line.

**Na D: driven by per-subclass wavelength-mode rank.** Signed bias per
subclass spans −3.23 A to +1.02 A (n≥10); r(r2, NaD_bias) = 0.521.
K3 (r2 = 7 at this budget) has mean bias −3.23 A and 93% underestimation
rate; M5 (r2 = 54) has bias +0.39 A. With only 7 wavelength basis vectors
for the 100-pixel NaD block, the narrow doublet is poorly reconstructed.
The overall population-mean bias of −0.47 A is the average of this
heterogeneous distribution, not a characteristic value.

The apparent S/N-dependence of NaD bias was entirely a subclass-composition
artifact: K3 (high S/N ~25, low r2, large negative bias) dominates the
S/N>20 group; M5 (low S/N ~5, high r2, near-zero bias) is absent from
S/N>20. There is no true S/N effect. See `eval/fig_nad_bias_investigation.png`.

**H-alpha: driven by intrinsic line depth (EW_orig), not wavelength-mode
rank.** Partial correlation analysis (24 non-degenerate subclasses, n≥8):
r(EW_orig, Hα_bias) = −0.688, p<0.001 (strong); partial r(r2, Hα_bias |
EW_orig) = 0.174, p=0.416 (not significant); partial r(EW_orig, Hα_bias |
r2) = −0.655, p=0.001 (still highly significant). OLS coefficient on EW_orig
= −0.507, on r2 = 0.011 (effectively zero); R² with EW_orig alone = 0.473,
with both = 0.489 (r2 adds nothing). Hot A/F-type stars with deep intrinsic
H-alpha (EW_orig ~2–4 A) are systematically underestimated; cool M-type
stars with shallow H-alpha (EW_orig ~0.3–0.7 A) show near-zero or positive
bias. Tucker (adaptive)'s r2 raw correlation with H-alpha bias (0.324) was
a confound: high-r2 subclasses happen to be cool stars with shallow H-alpha.
See `eval/fig_nad_r2_vs_bias.png`.

**Why population-mean biases are similar across lines (by coincidence).** The
mean signed biases for Na D (−0.47 A), H-alpha (−0.74 A), and Ca II K
(−0.75 A) are numerically similar, but for unrelated reasons. Na D's mean
is pulled down by K3 (−3.23 A) and up by M4/M5/M6 (+0.4–1.0 A). H-alpha's
mean is pulled down by hot A/F stars (deep H-alpha, ~−2 A each) and up by
cool M stars (shallow H-alpha, near-zero). These are independent mechanisms
that produce similar averages by the particular subclass mix in this dataset.
The earlier "fixed absolute bite" framing was wrong. Figure
`eval/fig4_signed_error_bias.png` shows the full signed-bias distributions.

**Bottom line.** Ca II K's Mechanism 2 failure is the same root cause as
Mechanism 1 (Section 4) -- degenerate reconstruction, same story. Na D and
H-alpha are genuine, independent, line-fidelity problems, but the mechanism
differs per line: Na D is rank-limited (low r2 → poor narrow doublet
fidelity), H-alpha is physics-limited (intrinsic line depth per stellar type
determines how much absolute bias matters). The population means ended up
in the same ~0.5–0.75 A range by coincidence of this particular subclass
mix, not from a single shared mechanism.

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
- **The headline gap (Section 3) is only statistically significant for one
  of the four methods.** Bootstrap 95% CIs show PCA, Tucker (global), and
  Block-independent's rare-minus-common gaps are not distinguishable from
  zero at any of the 5 budgets tested; only Tucker (adaptive)'s gap clears
  significance (4 of 5 budgets). The widening-gap pattern for the other 3
  methods is a real trend in the point estimates but is not statistically
  confirmed at this sample size (21 rare, 11-21 common subclasses).
- **Uncertainty was quantified via subclass-level resampling only.** The
  bootstrap CIs above resample which subclasses land in each group, not
  individual stars within a subclass, so within-subclass star-to-star
  sampling noise is not separately quantified. A star-level bootstrap was
  attempted and abandoned after its projected runtime reached 2-3 hours
  (it requires recomputing full per-budget Tucker/HOSVD reconstructions on
  every resample); see `results/RESEARCH_LOG.md`, entry dated 2026-07-04.
  Subclass-level resampling is a defensible choice for a subclass-grouped
  comparison (there are only 11-21 common and 21 rare subclasses feeding
  each mean, versus 2220 stars) but this is a disclosed gap, not a
  resolved one.

## 8. Future work

- **A true block-rank-varying 3-way Tucker decomposition**: shared core
  tensor and factor matrices across all 35 blocks (unlike
  block-independent compression), but with per-block rank allocation
  *within* that shared structure, rather than one fixed rank for the whole
  block mode (as in Tucker (global)) or fully independent per-block models
  (as in block-independent compression). Motivated directly by both this
  project's renaming decision and the gap between the two existing
  block-aware methods.
- **A production rank-selection rule that mean-centers per-subclass data
  before computing the energy threshold, integrated into the compression
  pipeline itself.** The causal mechanism is now confirmed (Section 4,
  2026-07-04): a mean-centering control experiment showed centering
  eliminates the degenerate-flat-line failure mode completely (6/6 focus
  subclasses degenerate uncentered -> 0/6 centered, at two budgets). What
  remains future work is turning this into a usable rule -- centering as
  tested costs 9-23x more parameters to reach the same energy threshold, so
  a production version would need either an adjusted threshold calibrated
  for centered data or a budget-aware variant, to preserve the genuine
  star-axis-insulation benefit for small subclasses without the
  parameter-cost penalty observed in the control experiment. An
  alternative, untested here: impose a minimum rank scaled to population
  size instead of (or alongside) centering.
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
