# Findings (current understanding -- overwritten as understanding improves)

This document reflects the *current, corrected* state of understanding only.
It is not a history -- see `results/RESEARCH_LOG.md` for the chronological
record of bugs, dead ends, and in-the-moment reasoning that backs up every
claim here. If a future result contradicts something below, this file gets
overwritten (with a flag to the user), not appended to.

Last updated: 2026-07-12, after completing the write-up of the
pre-publication verification round's bootstrap CIs (Task 1) and
mean-centering causal test (Task 2), and fixing a stale contradiction in
Section 7 left over from the 2026-07-03 Mechanism 2 retraction.

## Standing rule: no causal/mechanistic claim without a plot

**Added 2026-06-28, after a table-only analysis produced a backwards
causal claim that survived multiple rounds of review until a chart made it
immediately obvious.** The original version of Section 2 below claimed
degenerate (flat-line) subclasses *caused* the common-subclass-does-worse
pattern, based entirely on tables of per-subclass error values. Building
Stage 7's bar chart (`eval/fig2_per_subclass_degenerate.png`) made the
actual relationship -- degenerate subclasses score *lower*, not higher --
visually obvious within seconds, despite the same information having been
sitting in tables for an entire stage without the error being caught.
Tables of aggregated or per-row numbers can hide a backwards correlation
that a simple plot of the actual relationship (error vs. the variable the
causal claim is about -- budget, rank, line, whatever it is) will not.

**Going forward, any causal or mechanistic claim added to this document
must be accompanied by an actual plot of the relationship it asserts,
before being written down as resolved.** A table of summary statistics is
not sufficient on its own, no matter how carefully checked, because the
failure mode here was not arithmetic error -- the numbers were all
correct -- it was a correct table supporting an incorrect causal
narrative that a visual would have made obviously wrong immediately. This
applies retroactively too: see the audit below for which existing claims
in this document already had a supporting plot and which needed one built
before this rule could be considered satisfied.

### Retroactive audit (2026-06-28): every mechanism claim checked against an actual plot

Went through every causal/mechanistic claim in this document and
`report/summary.md` and confirmed each one against a plot, building one
where none existed. Results:

1. **Mechanism 1's core claim** (degenerate subclasses have constant,
   budget-invariant error, lower than non-degenerate subclasses) --
   previously table-only (the exact table that hid the original backwards
   claim). Built `eval/fig5_degenerate_constant_error.png`: error vs.
   budget for `F9,F5,K1,A0,G2,K7` (degenerate) vs. `M5,K3,K5`
   (non-degenerate). **Confirmed**: the degenerate subclasses' lines are
   flat (two transition out of degeneracy at higher budgets and drop
   further) and sit visibly below every non-degenerate subclass's
   declining curve at every budget. Claim holds.
2. **Star-axis-insulation k-sweep claim** (with the star-axis confound
   removed, `F9`/`F5` are *more* wavelength-compressible than every rare
   subclass tested) -- previously table-only, and the underlying sweep had
   never been saved to a CSV (recomputed and saved to
   `results/star_axis_k_sweep.csv`). Built
   `eval/fig6_k_sweep_compressibility.png`: error vs. rank k, common
   (`F9,F5,K3,M5`) vs. rare (`A9,F6,A1,B5,A5`). **Confirmed**: `F9` and
   `F5`'s curves (the two lowest blue lines) sit below every rare
   subclass's curve at every k. `K3` and `M5` (the two highest blue lines)
   sit above most rare curves, consistent with "only K3 and M5 are
   comparably or more expensive than the rare group" as already stated.
   Claim holds exactly as described.
3. **Mechanism 2's scale-dependence claim** (absolute EW bias is roughly
   constant across lines; H-alpha's smaller intrinsic scale, not a special
   mechanism, explains its larger % error) -- previously a 3-row table.
   Built `eval/fig7_mechanism2_scale_dependence.png` (bias in A vs. %
   recovered, per line). **Confirmed at the time, with a minor nuance**: Ca
   II K and H-alpha's absolute bias is nearly identical (-0.75A, -0.74A);
   Na D's is somewhat lower (-0.47A) -- "roughly constant" is fair but Na D
   is not identical to the other two. **This verdict itself was later
   retracted (2026-07-03, see Section 5) once per-subclass analysis showed
   the population-mean biases are similar by coincidence, driven by two
   different mechanisms, not one shared "roughly constant absolute bite."**
   Left here unedited as a historical record of what this 2026-06-28 audit
   pass found at the time -- Section 5 has the current, corrected account.
4. **Section 3 / Section 6 contamination-artifact claims** ("PCA
   dominance" and "block_independent fails rare worst" did not survive the
   contamination fix) -- previously table-only (before/after tables).
   Built `eval/fig8_contamination_before_after.png` (two panels: PCA
   error before/after plus tucker_global for reference; block_independent's
   rare-minus-common gap before/after). **Confirmed**: PCA's BEFORE curve
   sits far below its AFTER curve, which tracks tucker_global closely;
   block_independent's BEFORE gap (~0.14-0.17) sits far above its AFTER
   gap (~0.07-0.08). Both claims hold visually.
5. **Section 3's headline gap pattern and Section 5's signed-bias claim**
   already had supporting figures from Stage 7 (`fig3_headline_gap.png`,
   `fig4_signed_error_bias.png`) before this audit -- re-reviewed, both
   still hold.

No claim was found to be wrong on this pass (unlike the original
degenerate-rank claim, which prompted this rule). All 8 figures referenced
in this document are listed with their claims in the source-of-truth index
(Section 6).

---

## 1. Dataset, current state

**2220 stars, 46 base-type subclasses** (e.g. `F9`, `K5`, `G2` -- letter +
subtype digit), S/N range 1.02-92.6.

Source: `data/processed_spectra.npz` (current file on disk). Built by
`data/preprocess.py` from `data/manifest.csv` (3000 raw SDSS DR17 query
results). Exclusions, with exact counts (`data/excluded_subclasses.csv`,
780 rows total):

| Reason | Count |
|---|---|
| Non-stellar/exotic physical class (WD, CV, Carbon, L/T dwarfs) | 274 |
| Ambiguous SDSS template match (e.g. `F3/F5V`) | 240 |
| Too many bad pixels (and_mask + sky-line, >30%) | 170 |
| S/N below 1.0 | 88 |
| No resolved spectral subtype digit (e.g. bare `O`) | 7 |
| Insufficient wavelength coverage | 1 |

Two cleaning steps are applied before normalization (in addition to the
exclusions above): (1) known night-sky emission residuals at 5577.34,
6300.30, 6363.78 A are masked and interpolated over -- `and_mask` doesn't
catch these; (2) the S/N>=1.0 floor removes stars where per-star median-flux
normalization is unreliable. Full reasoning: `results/RESEARCH_LOG.md`,
2026-06-28 entry ("Major data-quality bug found...").

Tensor: `tensor/spectral_tensor.npz`, shape `(2220, 100, 35)` -- 35 wavelength
blocks (4 named absorption-feature blocks + 31 continuum blocks), built by
`tensor/build_tensor.py`. Block map: `tensor/block_map.csv`.

---

## 2. Headline finding: tucker_adaptive is the only method whose rare-subclass advantage doesn't widen with budget

**This section was substantially rewritten on 2026-06-28 to fix a real
error in earlier reasoning here -- not just reworded.** The original
version of this section claimed the degenerate (flat-line) rank issue for
`F9`/`F5` was *why* "common" subclasses looked bad. Building Stage 7's
figures exposed that this is backwards: degenerate subclasses actually have
*lower*, budget-invariant error, which *pulls the mixed "common" average
down*, masking rather than causing the disadvantage. See the full
correction trail in `results/RESEARCH_LOG.md`, entry dated 2026-06-28
("Correcting Section 2: degenerate rank suppresses, not drives, the
common-subclass error").

### Why relative Frobenius error can't be trusted to detect a degenerate reconstruction

This dataset is normalized to a median flux of ~1 per star but never
mean-centered (Tucker methods don't center; see Section 1 / the original
PCA-vs-Tucker asymmetry note). Relative Frobenius error is computed on this
uncentered data, so the squared-error budget is dominated by however well a
reconstruction matches the *mean/DC flux level* -- a real absorption line
or continuum shape is a small fraction of the total squared "energy" by
comparison. A flat-line reconstruction that gets the mean level right
(which is easy -- it's exactly what a degenerate rank-1 HOSVD fit to
uncentered data is mathematically biased toward producing, see Section 2's
mechanism below) scores *deceptively well* on relative Frobenius error
despite containing zero spectral information. Direct evidence: `F9`
(282 stars, flat-line at every budget) has *constant* error of 0.1252 at
every single budget, while `M5` (178 stars, never degenerate, real
structure) has error ranging 0.363 down to 0.197 -- the degenerate
subclass scores *better* than the genuinely-compressed one.

**An associated diagnostic observation**: relative Frobenius error (or any
aggregate pixelwise metric like it) is not a reliable diagnostic for
detecting degenerate/flat-line reconstructions when the underlying data
isn't centered. Adjacent prior work establishes that omitting centering
causes SVD/PCA components to reflect the data mean rather than variance
structure (Kim & You 2023, arXiv:2307.15213), and that trivial/degenerate
solutions in factorization are a recognized concern (Gu et al., IJCAI
2011) -- but to our knowledge the specific causal chain here (DC
dominance of the uncentered Frobenius norm masking degenerate
reconstructions by rewarding mean-level fidelity) has not been previously
formalized as a distinct failure mode in the tensor decomposition
literature. This is why Stage 6's equivalent-width check caught the
`F9`/`F5` degenerate-rank problem (via the Ca II K result, Section 5)
that Stage 5's own RMSE-based sweep did not flag -- equivalent width is
computed on a continuum-normalized, line-core-localized basis and is
specifically sensitive to the structure a flat line is missing. A
structure-sensitive metric is necessary to catch this class of failure;
an aggregate reconstruction-error metric alone is not sufficient.

### Corrected headline numbers: "common" redefined as non-degenerate, large (n>=20) subclasses, not the original fixed 4-subclass list

The original `F9/M5/F5/K3` "common" group mixed two degenerate members
(`F9`, `F5`, both budget-invariant ~0.12 error) with two non-degenerate
ones (`M5`, `K3`, which improve substantially with budget) -- averaging
them together produced a misleading composite. Recomputed "common" as
*every* subclass with >=20 stars that is **not** degenerate (wavelength-mode
or block-mode rank <=1) at that specific budget -- membership drawn from
`results/degenerate_subclass_analysis.csv`, ranges from 11 subclasses at
the lowest budget to 21 at the highest (e.g. `M5,M4.5,M1,M3,M4,M6,F8,G0,G8,
K0,A4` at 82,499 params; adding `F0,F2,K5,A2,G4,K3,M0,M2` by 814,750 --
full list per budget in that CSV). Applied this *same* corrected grouping
to all 4 methods for a fair comparison:

| n_params (~) | pca gap | tucker_global gap | **tucker_adaptive gap** | block_independent gap |
|---|---|---|---|---|
| 85k | -0.0132 | -0.0073 | **-0.0293** | -0.0227 |
| 170k | +0.0038 | +0.0075 | **-0.0290** | +0.0075 |
| 340k | +0.0223 | +0.0255 | **-0.0247** | +0.0270 |
| 600k | +0.0247 | +0.0248 | **-0.0309** | +0.0247 |
| 880k | +0.0348 | +0.0332 | **-0.0267** | +0.0332 |

(gap = mean rare-subclass relative Frobenius error minus mean non-degenerate-common error; source: `results/sweep_results.csv` + `results/per_subclass_results.csv` + `results/degenerate_subclass_analysis.csv`, n_stars=2220)

**This is a cleaner, stronger, and different pattern than originally
reported.** `pca`, `tucker_global`, and `block_independent` all show the
*same* behavior: rare subclasses start roughly tied with (or slightly
better than) common ones at the lowest budget, then become **increasingly
worse** as budget grows -- the gap widens from about -0.01/+0.01 up to
+0.03/+0.035. This is consistent with a "rich get richer" dynamic: as more
budget becomes available to a *shared* basis fit by least-squares over the
whole dataset, that shared model increasingly specializes toward the
populous subclasses, leaving rare ones relatively further behind.
`tucker_adaptive` is the only method that does **not** show this widening
-- its gap stays consistently negative (rare *better* than common) across
the entire budget range, in a tight band (-0.025 to -0.031), with no clear
trend. There is no crossing point for `tucker_adaptive` in this corrected
view; it simply never develops the other 3 methods' widening disadvantage,
because each subclass gets an independent decomposition, so there's no
shared-basis population effect for the common subclasses to benefit from
as budget grows.

### Statistical significance: bootstrap 95% CIs on the headline gap (2026-07-03/04, pre-publication verification Task 1)

The table above reports point estimates only. Ran a subclass-level bootstrap
(resample the set of rare subclasses and the set of non-degenerate-common
subclasses with replacement, 1000 resamples per method x budget, recomputing
the mean gap each time; percentile 95% CI) to check whether each gap is
actually distinguishable from zero, not just numerically negative or
positive. Subclass-level (not star-level) resampling was used deliberately
-- see the limitation note below and `results/RESEARCH_LOG.md`, entry dated
2026-07-04.

| n_params (~) | pca | tucker_global | **tucker_adaptive** | block_independent |
|---|---|---|---|---|
| 85k | -0.013 [-0.063, 0.035] | -0.007 [-0.054, 0.035] | **-0.029 [-0.062, 0.002]** | -0.023 [-0.075, 0.027] |
| 170k | +0.004 [-0.046, 0.046] | +0.007 [-0.033, 0.049] | **-0.029 [-0.057, -0.008]** | +0.008 [-0.038, 0.048] |
| 340k | +0.022 [-0.027, 0.067] | +0.025 [-0.014, 0.066] | **-0.025 [-0.045, -0.005]** | +0.027 [-0.017, 0.068] |
| 600k | +0.025 [-0.017, 0.065] | +0.025 [-0.018, 0.066] | **-0.031 [-0.047, -0.015]** | +0.025 [-0.019, 0.060] |
| 880k | +0.035 [-0.009, 0.079] | +0.033 [-0.008, 0.074] | **-0.027 [-0.042, -0.011]** | +0.033 [-0.005, 0.073] |

(bracket = 95% CI, subclass-level bootstrap, n=1000 resamples; **bold** =
CI excludes zero; source: `results/bootstrap_gap_cis.csv`. Figure:
`eval/fig9_bootstrap_gap_cis.png`.)

**Regenerated 2026-07-13** (Phase 2 fresh-clone test): the script that
produces this table, `experiments/task1_bootstrap.py`, was found not to
reproduce its own published output -- see the "Script/methodology mismatch"
note below. Point estimates (`observed_gap`) are confirmed unchanged (exact
match, 20/20 rows); CI bounds shifted by roughly ±0.002-0.005 (different
RNG draw sequence, not a different method or resample count); every
`crosses_zero` verdict is unchanged, including tucker_adaptive's 4-of-5
significance pattern. The table above reflects the regenerated, reproducible
CSV.

**Result: `pca`, `tucker_global`, and `block_independent`'s gaps are NOT
distinguishable from zero at ANY of the 5 budgets** -- every one of their
15 CIs (3 methods x 5 budgets) straddles zero, despite the point estimates
trending positive and widening as described above. `tucker_adaptive`'s gap
IS distinguishable from zero (CI excludes zero) at 4 of 5 budgets -- every
budget except the lowest (85k), where the CI's upper bound (0.002) sits
right at zero, borderline.

**What this changes and what it doesn't.** This does not overturn the
headline finding, but it does sharpen exactly what survives statistical
testing and what doesn't:
- The claim that survives: `tucker_adaptive` is the only one of the 4
  methods whose rare-subclass gap is reliably different from zero, and it
  is reliably *negative* (rare does better than common) at essentially
  every budget tested. This is the actual headline claim and it holds up.
- The claim that does NOT survive at this sample size: that `pca`,
  `tucker_global`, and `block_independent`'s gaps genuinely *widen* from
  roughly-zero to positive as budget increases. The point estimates show
  that trend, but with only 21 rare and 11-21 common subclasses feeding
  each mean, the resampling uncertainty is wide enough that "roughly zero"
  and "distinctly positive" are not statistically separable from each
  other at any single budget for these 3 methods. The qualitative
  direction (never negative, point estimates trend upward) is still the
  best-supported reading of the data; it should be described as a
  suggestive pattern, not a confirmed one, in any external-facing write-up.

Uncertainty was quantified via subclass-level resampling only: each
bootstrap draw resamples *which subclasses* land in the rare/common
group, not individual stars within a subclass. This captures the primary
source of uncertainty for a subclass-grouped comparison (there are only
11-21 common and 21 rare subclasses feeding each mean, versus 2220 stars)
but does not separately quantify within-subclass, star-to-star sampling
noise. A star-level bootstrap (resampling stars within each subclass, which
would require recomputing per-star reconstruction errors, including full
per-budget Tucker/HOSVD fits, for every resample) was attempted and
abandoned after estimated runtime reached 2-3 hours; see
`results/RESEARCH_LOG.md`, entry dated 2026-07-04, for the full account.
This is a disclosed limitation, not a silently-dropped check.

### Mechanism (degenerate rank): why some large subclasses collapse to a flat line and others don't

Checked, for every subclass at all 5 budget thresholds, whether the
per-subclass HOSVD selects a degenerate rank (wavelength-mode or block-mode
rank <=1) -- meaning the reconstruction for every star in that subclass is
at most a single shared flat template with little-to-no spectral structure:

| Subclass | n_stars | thr=0.93 (85k) | thr=0.95 (170k) | thr=0.97 (340k) | thr=0.98 (600k) | thr=0.985 (880k) |
|---|---|---|---|---|---|---|
| F9 | 282 | **FLAT** | **FLAT** | **FLAT** | **FLAT** | (1,1,2), still degenerate |
| F5 | 180 | **FLAT** | **FLAT** | **FLAT** | **FLAT** | **FLAT** |
| K1 | 128 | **FLAT** | **FLAT** | **FLAT** | **FLAT** | (non-degenerate) |
| A0 | 113 | **FLAT** | **FLAT** | **FLAT** | **FLAT** | (non-degenerate) |
| G2 | 57 | **FLAT** | **FLAT** | **FLAT** | **FLAT** | **FLAT** |
| K7 | 43 | **FLAT** | **FLAT** | **FLAT** | **FLAT** | (non-degenerate) |
| K3 | 165 | **FLAT** | **FLAT** | (3,7,5) | (10,19,9) | (16,28,13) |
| M5 | 178 | (52,34,16) | (70,43,21) | (93,54,26) | (109,63,28) | (119,68,30) |

Across the whole dataset, the fraction of all 2220 stars sitting behind a
degenerate reconstruction (wavelength/block rank <=1) is **65.8% at the
lowest budget, declining to 51.4%, 36.5%, 36.2%, and 29.2%** at the 5
budgets in order. Full breakdown for all 46 subclasses at all 5 budgets:
`results/degenerate_subclass_analysis.csv`.

A degenerate rank means something *different* depending on subclass size.
For a singleton subclass, rank 1 along the star-mode equals the subclass's
whole population -- mathematically exact, zero information lost, a "free"
outcome unrelated to deliberate allocation. For `F9` (282 stars) or `F5`
(180 stars), rank 1 is a severe truncation of a population that is
genuinely diverse star-to-star -- a real approximation failure. The *same*
per-subclass HOSVD energy-threshold mechanism produces both outcomes, for
the reason identified in the original Stage 5 F9 investigation
(`results/RESEARCH_LOG.md`, 2026-06-27): the energy threshold operates on
*uncentered* data, so it's satisfied at rank 1 whenever a subclass's
star-to-star coefficient of variation is low relative to its mean flux
level. As established above, this degenerate-rank mechanism does **not**
explain the aggregate rare-vs-common gap (it suppresses the common
group's apparent error, if anything) -- its real, confirmed consequence is
specifically the Ca II K equivalent-width failure (Section 5), where the
metric isn't fooled by DC-level matching the way relative Frobenius error
is.

### Confirmed by direct intervention: mean-centering eliminates the degenerate collapse (2026-07-04, pre-publication verification Task 2)

Everything above establishes the degenerate-rank mechanism *inferentially*
(the energy threshold on uncentered data is *consistent with* producing
rank-1 collapse for low-coefficient-of-variation subclasses). Ran a direct
causal intervention to confirm it: per-subclass mean-centering (subtract
each subclass's own mean spectrum before the per-subclass HOSVD rank
search and Tucker fit, add it back after reconstruction), applied to the 6
confirmed-degenerate focus subclasses (`F9`, `F5`, `K1`, `A0`, `G2`, `K7`),
at both the ~85k and ~340k budgets.

| Focus subclass | n_stars | r2, uncentered (85k) | r2, centered (85k) | r2, uncentered (340k) | r2, centered (340k) |
|---|---|---|---|---|---|
| F9 | 282 | 1 (degenerate) | 64 | 1 (degenerate) | 79 |
| F5 | 180 | 1 (degenerate) | 54 | 1 (degenerate) | 70 |
| K1 | 128 | 1 (degenerate) | 66 | 1 (degenerate) | 80 |
| A0 | 113 | 1 (degenerate) | 38 | 1 (degenerate) | 58 |
| G2 | 57 | 1 (degenerate) | 53 | 1 (degenerate) | 69 |
| K7 | 43 | 1 (degenerate) | 59 | 1 (degenerate) | 73 |

(wavelength-mode rank r2 at the stated energy threshold; degenerate =
wavelength-mode or block-mode rank <=1; full per-subclass ranks including
r1/r3: `results/task2_focus_subclass_ranks.csv`. Figure:
`eval/fig10_mean_centering_causal.png`.)

**Result: 6/6 focus subclasses are degenerate uncentered, at both budgets;
0/6 are degenerate centered, at both budgets.** Mean-centering doesn't just
correlate with non-degeneracy across the dataset -- forcing it on exactly
the subclasses shown to be degenerate eliminates the degeneracy completely
and reproducibly, at two different budgets. This is Mechanism 1 confirmed
by direct intervention, not just by inference from the energy-threshold
argument above.

**Disambiguation -- this is NOT a re-test of the Section 2 headline
rare-vs-common comparison, and its gap number must not be read as one.**
The mean-centering control experiment isolates and confirms the causal
mechanism behind degenerate collapse. That is its only purpose. It is
**not** run at a matched parameter budget: centering costs 9-23x more
parameters to reach the same energy threshold at a given budget label
(e.g. the nominal "~85k" run actually stores 1,933,528 parameters once
centered, vs 82,499 uncentered, because a real per-subclass structure at
adequate rank is intrinsically more expensive to store than a degenerate
rank-1 template plus a shared mean is cheap to encode). Because of this,
the rare-vs-common gap computed *within* this experiment comes out
**positive** -- rare does *worse* than common -- at both budgets:

| Budget label | centering | n_params (actual) | rare err | common err | gap |
|---|---|---|---|---|---|
| ~85k | uncentered | 82,499 | 0.261 | 0.272 | -0.011 |
| ~85k | centered | 1,933,528 | 0.115 | 0.092 | **+0.023** |
| ~340k | uncentered | 368,674 | 0.207 | 0.186 | +0.021 |
| ~340k | centered | 3,272,570 | 0.078 | 0.063 | **+0.015** |

(source: `results/task2_mean_centering_results.csv`)

This positive sign is the **opposite** of the headline finding's negative
`tucker_adaptive` gap in Section 2's main table, and a careless reading
would call that a contradiction. It is not: the singleton/near-singleton
star-axis-exactness advantage that protects rare subclasses in the
budget-matched sweep (Section 2's main finding) is not operating the same
way here, because this experiment does not hold the parameter budget fixed
across the rare/common comparison the way the main sweep does -- centering
inflates the cost of a real per-subclass fit far more for large subclasses
needing many wavelength/block components than it does for genuinely small
ones. **The headline rare-vs-common comparison is addressed separately, at
matched budgets, with uncertainty quantification (the bootstrap CIs
above); this experiment's only valid conclusion is the causal one: mean-
centering eliminates the degenerate rank-1 collapse.** Any external-facing
write-up must state both halves of this disambiguation together, not
report the gap number in isolation.

### Confirmed directly: the rare-class advantage is the star-axis mechanism, not intrinsic wavelength-domain simplicity

Tested whether rare subclasses' decent performance is *also* partly because
their spectra are intrinsically easier to compress along the
wavelength/block axes (e.g. smoother, lower-complexity), independent of the
star-axis insulation effect. First corrected a premise: this dataset's
rare-subclass population (21 subclasses, 112 stars) is dominated by **A/B-
type (hot) stars** (`A9`:17, `F6`:17, `A1`:12, `B5`:11, `A5`:8, `A8`:7,
`B3`:6...) -- only 6/112 rare stars are M-type. "Rare subclasses are mostly
smooth M-dwarf TiO-band spectra" does not describe this dataset.

Controlled test: forced the star-mode rank to `r1=n_s` (mathematically
exact) for *every* subclass tested, common and rare alike -- this removes
the star-axis effect entirely for both groups, isolating pure
wavelength/block-mode compressibility. Swept `r2=r3=k` from 1 to 20 and
measured relative Frobenius error:

| Subclass | n_stars | k=1 | k=5 | k=12 | k=20 |
|---|---|---|---|---|---|
| F9 (common) | 282 | 0.130 | 0.104 | 0.093 | **0.082** |
| F5 (common) | 180 | 0.121 | 0.088 | 0.075 | **0.064** |
| K3 (common) | 165 | 0.209 | 0.189 | 0.169 | 0.149 |
| M5 (common) | 178 | 0.497 | 0.428 | 0.396 | 0.357 |
| A9 (rare) | 17 | 0.392 | 0.265 | 0.232 | 0.201 |
| F6 (rare) | 17 | 0.457 | 0.332 | 0.298 | 0.260 |
| A1 (rare) | 12 | 0.236 | 0.208 | 0.180 | 0.154 |
| B5 (rare) | 11 | 0.355 | 0.301 | 0.267 | 0.229 |
| A5 (rare) | 8 | 0.330 | 0.291 | 0.259 | 0.221 |

**Result: the opposite of the "rare subclasses are intrinsically simpler"
hypothesis.** With the star-axis confound removed for everyone, `F9` and
`F5` are the *most* wavelength-compressible subclasses in the comparison --
more compressible than every rare subclass tested, at every rank. Only `K3`
and `M5` (also common) are comparably or more expensive than the rare
group.

**Conclusion**: the rare-class advantage found in this section is genuinely
about the star-axis insulation mechanism, not about rare subclasses being
intrinsically easier to compress for unrelated reasons. Note this result
*reinforces* (rather than contradicts) the "don't trust relative Frobenius
error to assess these subclasses" point above, for a related but distinct
reason: F9/F5 are intrinsically easy to compress along the wavelength axis
*and* their degenerate rank-1 representation happens to capture the
dominant uncentered DC energy -- two separate, compounding reasons their
aggregate RMSE looks deceptively good despite the reconstruction carrying
essentially no real spectral information (Section 2). Not yet tested:
whether the wavelength-domain-compressibility result generalizes beyond the
specific 4 common / 5 rare subclasses sampled here.

---

## 3. What did NOT hold up (equally important, not a footnote)

Two previously-reported findings turned out to be substantially artifacts
of a now-fixed data contamination bug (uncorrected night-sky emission
residuals + low-S/N normalization blowups -- full account in
`results/RESEARCH_LOG.md`, 2026-06-28 entry). Both are superseded by the
numbers in this file, not merely "weaker than thought":

**(a) "PCA dominates the global comparison" -- did not hold up.**

| n_params (~) | pca (BEFORE, contaminated) | pca (AFTER, clean) |
|---|---|---|
| 85k | 0.1669 | 0.2577 |
| 170k | 0.0746 | 0.2435 |
| 340k | 0.0442 | 0.2208 |
| 600k | 0.0340 | 0.1946 |
| 880k | 0.0290 | 0.1722 |

On clean data, `pca` and `tucker_global` are nearly tied at every budget
(e.g. at 880k: pca=0.1722 vs tucker_global=0.1671 -- tucker_global actually
edges ahead). The original large PCA advantage was likely PCA's SVD
capturing the energy of a few extreme contaminated pixels (the fastest way
to reduce squared reconstruction error), not genuinely better reconstruction
of real spectral structure. Source: `results/sweep_results_BEFORE_contamination_fix.csv`
vs `results/sweep_results.csv` (n_stars=2220).

**(b) "block_independent fails rare subclasses worst" -- did not hold up.**

| n_params (~) | block_independent gap, BEFORE | block_independent gap, AFTER |
|---|---|---|
| 85k | +0.1453 | +0.0777 |
| 170k | +0.1408 | +0.0791 |
| 340k | +0.1468 | +0.0756 |
| 600k | +0.1705 | +0.0727 |
| 880k | +0.1722 | +0.0694 |

Before the fix, `block_independent`'s rare-class gap was roughly double
every other method's, growing with budget. After the fix, it tracks
`pca` and `tucker_global` closely (~0.07-0.08 at every budget) -- it is no
longer distinguishable from the other non-adaptive methods. Source: same
two files as (a), per-subclass versions
(`results/per_subclass_results_BEFORE_contamination_fix.csv` vs
`results/per_subclass_results.csv`).

**Net effect on the global (not per-subclass) sweep table**: before the fix
all 4 methods spanned relative Frobenius error 0.028-0.632 across the
budget range; after the fix they cluster in 0.17-0.29. The spread was
mostly contamination, not real method-to-method difference.

**Note on (b), added 2026-06-28**: the AFTER column above used the original
(superseded, see Section 2) `F9/M5/F5/K3` common-group definition, kept
here only for direct comparability with the BEFORE column (the contaminated
tensor no longer exists on disk, so BEFORE's degenerate-subclass membership
can't be recomputed under the corrected definition -- attempted a proxy
based on cross-budget error-variance, but it did not reproduce a consistent
signature in the contaminated data, likely because the contamination itself
distorted per-subclass HOSVD statistics unpredictably; not pursued further
since this dataset is already superseded for the reasons above). Under
Section 2's corrected non-degenerate-common definition, `block_independent`
AFTER the fix actually shows a *widening* gap (-0.0227 at 85k to +0.0332 at
880k), not the flat ~0.07-0.08 implied above -- following the same pattern
as `pca`/`tucker_global`, not a distinctive one. Either way the qualitative
conclusion holds: `block_independent`'s contaminated-data rare-class
disadvantage does not survive the fix, and it is not distinguishable from
the other 2 non-adaptive methods once compared on equal footing.

---

## 4. Robustness check: holds under a stricter S/N>=2.0 cutoff, under the corrected common-group definition

Re-filtered the cleaned dataset to S/N>=2.0 (1945 stars, 41 subclasses, 17 of
them rare/<20 examples), rebuilt the tensor, reran the full sweep.

**This section was recomputed on 2026-06-28 using Section 2's corrected
"common" = non-degenerate, n>=20 subclasses (membership varies by budget,
re-derived for this dataset specifically -- not reused from the main
dataset's list)**, replacing both the original table and the
already-once-corrected (wrong top-4 list) version. Full per-subclass rank
data: `results/degenerate_subclass_analysis_robustness_sn2.csv`.

| n_params (~) | pca gap | tucker_global gap | **tucker_adaptive gap** | block_independent gap |
|---|---|---|---|---|
| 83k | +0.0235 | +0.0203 | **-0.0126** | +0.0125 |
| 170k | +0.0361 | +0.0335 | **-0.0137** | +0.0339 |
| 340k | +0.0386 | +0.0373 | **-0.0185** | +0.0342 |
| 600k | +0.0441 | +0.0427 | **-0.0175** | +0.0394 |
| 880k | +0.0455 | +0.0435 | **-0.0131** | +0.0470 |

(gap = mean rare-subclass error minus mean non-degenerate-common error; source: `results/sweep_results_robustness_sn2.csv` + `results/per_subclass_results_robustness_sn2.csv` + `results/degenerate_subclass_analysis_robustness_sn2.csv`)

**This replicates Section 2's corrected pattern cleanly, and if anything
more starkly.** `pca`, `tucker_global`, and `block_independent` all show a
consistently positive, *widening* gap (+0.02 up to +0.045-0.047) --
rare subclasses get progressively worse relative to genuinely-compressed
common ones as budget grows. `tucker_adaptive` is the only method with a
consistently *negative* gap (-0.013 to -0.019, no clear trend) at every
budget. This is strong evidence the corrected Section 2 finding is not an
artifact of exactly where the S/N>=1.0 line was drawn, nor of the specific
common-group definition used, since this robustness check re-derives that
definition independently on a smaller, stricter, non-overlapping-in-detail
dataset and gets the same qualitative answer.

Earlier (now-superseded) versions of this section, including the
intermediate fix for the wrong top-4 subclass list, are preserved in
`results/RESEARCH_LOG.md` (entries dated 2026-06-28, "Bug found while
checking for remaining bugs" and "Correcting Section 2...").

---

## 5. Stage 6: equivalent-width result is TWO findings, not one -- partially the same root cause as Section 2, partially a genuine separate problem

**Unqualified claim, before correction**: `tucker_adaptive` is ~3-4x worse
than every other method at preserving equivalent width on all 3 lines, at
the ~340k headline budget. **This headline number is real but conflates two
different causes, resolved by checking directly (2026-06-28) whether it's
the same bug as Section 2's degenerate-rank finding observed a second time,
or independent evidence.** It's neither uniformly -- it's line-dependent:

| Method | Ca II K (median %) | Na D (median %) | H-alpha (median %) |
|---|---|---|---|
| pca | 22.21% | 26.83% | 25.97% |
| tucker_global | 21.65% | 24.48% | 24.56% |
| block_independent | 15.70% | 26.11% | 33.97% |
| tucker_adaptive (all stars) | 97.87% | 92.54% | 94.50% |
| **tucker_adaptive (non-degenerate subclasses only)** | **25.80%** | **48.33%** | **81.06%** |

("Degenerate" = that star's subclass has wavelength-mode or block-mode rank
<=1 at this budget's energy threshold -- 811/2220 stars, 36.5% of the
dataset; broader than the literal-(1,1,1) set used in Section 2, since
rank can be degenerate on just the wavelength/block axes while r1 differs.)

**Ca II K: substantially the SAME finding as Section 2, not new evidence.**
Once degenerate-subclass stars are excluded, `tucker_adaptive`'s Ca II K
error (25.80%) is *better than pca and tucker_global* (22-32% range) and
only modestly behind block_independent. The original 97.87% headline for
this line was driven almost entirely by `F9` and `F5` being flat-line
reconstructions, not by a Ca-II-K-specific problem. This is the stronger,
not weaker, way to present it: two metrics (aggregate RMSE and Ca II K EW)
both breaking for the same diagnosed reason.

**Na D and H-alpha: a genuine, separate problem. Per-subclass analysis
(2026-07-03) found the previously-stated mechanism ("roughly constant
absolute bias") was wrong. Retracted explicitly below.**

Even restricted to non-degenerate subclasses, `tucker_adaptive` is still
notably worse than every other method on Na D and H-alpha (Na D: 48.33%
median % error vs 25-27%; H-alpha: 81.06% vs 43-50%). These are real
findings. The mechanism is where the earlier account was wrong.

**Retraction: "roughly constant absolute bias across lines" (2026-07-03)**

A previous version of this section stated: "the absolute bias is roughly
constant across lines (-0.75A, -0.47A, -0.74A) ... H-alpha is not a
mechanistically special case; the same fixed-size absolute bite removes a
larger fraction of it." This was established from population-mean signed
biases and is now retracted. Per-subclass analysis shows the per-subclass
bias distributions for Na D and H-alpha are highly heterogeneous (4+ A
range within each line) and are driven by *different* mechanisms, not by
a single shared "fixed absolute bite." The population means happen to fall
in the same ballpark by coincidence, not because there is one underlying
mechanism.

**Na D: per-subclass wavelength-mode rank (r2) is the primary driver.**

The per-subclass signed NaD bias spans -3.23A to +1.02A across
non-degenerate subclasses. Correlation r(r2, NaD_bias) = 0.521: subclasses
with low wavelength-mode rank receive poor NaD fidelity; those with high
rank preserve or slightly overestimate it. Key examples:

| Subclass | r2 at ~340k | NaD mean bias |
|---|---|---|
| K3 | 7 | -3.23A (93% underestimated) |
| G4 | 6 | -1.43A |
| K5 | 15 | -0.03A (essentially unbiased) |
| M4.5 | 49 | -0.13A |
| M5 | 54 | +0.39A (slight overestimation) |
| M6 | 39 | +1.02A |

K3 (r2=7) is an extreme outlier: with only 7 wavelength basis vectors for
the 100-pixel NaD block, the narrow 12-A doublet is badly captured.
M5 (r2=54) and M6 (r2=39) preserve NaD well. The population-mean bias of
-0.47A is the average of this heterogeneous distribution, not a
characteristic value.

**The apparent S/N-dependence of NaD bias was entirely a
subclass-composition artifact.** K3 stars have high median S/N (~25) and
extreme negative NaD bias (-3.23A, accounting for most of the S/N>20
signal); M5 stars have low median S/N (~5) and near-zero NaD bias (+0.39A),
and are completely absent from the S/N>20 non-degenerate group. The shift
in mean bias between S/N<20 and S/N>20 reflects which subclasses dominate
each bin, not a true S/N effect. Full figure: `eval/fig_nad_bias_investigation.png`.

**H-alpha: intrinsic line depth per stellar type (EW_orig) is the primary
driver -- not r2.**

Partial correlation analysis (24 non-degenerate subclasses, n>=8 per
subclass): r(EW_orig, Ha_bias) = -0.688, p<0.001 (strong). Partial
r(r2, Ha_bias | EW_orig) = 0.174, p=0.416 (not significant -- r2 adds
nothing once EW_orig is controlled for). Partial r(EW_orig, Ha_bias | r2)
= -0.655, p=0.001 (EW_orig remains highly significant after controlling
for r2). OLS on both predictors: EW_orig coefficient = -0.507, r2
coefficient = 0.011 (effectively zero); R² with EW_orig alone = 0.473, with
both = 0.489 (r2 contributes almost nothing). Pattern: hot A/F-type stars
with deep intrinsic H-alpha (EW_orig ~2-4A) are systematically
underestimated; cool M-type stars with shallow H-alpha (EW_orig ~0.3-0.7A)
show near-zero or positive bias. Figure: `eval/fig_nad_r2_vs_bias.png` (right
panel, coloured by EW_orig).

The r2 raw correlation of 0.324 with H-alpha bias was spurious: cool
high-r2 M stars happen to have shallow H-alpha, confounding r2 with
EW_orig. Once EW_orig is controlled for, r2 explains nothing for H-alpha.

**Why both lines give similar population-mean biases by coincidence.** The
mean signed bias for Na D (-0.47A) and H-alpha (-0.74A) are in the same
general range, but for different reasons: Na D's mean is pulled down by K3
(-3.23A), a large low-r2 subclass, and pulled up by M4/M5/M6 (+0.4-1.0A);
H-alpha's mean is pulled down by hot A/F-type stars (deep H-alpha, ~-2A
bias each) and pulled up by cool M-type stars (shallow H-alpha, near-zero
or positive). These are different mechanisms producing numerically similar
averages. The Ca II K population-mean (-0.75A) is likewise a mixture.

**Corrected bottom line for the paper.** This is two findings:
(1) The degenerate per-subclass rank issue (Section 2) also explains the
Ca II K EW failure -- same root cause, two manifestations.
(2) `tucker_adaptive` has a real, independent line-fidelity problem on Na D
and H-alpha that survives even with adequate rank. The mechanism differs per
line: NaD fidelity is driven by per-subclass wavelength-mode rank (r2);
H-alpha fidelity is driven by the physical depth of H-alpha per stellar
type (EW_orig). Population-mean biases of ~0.47-0.75A are similar across
lines by coincidence, not because there is a single "fixed absolute bite"
mechanism. This is a more complex but more accurate story than the earlier
framing. Source files for the mechanistic analysis: `eval/fig_nad_bias_investigation.png`,
`eval/fig_nad_r2_vs_bias.png`, `results/RESEARCH_LOG.md` entry dated
2026-07-03 ("NaD S/N-dependence investigation and Mechanism 2 retraction").

Source: `results/equivalent_width_results.csv` (per-measurement),
`results/equivalent_width_excluded.csv` (exclusions with reasons). Full
investigation, including the 3 EW-methodology bugs fixed before reaching
any of these numbers (a missed Ca II H exclusion, an unvalidated continuum
fit, a percent-error-near-zero-denominator instability), the same-bug-or-
separate-finding resolution, and the H-alpha signed-bias resolution, in
`results/RESEARCH_LOG.md`, entries dated 2026-06-28 ("Stage 6: equivalent-
width check", "Resolving whether Stage 6 ... is the same finding as Stage
5", and "H-alpha mechanism resolved").

---

## 6. Source-of-truth index

| Claim | File(s) |
|---|---|
| Dataset counts, exclusions | `data/processed_spectra.npz`, `data/excluded_subclasses.csv` |
| Tensor shape/blocks | `tensor/spectral_tensor.npz`, `tensor/block_map.csv` |
| tucker_adaptive rare-vs-corrected-common sequence (Section 2) | `results/sweep_results.csv` + `results/per_subclass_results.csv` + `results/degenerate_subclass_analysis.csv`, filter `n_stars==2220` |
| Degenerate (wavelength/block rank<=1) subclasses per budget, main dataset | `results/degenerate_subclass_analysis.csv` |
| Degenerate subclasses per budget, S/N>=2.0 robustness dataset | `results/degenerate_subclass_analysis_robustness_sn2.csv` |
| Why relative Frobenius error on uncentered data can mask degenerate reconstructions (adjacent prior work: Kim & You 2023, arXiv:2307.15213; Gu et al., IJCAI 2011) | `results/RESEARCH_LOG.md`, entry dated 2026-06-28 ("Correcting Section 2: degenerate rank suppresses, not drives, the common-subclass error") |
| Related work on HOSVD rank-selection fragility (Hasegawa & Okada 2025 TARST, arXiv:2505.06203; standard usage: Clark 2026, Gopalan & Wikle 2021, Wang et al. 2020) | `report/summary.md` Section 4 "Prior work context" |
| Contaminated-data ("BEFORE") comparison (Section 3) | `results/sweep_results_BEFORE_contamination_fix.csv` + `results/per_subclass_results_BEFORE_contamination_fix.csv` |
| S/N>=2.0 robustness check, corrected (Section 4) | `results/sweep_results_robustness_sn2.csv` + `results/per_subclass_results_robustness_sn2.csv` + `results/degenerate_subclass_analysis_robustness_sn2.csv` |
| Full reasoning for the contamination bug, the fix, and the Na D investigation | `results/RESEARCH_LOG.md`, entry dated 2026-06-28 ("Major data-quality bug found...") |
| Subclass base-type grouping decision | `results/RESEARCH_LOG.md`, entry dated 2026-06-27 (backfilled, Stage 2) |
| tucker_global rank-search bug and fix | `results/RESEARCH_LOG.md`, entry dated 2026-06-28 ("Stage 5 kickoff") |
| "block-independent" rename rationale | `results/RESEARCH_LOG.md`, entry dated 2026-06-28 ("renaming tucker_blockwise") |
| tucker_adaptive's weak equivalent-width preservation (Section 5) | `results/equivalent_width_results.csv`, `results/equivalent_width_excluded.csv` |
| EW methodology bugs (Ca II H exclusion, continuum validity, percent-error instability) | `results/RESEARCH_LOG.md`, entry dated 2026-06-28 ("Stage 6: equivalent-width check") |
| Headline gap figure | `eval/fig3_headline_gap.png` |
| Signed EW bias figure | `eval/fig4_signed_error_bias.png` |
| Mechanism 1 core claim, plotted (audit) | `eval/fig5_degenerate_constant_error.png` |
| Star-axis k-sweep, plotted (audit) | `eval/fig6_k_sweep_compressibility.png`, raw sweep saved to `results/star_axis_k_sweep.csv` |
| Mechanism 2 scale-dependence, plotted (audit) -- **SUPERSEDED 2026-07-03, kept for the audit trail only; figure's own title now says so** -- for the current corrected account use the next row | `eval/fig7_mechanism2_scale_dependence.png` |
| Contamination-artifact claims, plotted (audit) | `eval/fig8_contamination_before_after.png` |
| NaD S/N-dependence investigation (subclass-composition artifact; K3 r2=7 driver) | `eval/fig_nad_bias_investigation.png`, `eval/fig_nad_r2_vs_bias.png` |
| Bootstrap CIs on rare-minus-common gap (subclass-level, 1000 resamples per `experiments/task1_bootstrap.py`); only tucker_adaptive's gap excludes zero (4/5 budgets) | `results/bootstrap_gap_cis.csv`, `eval/fig9_bootstrap_gap_cis.png` |
| Mean-centering control experiment (Mechanism 1 causal test; 6/6 focus subclasses degenerate uncentered -> 0/6 centered, both budgets) | `results/task2_mean_centering_results.csv`, `results/task2_focus_subclass_ranks.csv`, `eval/fig10_mean_centering_causal.png` |
| Star-level bootstrap: started, abandoned (est. 2-3hr HOOI runtime); only subclass-level resampling was completed | `results/RESEARCH_LOG.md`, entry dated 2026-07-04 |
| NaD mechanism: r2 vs NaD_bias correlation (r=0.521) | `results/RESEARCH_LOG.md`, entry dated 2026-07-03 ("NaD S/N-dependence investigation...") |
| H-alpha mechanism: partial-correlation confirming EW_orig drives bias, not r2 | `results/RESEARCH_LOG.md`, entry dated 2026-07-03 (same entry) |

---

## 7. Open questions going into Stage 7

- **Corrected (major, 2026-06-28)**: the original Section 2 claimed
  degenerate-rank subclasses (`F9`/`F5`) *caused* the common-subclass
  disadvantage in aggregate RMSE. Building Stage 7's figures exposed this
  as backwards -- degenerate subclasses have *lower*, budget-invariant
  error (a metric artifact: relative Frobenius error on uncentered data
  rewards matching the DC level even with zero structure), which masks
  rather than explains the disadvantage. Recomputed Section 2 and Section 4
  with "common" redefined as non-degenerate large subclasses; both now show
  a cleaner, different (widening, not crossing) pattern for the 3 non-
  adaptive methods. Section 3(b)'s BEFORE/AFTER block_independent comparison
  carries a note about the same issue but wasn't fully recomputed (the
  contaminated tensor no longer exists; a proxy for its degenerate
  subclasses didn't reproduce a reliable signature). See
  `results/RESEARCH_LOG.md` for the full correction trail.
- **Answered**: whether Section 5's EW finding is the same bug as Section
  2's degenerate-rank finding or independent evidence -- resolved as
  line-dependent (Ca II K: same bug; Na D/H-alpha: separate, see Section 5).
- **Answered**: the rare-class advantage is the star-axis insulation
  mechanism, not rare subclasses being intrinsically easier to compress --
  confirmed directly via a controlled fixed-star-rank test (Section 2).
- **Answered**: the rare-subclass population is mostly A/B-type (hot) stars,
  not M dwarfs -- 6/112 rare stars are M-type (Section 2).
- **Answered, then corrected (2026-07-03)**: the H-alpha-specific component
  of Section 5's separate finding was originally reported as resolved by a
  "roughly constant absolute bias across all 3 lines" mechanism. That
  framing is now RETRACTED (see Section 5) -- per-subclass analysis showed
  Na D and H-alpha are driven by two different mechanisms (per-subclass
  wavelength-mode rank for Na D; intrinsic line depth EW_orig for H-alpha)
  that happen to produce similar population-mean biases by coincidence, not
  a single shared "fixed absolute bite." The underestimation direction and
  the tucker_adaptive-is-uniquely-bad ranking both still hold; only the
  "roughly constant across lines" mechanistic explanation was wrong. See
  Section 5 for the corrected, two-mechanism account.
- The mechanism explanation in Section 2 (forced-exact star-mode rank for
  small subclasses) has been verified for singleton/near-singleton
  subclasses directly; it hasn't been checked across the full range of
  subclass sizes in the 5-20 star band, where the effect should be weaker.
- block_independent and tucker_global's rank-selection strategies were both
  defensible interpretive choices, not spec-mandated; an alternative choice
  for either could plausibly change Section 3's numbers somewhat. Not
  expected to change the qualitative conclusion, but not stress-tested.
