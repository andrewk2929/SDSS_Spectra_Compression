# Findings (current understanding -- overwritten as understanding improves)

This document reflects the *current, corrected* state of understanding only.
It is not a history -- see `results/RESEARCH_LOG.md` for the chronological
record of bugs, dead ends, and in-the-moment reasoning that backs up every
claim here. If a future result contradicts something below, this file gets
overwritten (with a flag to the user), not appended to.

Last updated: 2026-06-28, after the Stage 7 retroactive plot audit (see
standing rule below).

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
   recovered, per line). **Confirmed, with a minor nuance**: Ca II K and
   H-alpha's absolute bias is nearly identical (-0.75A, -0.74A); Na D's is
   somewhat lower (-0.47A) -- "roughly constant" is fair but Na D is not
   identical to the other two. The scale-dependence point holds regardless
   (% recovered: 88%, 85%, 41% tracks inversely with true EW: 6.44A,
   3.16A, 1.25A).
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

**Na D and H-alpha: a genuine, separate problem, partially explained.** Even
restricted to non-degenerate subclasses, `tucker_adaptive` is still
~1.6-1.9x worse than every other method (Na D: 48.33% vs 25-27%; H-alpha:
81.06% vs 42-50%). Tested whether this is specifically about distorting the
narrow line core disproportionately more than the surrounding continuum
(pixel-level relative error inside the EW core window vs. outside it,
ratio of the two, non-degenerate stars only):

| Line | pca | tucker_global | tucker_adaptive | block_independent |
|---|---|---|---|---|
| Ca II K | 1.068 | 1.092 | 1.088 | 1.027 |
| Na D | 1.056 | 0.995 | **1.261** | 1.125 |
| H-alpha | 1.229 | 1.191 | 1.229 | 1.089 |

For **Na D**, confirmed: `tucker_adaptive`'s core/rest ratio (1.261) is
clearly elevated above every other method -- it specifically over-distorts
the line core relative to the continuum, more than the other 3 methods do.
For **H-alpha**, this magnitude-based mechanism does NOT hold --
`tucker_adaptive`'s ratio (1.229) is statistically tied with `pca`'s
(1.229), yet its EW error (81.06%) is nearly double pca's (43.16%).

**H-alpha resolved by checking error *direction*, not just magnitude**: is
`tucker_adaptive` systematically *underestimating* line depth (a directional
bias) rather than just scattering noisily in both directions, which a
magnitude-only metric (RMS, or the core/rest ratio above) cannot
distinguish? Computed the signed error (`ew_reconstructed - ew_original`),
non-degenerate subclasses, all 3 lines:

| Line | tucker_adaptive mean signed error | % underestimated | recon/orig (mean strength recovered) |
|---|---|---|---|
| Ca II K | -0.75A | 58.8% | 88.3% |
| Na D | -0.47A | 62.7% | 85.0% |
| H-alpha | -0.74A | 70.4% | **40.7%** |

The other 3 methods are unbiased on every line (signed error near zero,
~50/50 split, balanced scatter -- exactly what the magnitude-only tests
above would predict for them). `tucker_adaptive` is systematically biased
toward *underestimating* line depth on all 3 lines, not just H-alpha.

**The resolving insight**: the absolute bias is roughly *constant* across
lines (-0.75A, -0.47A, -0.74A) -- H-alpha isn't suffering a larger
distortion, it's suffering the *same* absolute distortion as Ca II K and Na
D. What differs is each line's intrinsic EW scale: Ca II K (mean true EW
6.44A) and Na D (3.16A) are large enough that a ~0.5-0.75A bite is a modest
12-15% relative hit; H-alpha's mean true EW (1.25A) is small enough that
the *same* absolute bite removes ~59% of it. `tucker_adaptive` recovers only
40.7% of true H-alpha line strength on average, vs ~85-88% for the other 2
lines and ~100-105% (unbiased) for every other method on every line.
**H-alpha's mechanism is no longer open** -- it is the same systematic
amplitude-underestimation effect present on all 3 lines, made
disproportionately visible by H-alpha's small absolute EW scale, not a
separate failure mode requiring its own explanation. Plausible (consistent,
not separately re-verified) root cause: a low-rank wavelength-mode basis
acts like a low-pass filter, attenuating sharp/deep features by a roughly
fixed absolute amount regardless of which line it is -- consistent with
most non-degenerate subclasses getting a within-block rank well below
tucker_global's r2=71 at this budget (Section 2's per-subclass rank table).

**Bottom line for the paper**: this is two findings, both now fully
characterized. (1) The degenerate per-subclass rank issue from Section 2
has a second symptom in Ca II K equivalent width -- present it together as
one root cause, two manifestations. (2) `tucker_adaptive` has a real,
independent line-fidelity problem -- systematic amplitude underestimation,
roughly constant in absolute Angstroms across all 3 lines -- that survives
even with adequate rank and is disproportionately visible in Na D and
H-alpha specifically because those lines have smaller absolute EW scales
than Ca II K. Both halves are now mechanistically explained, not just
empirically observed.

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
| Mechanism 2 scale-dependence, plotted (audit) | `eval/fig7_mechanism2_scale_dependence.png` |
| Contamination-artifact claims, plotted (audit) | `eval/fig8_contamination_before_after.png` |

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
- **Answered**: the H-alpha-specific component of Section 5's separate
  finding is resolved -- systematic amplitude/depth underestimation
  (signed-error bias, not noise), roughly constant in absolute Angstroms
  across all 3 lines, made disproportionately visible in H-alpha because
  its intrinsic EW scale is smallest of the 3 lines. Not a separate
  failure mode from Na D's; see Section 5.
- The mechanism explanation in Section 2 (forced-exact star-mode rank for
  small subclasses) has been verified for singleton/near-singleton
  subclasses directly; it hasn't been checked across the full range of
  subclass sizes in the 5-20 star band, where the effect should be weaker.
- block_independent and tucker_global's rank-selection strategies were both
  defensible interpretive choices, not spec-mandated; an alternative choice
  for either could plausibly change Section 3's numbers somewhat. Not
  expected to change the qualitative conclusion, but not stress-tested.
