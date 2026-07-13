# Research Log

Append-only. Dated entries, written for a collaborator who wasn't in the
room. Backfilled entries for Stages 1-3 are marked as such (written on
2026-06-27 after the fact, from the actual run output and decisions made
during those stages).

---

## 2026-06-27 (backfilled) -- Stage 1: data fetch

A prior session (different tool, before this log existed) had silently
substituted fabricated flux/wavelength data for every star while keeping
real-looking SDSS metadata (plate/mjd/fiberID/subclass) -- caught before
Stage 2 started, per the project's ground rule against fabricated data.
Wiped `data/manifest.csv`, `data/fits_cache/`, and a stale duplicate
`data/data/` directory, then rewrote `data/fetch_sdss.py` to query real SDSS
DR17 metadata (`SDSS.query_sql`, `SELECT TOP 3000 ... FROM SpecObj WHERE
class='STAR' AND subClass IS NOT NULL AND snMedian > 0`) and download the
real spectrum FITS files via `astroquery.sdss.SDSS.get_spectra(matches=...)`,
batched 25 at a time. Cached files are slimmed to just the PRIMARY header +
COADD table (drops dozens of unneeded per-exposure frame HDUs SDSS bundles
in, ~2MB/file down to ~150KB/file).

First full run crashed mid-download: the Mac's disk filled to ~98MB free
(unrelated to this project's own data volume -- `~/Library` alone was 84GB).
User freed disk space manually; resumed and all 3000/3000 spectra were
fetched with zero failures. The disk-full crash had also left one truncated
(corrupt) FITS file on disk that the original cache-check only verified by
existence, not validity -- fixed `download_batch` to open and validate each
cached file before treating it as already-downloaded.

Checkpoint passed: 3000 real spectra, no NaNs, S/N range 0.001-92.6 (matches
the query's only filter of `snMedian > 0`, so includes plenty of genuinely
noisy real spectra by design), 135 raw distinct SUBCLASS strings with 16+
categories at >=40 examples -- well above the spec's "8-10 categories,
>=20 examples" minimum.

## 2026-06-27 (backfilled) -- Stage 2: preprocessing, subclass grouping decision

Raw SDSS `SUBCLASS` values are far more granular than the build spec's
"OBAFGKM types" framing assumed (135 unique raw strings for 3000 stars).
Decided with the user, in order:
  1. Group by base spectral type (letter + subtype digit, e.g. `F9`, `K5`,
     `G2`) -- matches the build spec's own example format exactly, and keeps
     the within-letter rarity signal the core hypothesis depends on, vs.
     collapsing to letter-only (7 buckets, too coarse) or keeping full
     luminosity-class detail (125 buckets, too sparse).
  2. Exclude (not drop -- log with reason to `data/excluded_subclasses.csv`)
     non-stellar/exotic classes (WD*, CV, Carbon*, L/T brown dwarfs) since
     their spectral structure isn't comparable to OBAFGKM stars and the
     named absorption lines don't mean the same thing for them.
  3. Also exclude slash-ambiguous double-template matches (e.g. `F3/F5V`,
     238 rows, ~8% of the dataset) and bare `OB` -- SDSS itself didn't
     resolve these to one subtype, so picking one silently would manufacture
     confidence the data doesn't have. Found this by checking my own
     base-type regex against the raw distribution: it was silently resolving
     `F3/F5V (30743)` to `F3`, which would have made `F3` look like a large,
     clean, unambiguous category when ~98% of its members were actually
     ambiguous.
  4. Also exclude bare single-letter classifications with no subtype digit
     (e.g. `O` alone, 7 rows) -- insufficient precision to bin meaningfully.

Two more real data-quality issues found and handled the same way (exclude +
log reason, never fabricate):
  - One spectrum's native wavelength coverage starts at 4201A instead of the
    normal ~3830A; left in, it would have shrunk the *shared* resampling grid
    for the entire 2999-star dataset above 3933A, cutting off Ca II K for
    everyone. Excluded that one star; shared grid becomes [3835.31, 7530.09]A,
    confirmed to comfortably cover all 3 required lines plus margin.
  - 7 spectra are 100% `and_mask`-flagged bad (no usable signal at all -- the
    interpolation step crashed on the first one before this was caught). A
    further 192 spectra have >30% bad pixels; there's a real, clean gap in
    the bad-pixel-fraction distribution between 20% (only 3/3000 spectra) and
    30%, so >30% bad pixels is the exclusion cutoff -- non-arbitrary, chosen
    because interpolating over more than that stops being "filling small
    gaps" and starts fabricating most of the spectrum's shape.

Net result: 3000 manifest rows -> 694 excluded (274 non-stellar, 240
ambiguous templates, 172 too-many-bad-pixels, 7 unresolved-digit, 1
insufficient coverage) -> 2306 stars kept, 48 base-type subclasses, 25 with
>=20 examples. Resampled onto a shared linear 1A/pixel grid (FluxConserving-
Resampler), normalized by median flux, saved to `data/processed_spectra.npz`.

First checkpoint plot (5 random spectra) looked like pure noise -- turned out
to be a selection bug, not a pipeline bug: it picked 5 very-low-S/N stars
(S/N 1-10) from a survey with median S/N ~9.6. Fixed the checkpoint to draw
from the upper half of the S/N distribution (the underlying dataset is
untouched -- this only changed which spectra get plotted for the visual
sanity check). Re-plotted: clean continua, real Balmer lines, Na D, TiO bands
in M dwarfs, all varying correctly with spectral type.

Before moving to Stage 3, verified by an actual trial `specutils`
equivalent-width calculation (not just margin arithmetic) that Ca II K has
enough continuum on the blue side of the 3835.31A grid edge (97.7A margin):
ran it on 5 high-S/N stars, got physically sensible numbers (weak ~0.2A EW in
an F0 star, strong 6-7.5A EW in G2/K3/F5 stars -- Ca II K strengthening
toward cooler types is the expected real trend). No edge artifacts.

## 2026-06-27 (backfilled) -- Stage 3: tensor construction

Block width fixed at 100 pixels (~100A at this grid's ~1.0A/pixel spacing).
Four named feature blocks centered on Ca II K/H (combined into one block
since the doublet is only 35A apart), Hbeta, Na D (doublet, 6A apart, one
block), and Halpha. Remaining wavelength range tiled with 100-pixel
continuum blocks, blue to red; leftover pixel runs shorter than 100 at gap
boundaries are truncated (dropped), not padded with duplicated values, to
keep every block built from genuine, non-duplicated pixels. 195/3695 pixels
(~5.3%) dropped this way -- logged explicitly in the build_tensor.py output.

Result: 35 blocks total, tensor shape (2306, 100, 35), no NaNs. Checkpoint
plot (one spectrum, block boundaries overlaid) confirmed all 4 feature blocks
land exactly on real absorption dips -- including catching that Hgamma
(~4340A) correctly falls in a *continuum* block, since only the 4 named
lines get dedicated blocks by design.

## 2026-06-27 -- Stage 4 kickoff: process decisions before writing methods

Per user instruction, locking in before writing any method code:
  - SVD-based deterministic init for every Tucker decomposition
    (tensorly `tucker(..., init='svd')`, passed explicitly rather than
    relying on it being the library default). HOSVD rank selection in the
    adaptive method is also deterministic (plain SVD per mode unfolding).
    Every method this project uses ends up fully deterministic -- no
    random-seed sweeps needed; logged as `random_seed=deterministic`,
    `init_method` set per-row.
  - Disk budget ~5GB total for the whole project (currently 1.0GB: 519MB
    data/, 62MB tensor/, 448MB venv/). Reconstructed arrays are NOT persisted
    per method x budget in the Stage 5 sweep -- only metrics get written to
    `results/sweep_results.csv`. Will report running disk usage periodically.
  - Every run (checkpoint and later sweep) logged to
    `results/sweep_results.csv` via `methods/common.py:log_run`, with the
    full field set from performance-tracking-spec.md section 1-2.

### Parameter-counting conventions (documented once here, used by all 4 methods)

  - **PCA**: mean vector (n_wavelength) + components (k*n_wavelength) +
    scores (n_stars*k). PCA centers the data (standard convention); Tucker
    methods below do not separately mean-center (tensorly's `tucker()`
    doesn't either, and Stage 2's per-star median-flux normalization is the
    only centering applied project-wide). This is a real asymmetry between
    PCA and the Tucker family worth remembering when comparing budgets --
    noting it here rather than letting it be an implicit, undiscussed
    difference.
  - **Tucker global**: core (r1*r2*r3) + 3 factor matrices (n_stars*r1 +
    block_width*r2 + n_blocks*r3).
  - **Tucker adaptive**: same formula as global, applied independently per
    subclass at that subclass's own HOSVD-energy-threshold ranks, summed
    across subclasses. This is intentionally allowed to cost more total
    parameters than a single global-Tucker call -- paying for separate
    factor matrices per subclass is exactly the tradeoff under test.
  - **Block-independent compression** (named "tucker_blockwise" at first
    write, renamed after Stage 4 review -- see 2026-06-28 entry below):
    interpreted "different rank along the block mode per block" as an
    independent low-rank (= truncated SVD, since a single block sliced out
    of the tensor is only 2-mode) decomposition per block, each with its own
    rank r_b. Cost: r_b*(n_stars + block_width) per block, summed over
    blocks. This was a genuine interpretive choice (the build spec didn't
    fully pin down the mechanism) -- flagging it here as a decision, not a
    discovery.

### Stage 4 checkpoint run (100-star random subset, seed=0)

All 4 methods ran cleanly on a random 100-star subset at one arbitrary
rank/budget each (not matched budgets -- that's Stage 5's job):

| method | rank/config | n_params | rel. Frobenius error | SNR (dB) | runtime (s) |
|---|---|---|---|---|---|
| pca | k=10 | 41645 | 0.0604 | 24.38 | 0.05 |
| tucker_global | (20,20,5) | 6175 | 0.6853 | 3.28 | 0.17 |
| tucker_adaptive | energy=0.95 | 30110 | 0.2402 | 12.39 | 0.30 |
| block_independent | r=5/block | 35000 | 0.0698 | 23.12 | 0.15 |

All reconstructions finite, no NaNs, shapes match input. Tucker global's
much higher error here is expected and not a bug -- it was given a far
smaller param budget (6175) than the other three in this arbitrary
checkpoint config; Stage 5 will match budgets properly before any
cross-method conclusions get drawn. Tucker adaptive saw 27 distinct
subclasses across only 100 stars (~3.7 stars/subclass on average) -- ranks
for the smallest subclasses are necessarily tiny; this will be far less
extreme at the full 2306-star scale and is noted here as context, not an
anomaly.

By-hand verification of `n_params_used` for tucker_global (ranks=(20,20,5),
tensor shape (100,100,35)):
  - core tensor: 20*20*5 = 2000
  - factor U1 (stars): 100*20 = 2000
  - factor U2 (within-block wavelength): 100*20 = 2000
  - factor U3 (blocks): 35*5 = 175
  - total: 2000+2000+2000+175 = 6175, matches the function's returned value exactly.

## 2026-06-28 -- Stage 5 kickoff: renaming "tucker_blockwise"

On review, "tucker_blockwise" / "block-wise Tucker" was the wrong name for
what's implemented: there's no shared tensor structure being exploited
across blocks, just 35 independent per-region truncated-SVD compressions,
each with its own rank. tucker_global and tucker_adaptive both use real
3-way Tucker decomposition with a shared core tensor and shared factor
matrices; this method has none of that. Renamed to "block-independent
compression" everywhere: `methods/tucker_blockwise.py` -> `methods/
block_independent.py`, `blockwise_tucker_compress` ->
`block_independent_compress`, and the `method` column value
`tucker_blockwise` -> `block_independent` for all rows logged from this
point forward (the existing Stage 4 checkpoint row in
`results/sweep_results.csv` keeps its original `tucker_blockwise` label, as
a historical record of what that run was literally called at the time --
only this log's prose was corrected retroactively). The method itself is
unchanged and remains a legitimate, defensible design; only the name was
wrong. A true block-rank-varying 3-way Tucker (shared structure across
blocks, with per-block rank allocation within that shared structure) is a
harder, unimplemented extension -- noted for the eventual summary.md's
Future Work section, not built now.

## 2026-06-28 -- Stage 5: matched-budget sweep, full 2306-star dataset

Target budgets: [85000, 170000, 340000, 600000, 880000] n_params, chosen so
every method (including block_independent, whose floor is 84210 at rank=1
per block -- much higher than PCA's or Tucker's floor, since it pays the
n_stars+block_width cost separately for each of the 35 blocks) has an
achievable config near each target. Per-method search:
  - pca: exact formula, scan k.
  - tucker_global: see bug + fix below.
  - tucker_adaptive: calibrated once by actually running all 22 candidate
    energy thresholds in {0.5, 0.7, 0.8, 0.85...0.995} (full Tucker
    decomposition per threshold, not just rank selection, since the
    interesting quantity -- actual n_params_used -- can only be known by
    running it), then picked the 5 closest to the targets. Thresholds used:
    0.85, 0.92, 0.955, 0.975, 0.985.
  - block_independent: exact formula, scan uniform rank r.

### Bug found and fixed: tucker_global rank search

First sweep attempt used an unconstrained 3D grid search (r1 in 1..15, r2 in
1..80, r3 in 1..35) for the rank tuple closest to each target. This was
wrong: the grid's own maximum (15,80,35 -> 85815 params) is below 3 of the 5
targets, so for those targets the search just returned the grid's ceiling
every time -- tucker_global ended up logged at essentially the same
(15,80,35)-ish rank tuple for 4 of 5 "different" budgets, which would have
made Tucker look artificially flat/stuck instead of actually sweeping the
budget range. Caught this by reading the actual per-run output rather than
trusting that "monotonic = True" meant the sweep was correct -- the
monotonicity check technically passed (a flat, repeated error is trivially
non-increasing), which is exactly the kind of silent failure mode that a
single automated check can miss.

Fixed by replacing the unconstrained grid with a single-parameter family:
r1=r2=r3=r, each independently capped at its own mode's dimension
(n_stars=2306, block_width=100, n_blocks=35) once r exceeds it. This
guarantees every mode is meaningfully resolved as the budget grows (no mode
stuck at rank 1 while another is maxed at full rank with zero compression --
the original grid search's degenerate failure mode), is fast to search, and
is a standard, defensible choice for "fair" Tucker rank allocation at a
target budget. Deleted and re-ran only the 5 affected tucker_global rows
(in both sweep_results.csv and per_subclass_results.csv); the other 3
methods' rows from the first attempt were correct and left untouched.

### Final sweep results (full 2306-star dataset, all 4 methods x 5 budgets)

| method | config | n_params | rel. Frobenius error | SNR (dB) | runtime (s) |
|---|---|---|---|---|---|
| pca | k=14 | 87709 | 0.1669 | 15.55 | 21.3 |
| tucker_global | (27,27,27) | 85590 | 0.5128 | 5.80 | 34.1 |
| tucker_adaptive | energy=0.85 | 81666 | 0.4825 | 6.33 | 11.5 |
| block_independent | r=1 | 84210 | 0.6320 | 3.99 | 1.3 |
| pca | k=28 | 171723 | 0.0746 | 22.54 | 23.3 |
| tucker_global | (43,43,35) | 169398 | 0.3364 | 9.46 | 42.3 |
| tucker_adaptive | energy=0.92 | 171627 | 0.3575 | 8.94 | 20.1 |
| block_independent | r=2 | 168420 | 0.5242 | 5.61 | 1.2 |
| pca | k=56 | 339751 | 0.0442 | 27.09 | 27.8 |
| tucker_global | (70,70,35) | 341145 | 0.1640 | 15.70 | 70.5 |
| tucker_adaptive | energy=0.955 | 337737 | 0.2734 | 11.26 | 11.5 |
| block_independent | r=4 | 336840 | 0.4008 | 7.94 | 1.3 |
| pca | k=99 | 597794 | 0.0340 | 29.37 | 24.4 |
| tucker_global | (101,100,35) | 597631 | 0.0335 | 29.50 | 104.6 |
| tucker_adaptive | energy=0.975 | 611692 | 0.2188 | 13.20 | 11.6 |
| block_independent | r=7 | 589470 | 0.2833 | 10.95 | 1.6 |
| pca | k=146 | 879841 | 0.0290 | 30.76 | 25.7 |
| tucker_global | (150,100,35) | 882125 | 0.0284 | 30.92 | 94.4 |
| tucker_adaptive | energy=0.985 | 921082 | 0.1656 | 15.62 | 12.5 |
| block_independent | r=10 | 842100 | 0.2081 | 13.63 | 1.4 |

All 4 methods individually monotonic (error decreases as budget increases) --
verified, not assumed.

### Reading the results so far (preliminary -- per-subclass breakdown in
results/per_subclass_results.csv not yet analyzed; that's where the actual
rare-subclass hypothesis gets tested, not this global-average table)

PCA dominates global-average error by a wide margin at the 3 lower budgets,
and tucker_global catches up and slightly overtakes it at the 2 highest
budgets (crossover around 600k params). This is not a "PCA trivially wins
everywhere" result -- there's a genuine exception at the top of the sweep --
and it has a clean explanation rather than being a red flag: truncated
SVD/PCA is the *provably optimal* rank-k Frobenius-norm approximation of the
flattened data matrix (Eckart-Young), while Tucker is constrained to the
multilinear block structure we imposed in Stage 3. That constraint costs
accuracy at matched budget unless/until the ranks along the block-width and
block-count modes approach their own dimension ceilings (block_width=100,
n_blocks=35) -- which is exactly where the crossover happens: at the two
highest budgets, r2 and r3 are pinned at or near their max, so tucker_global
degenerates toward "compress along stars only," at which point it stops
paying a multilinear-structure tax and edges past PCA.

block_independent is the worst performer at every budget, also explainable
rather than alarming: its cost formula pays the full (n_stars + block_width)
factor cost *separately for each of the 35 blocks*, with no sharing across
blocks at all -- 35x duplicated overhead instead of the one shared factor
matrix tucker_global and tucker_adaptive get to reuse across every block.
tucker_adaptive sits between tucker_global and block_independent for the
same reason at smaller scale: it pays separate factor matrices per subclass
(48 of them) rather than one shared set across all 2306 stars, trading
global-average accuracy for subclass-specific tailoring. Whether that trade
actually pays off *for rare subclasses specifically* -- the project's actual
hypothesis -- is a per-subclass question this global table can't answer;
that's Stage 6/7's job, not a conclusion to draw here.

Disk usage at end of Stage 5: 1.0GB / 5GB budget (519MB data/, 62MB tensor/,
84KB results/, 448MB venv/) -- effectively unchanged from Stage 4, since no
reconstructed arrays were persisted, per the disk-budget rule.

## 2026-06-28 -- Major data-quality bug found while investigating the
rare-subclass finding: uncorrected sky-line residuals + low-S/N normalization
blowups, contaminating a meaningful fraction of the dataset

While digging into *why* F9 (the single most populous subclass, n=283) was
getting assigned the same minimal HOSVD rank (1,1,1) as singleton subclasses
in tucker_adaptive -- a question raised when presenting the per-subclass
rare-vs-common results above -- the investigation uncovered something much
bigger than a quirk of F9's homogeneity. (For the record: the F9 rank-1
result itself turned out to be mostly an artifact of HOSVD's energy
threshold operating on *uncentered* data, where F9's low coefficient of
variation, std/mean=0.22, lets a single mode capture 97% of raw uncentered
energy despite only 52% of the *centered* (real shape-variation) energy.
That's a separate, smaller methodological note, superseded in importance by
what follows.)

### The bug

226/2306 stars (9.8%) had flux values spiking to +-100-1900 in a dataset
that should be normalized to roughly order-1 magnitude. Traced the spike
*wavelengths* across all 226 stars and found them clustering tightly at
known wavelengths, not scattered randomly:
  - 5570-5590A (147 stars) -- the [OI] 5577A night-sky auroral emission line
  - 6300-6310A (17 stars) -- the [OI] 6300A night-sky auroral line
  - 5890-5900A (8 stars) -- overlaps the real stellar Na D line; investigated
    separately, see below
  - remainder near the grid's blue edge (~3830-3930A), likely a mix of edge
    effects and noise-amplified Ca II H/K cores

`and_mask` doesn't flag any of this -- it only catches pipeline-known defects
(cosmic rays, bad columns), not imperfect sky-subtraction residuals, which
are a separate, well-documented contaminant in fiber spectroscopy that
Stage 2's original "mask bad pixels via and_mask" step was never going to
catch. The reason the residuals blow up to +-1900 instead of staying small:
Stage 2 normalizes each star by dividing by its own median flux. For very
low S/N stars (some as low as 0.01-0.06 -- essentially pure noise), that
median is tiny and noise-dominated, so dividing by it amplifies *any*
artifact -- sky residual or otherwise -- into a huge spike. Confirmed this
isn't fixable by an S/N cut alone: even at S/N>=5, one residual case
remained, so the sky lines needed to be masked at the source.

This directly threatened the validity of prior results: K3 -- one of the 4
"common headline" subclasses used in the rare-vs-common comparison -- had
multiple stars with S/N 0.01-0.06 and spikes to ~1900. RMSE/Frobenius
metrics are extremely sensitive to a handful of such outliers, so the
*common*-subclass side of the comparison (not just rare classes) was
suspect.

### Investigating the Na D region specifically, before touching it

5890-5900A is exactly where the project needs real signal (the stellar Na D
doublet, 5889.95/5895.92A) for Stage 6, so this region got a separate,
careful look before deciding whether to mask it. Pulled the raw pixel
profile for several of the 8 affected stars:
  - The confirmed 5577A sky-line case: a sharp, ~3-pixel-wide spike (rising
    from calm ~1.0 baseline to +10.6, back to calm within 5 pixels) --
    classic narrow unresolved emission-line residual.
  - The Na-D-region cases: a *wider* (~5 pixel), *sustained* depression
    spanning both expected doublet positions (5890A and 5896A), sitting on
    top of an already-noisy surrounding continuum, in spectra with S/N
    1.0-1.2. Checked a third, even-lower-S/N (0.495) case and found generic
    noise chaos instead of a clean doublet -- consistent with "real but
    badly noise-amplified absorption," not a discrete injected artifact.

Conclusion: genuine (if noise-amplified) stellar Na D absorption, not sky
contamination. **Did not mask this region.** The S/N floor (below) removes
these specific low-S/N cases anyway, without deleting real signal from
better-S/N stars' Na D measurements.

### The fix

1. **Sky-line masking**: added explicit masking (interpolate over, same
   mechanism as and_mask) for 5577.34, 6300.30, and 6363.78A (the weaker
   auroral companion of 6300, which also showed up as its own small cluster
   in the data), +-3A, applied before normalization. Confirmed via the same
   wavelength-clustering check that this is the right set: doesn't touch Na
   D. After this alone (no S/N floor yet), extreme-outlier count dropped
   from 226 to 166; the remaining cases were now dominated by stars with
   S/N<2 showing generic noise blow-up rather than the specific sky lines
   (144/166 of the remainder had S/N<2) -- i.e. sky-line masking did its job;
   what's left is a genuinely separate, S/N-driven problem.

2. **S/N floor**: looked for a literal histogram gap in S/N the same way as
   the original bad-pixel-fraction cutoff -- the distribution is smooth and
   continuous, no gap exists. Instead found a real *knee*: the rate of
   residual contamination (stars with max|flux|>10 among those at or above a
   given S/N cutoff) declines smoothly from 7.2% and goes completely flat at
   exactly 1 remaining star from S/N~3.75 all the way out to S/N~6.25+ (that
   one persistent case, a S/N=8.0 G8 star with a mild max deviation of 15.5,
   looks like an unrelated minor issue, not the same mechanism). So S/N=3.75
   is the principled "fully clean" cutoff -- but it excludes 740/2306 stars
   (32%) and disproportionately guts the cool/red subclasses central to this
   project's hypothesis (M5: 192->17, M6: 46->1, M4.5: 81->12), because M
   dwarfs are intrinsically fainter and systematically have lower S/N in this
   survey. Using a cutoff that "cleans" the data by destroying the exact
   population the project is about would be the wrong tradeoff.

   Chose **S/N>=1.0** instead: not a round number, but the standard
   "marginally detected" boundary in spectroscopy (signal and noise are the
   same size at S/N=1). Costs 86 stars (3.7%), kills only 2 subclasses (both
   already down to a single star), and removes nearly all of the
   *catastrophic* (100-1900 magnitude) outliers, since those were
   overwhelmingly below S/N=1 already. Leaves some modest (10-50 magnitude)
   residual noise-amplification in S/N 1-4 stars -- an acknowledged
   limitation, not a hidden one.

After both fixes: 2220 stars kept (down from 2306), 46 subclasses (down from
48, lost A3 and B6, both n=1). Catastrophic outliers (max|flux|>100):
eliminated entirely (0 remaining, down from 25). max|flux|>50: 2 remaining
(down from 38). Re-ran the Stage 2 checkpoint plot: still clearly real
stellar spectra (continuum + Balmer lines + TiO bands, varying correctly by
type), with one small visible residual bump near 5577A in one curve --
disclosed, not hidden.

### Redone: Stage 3 tensor, Stage 4 checkpoint, Stage 5 full sweep

Tensor rebuilt from the corrected data: same grid bounds (the contamination
didn't change which stars defined the wavelength-coverage intersection), same
35-block layout, new shape (2220, 100, 35). Stage 4 checkpoint re-run on a
fresh 100-star subset: by-hand n_params_used verification for tucker_global
again matched exactly (6175=6175). Full Stage 5 sweep re-run on all 2220
stars, same 5 target budgets, same method-by-method search logic (already
fixed in Stage 5's first pass) -- this is the first time that search logic
has run on uncontaminated data.

**Global sweep table changed substantially.** Before the fix, PCA dominated
by a wide margin at low-to-mid budgets (rel. Frobenius error as low as 0.029
at the top budget) and all 4 methods spanned a huge range (0.028-0.632).
After the fix, all 4 methods cluster tightly together (0.11-0.29 across the
whole sweep), and PCA's advantage is mostly *gone* -- tucker_global edges
ahead of PCA at every budget now, not just the top two. Mechanistic read:
relative Frobenius error's denominator (||X||_F) was being massively
inflated by a tiny number of extreme contaminated pixels in the *original*
data; PCA's SVD, which optimizes exactly for Frobenius-norm-explained
variance, was likely spending its first few components capturing those few
huge-magnitude anomalies (the single fastest way to reduce squared error),
which made its aggregate metric look very good while not necessarily
reflecting genuinely better reconstruction of real stellar spectral
structure for the bulk of normal stars. This means **the original "PCA
dominates" headline finding was substantially an artifact of the
contamination, not a real property of the comparison.**

### The actual question asked: does the rare-vs-common finding survive?

Side-by-side, mean relative-Frobenius-error gap (rare subclasses minus the
4 common-headline subclasses F9/M5/F5/K3), same format as before:

**BEFORE (contaminated data, 2306 stars):**

| n_params (~) | pca | tucker_global | tucker_adaptive | block_independent |
|---|---|---|---|---|
| 85k | +0.374 | +0.127 | -0.051 | +0.145 |
| 170k | +0.294 | +0.113 | -0.003 | +0.141 |
| 340k | +0.103 | +0.079 | -0.010 | +0.147 |
| 600k | +0.059 | +0.056 | -0.016 | +0.171 |
| 880k | +0.059 | +0.057 | -0.010 | +0.172 |

**AFTER (sky-line-masked + S/N>=1.0, 2220 stars):**

| n_params (~) | pca | tucker_global | tucker_adaptive | block_independent |
|---|---|---|---|---|
| 85k | +0.078 | +0.081 | +0.055 | +0.078 |
| 170k | +0.080 | +0.082 | +0.035 | +0.079 |
| 340k | +0.085 | +0.086 | +0.016 | +0.076 |
| 600k | +0.087 | +0.087 | -0.001 | +0.073 |
| 880k | +0.087 | +0.085 | -0.008 | +0.069 |

**Honest verdict: the finding is real but considerably weaker than first
reported, and one piece of it (block_independent) mostly disappears.**

- `tucker_adaptive` is *still* the only method whose rare-class gap shrinks
  to ~zero/slightly negative -- but now only at the top 2 of 5 budgets
  (600k, 880k), not at every budget as the contaminated data suggested. At
  low-mid budgets it still has the smallest gap of the 4 methods (e.g. 0.055
  vs ~0.078-0.081 at 85k) -- a real, smaller advantage, not nothing.
- `pca` and `tucker_global` now show *nearly identical*, consistently
  positive gaps (~0.08-0.09) at every budget -- the previously dramatic
  difference between them was largely a contamination artifact.
- `block_independent`'s previous standout-worst behavior (gap roughly double
  the others, +0.145 to +0.172) has **mostly evaporated**: it now tracks
  PCA/tucker_global closely (+0.069 to +0.078). The original claim that
  block-independent compression specifically fails rare subclasses doesn't
  hold up -- it's unremarkable once the data is clean.

So: don't oversell this. The core, defensible claim after the fix is
narrower than originally stated: *per-subclass adaptive rank allocation
(tucker_adaptive specifically, not block-independent compression) reduces,
and at high budgets eliminates, the rare-subclass performance penalty that
every other method shows; the effect is clearest at high budgets and present
but smaller at low budgets.*

### Robustness check: S/N>=2.0 (stricter cutoff, 1945 stars, 41 subclasses)

Re-filtered the already-cleaned (sky-line-masked, S/N>=1.0) data down to
S/N>=2.0, rebuilt the tensor, re-ran the full sweep:

| n_params (~) | pca | tucker_global | tucker_adaptive | block_independent |
|---|---|---|---|---|
| 83k | +0.086 | +0.081 | +0.032 | +0.094 |
| 170k | +0.084 | +0.080 | +0.016 | +0.082 |
| 340k | +0.082 | +0.080 | +0.004 | +0.077 |
| 600k | +0.079 | +0.077 | -0.002 | +0.073 |
| 880k | +0.070 | +0.067 | -0.005 | +0.069 |

Same qualitative pattern, slightly cleaner: tucker_adaptive's gap declines
monotonically from +0.032 to -0.005, crossing to ~zero at the same relative
point in the budget range (4th of 5 budgets); the other 3 methods stay
consistently positive in the same 0.07-0.09 band throughout. The finding is
not an artifact of exactly where the S/N>=1.0 line was drawn -- it holds up
under a meaningfully stricter, smaller-sample cut.

### What this episode says about process

Two real bugs were caught only by going back and asking "why" about a
result that looked interesting (the F9 rank question) rather than accepting
a clean-looking number. Neither bug would have been caught by the
monotonicity check or any other single automated sanity check already in
place -- both needed someone to actually look at raw pixel values and ask
whether a number made physical sense. Worth remembering for Stage 6/7: a
plausible-looking, mechanistically-explainable result is not the same as a
verified one.

Disk usage after this episode: 1.0GB / 5GB budget (502MB data/, 59MB
tensor/, 280KB results/, 448MB venv/) -- the robustness-check sweep added a
few hundred KB of CSVs, negligible against budget.

## 2026-06-28 -- Stage 6: equivalent-width check, results/FINDINGS.md created

Created `results/FINDINGS.md` as a second, overwrite-style document
alongside this append-only log -- current understanding only, every claim
traced to a source file. See that file for the current state of the
rare-subclass finding; not duplicated here.

Built `experiments/equivalent_width_check.py`: computes Ca II K, Na D, and
H-alpha equivalent width on original vs. reconstructed spectra at the
mid-range (~340k param) headline budget, reusing the exact configs already
logged in Stage 5 (pca k=57, tucker_global ranks=(71,71,35),
tucker_adaptive energy=0.97, block_independent r=4). No reconstructed
arrays persisted to disk, per the Stage 4/5 disk-budget rule -- only the
EW values and % errors.

Per-line local-noise exclusion applied first (max|flux|>10 within the EW
window -> excluded with reason, not silently dropped): Na D much worse
affected (17/2220) than Ca II K (1/2220) or H-alpha (2/2220), consistent
with the Stage 2 finding that low-S/N cool stars show genuine but
noise-amplified absorption right at Na D.

### Three real bugs found and fixed in the EW methodology itself, in order

1. **Ca II K continuum-fit window included the separate Ca II H line**
   (3968.47A) without excluding it. First run gave nonsensical results
   (mean % error 1000+ for tucker_global at Ca II K specifically, the only
   line with an unexcluded second strong line in its fit window). Fixed by
   adding Ca II H (3958-3978A) as a second exclude_region when fitting Ca II
   K's continuum. Helped, but did not fix the deeper problem below -- after
   this fix alone, Ca II K's mean was still wildly above its median
   (visible regardless of which line, so this wasn't the dominant cause).

2. **No validity check on the fitted continuum itself.** Traced the single
   most extreme EW value in the whole dataset (-28117A for a Ca II K
   measurement) directly to its continuum fit dipping to -0.0102 (negative)
   inside the line core -- dividing flux by a near-zero/negative
   "continuum" produces enormous or sign-flipped EW values with no relation
   to real line strength. Added an explicit check: if the fitted continuum
   drops below 0.2 anywhere within the line core, the measurement is
   rejected as a `ContinuumFitFailure` and excluded with that exact reason,
   rather than silently producing a garbage number. This is a precise,
   mechanistic criterion (the literal mathematical failure condition), not
   a percentile-based guess. Caught 574/2220 stars for Ca II K specifically
   (the line whose continuum fit window is narrowest relative to its
   absorption depth), only 18/2220 for Na D, 1/2220 for H-alpha.

3. **Percent error is mathematically unstable when the true EW is small**,
   which is not a bug but is easy to mistake for one if not checked: e.g. an
   A4 star with a genuinely weak (real, physically expected -- Ca II K is
   weak in hot stars, consistent with the Stage 2 EW-margin check) Ca II K
   line at ew_original=0.0014A, reconstructed at 1.68A, gives a "percent
   error" of 121564% from an absolute difference of under 2A. This is a
   known pathology of relative-error metrics near a zero denominator, not a
   reconstruction failure. Did not exclude these cases (the small EW values
   are real, not artifacts) -- instead, report median percent error
   (robust to this) and absolute EW error in Angstroms (scale-meaningful,
   not pathological near zero) as the primary statistics, alongside the
   spec-defined mean for completeness, with this caveat stated plainly
   rather than letting the mean stand unexplained.

### Result, after all three fixes (clean, consistent across 3 independent metrics)

| | Ca II K (median %, median A) | Na D (median %, median A) | H-alpha (median %, median A) |
|---|---|---|---|
| pca | 22.21%, 1.462A | 26.83%, 0.614A | 25.97%, 0.451A |
| tucker_global | 21.65%, 1.408A | 24.48%, 0.562A | 24.56%, 0.426A |
| block_independent | 15.70%, 0.946A | 26.11%, 0.621A | 33.97%, 0.599A |
| tucker_adaptive | **97.87%, 3.730A** | **92.54%, 1.480A** | **94.50%, 1.733A** |

`tucker_adaptive` is roughly 3-4x worse than every other method at
preserving equivalent width, on all 3 lines, by both a percentile-robust
relative metric and an absolute one -- not an artifact of the near-zero-
denominator issue (the gap shows up identically in the absolute-Angstrom
numbers, which don't have that pathology). This is a genuine, important
qualifier on the Stage 5 per-subclass finding: `tucker_adaptive`'s
rare-subclass advantage in aggregate RMSE does not extend to preserving the
specific line strengths that equivalent width -- and therefore real
astronomical interpretation of these spectra -- depends on. Mechanistic
read (not yet directly verified the way the Section 2 mechanism was):
`tucker_adaptive`'s within-block wavelength-mode rank is chosen by the same
per-subclass aggregate energy threshold as the star- and block-modes, which
optimizes for *overall* reconstruction fidelity per subclass, not
specifically for sharp narrow-line fidelity -- it may be allocating
relatively less effective resolution to line cores than the other 3
methods do at a matched total budget. Logged as an open question in
results/FINDINGS.md, not asserted as confirmed.

Full per-measurement results: `results/equivalent_width_results.csv`.
Exclusions with reasons: `results/equivalent_width_excluded.csv`.

## 2026-06-28 -- Bug found while checking for remaining bugs: wrong "common"
group in the S/N>=2.0 robustness check

Asked myself what the most likely unverified remaining bug was, rather than
waiting to stumble on one. Most concrete candidate: the rare-vs-common
comparison hardcodes `common_subclasses = ['F9','M5','F5','K3']` in
multiple places (Section 2/3/4 of FINDINGS.md) -- checked whether that's
still actually the top-4 most common subclasses in the S/N>=2.0 robustness
subset, since population rankings can shift under a different filter.

They had: M5 -- intrinsically faint, so a stricter S/N cut thins it out
disproportionately (same mechanism noted back at the original S/N-floor
decision) -- drops from rank 2 (178 stars) in the S/N>=1.0 dataset to rank 9
(68 stars) in the S/N>=2.0 subset. The actual top-4 there is `F9/F5/K3/K5`,
not `F9/M5/F5/K3`. The robustness-check table in FINDINGS.md Section 4 had
been computed against the wrong comparison group.

Recomputed with the correct group. Conclusion is unchanged (tucker_adaptive
gap still declines monotonically, still crosses to ~zero at the same
relative point in the budget sweep), and if anything slightly cleaner: the
other 3 methods' gaps are slightly larger (~0.07-0.12 vs the previously
reported ~0.07-0.09) once measured against the right baseline. Also
re-checked the contaminated (n=2306) and S/N>=1.0 (n=2220) datasets' top-4
lists directly -- both are genuinely `{F9,M5,F5,K3}`, just in a different
internal order, so those two tables were not affected, only the S/N>=2.0
one. FINDINGS.md Section 4 corrected in place.

General lesson for Stage 7: any hardcoded subclass list (or any other
derived constant) needs to be re-verified per dataset variant, not assumed
to carry over -- exactly the kind of thing that's easy to miss because the
code runs without error and produces a plausible-looking number.

## 2026-06-28 -- Checking whether the flat-line issue recurs across the full
Stage 5 sweep (it does, extensively)

The Stage 6 mechanism investigation found `tucker_adaptive` reconstructing
an F9 star as a dead flat line (degenerate rank (1,1,1)) at the ~340k
budget. Asked: does this happen at the other 4 Stage 5 budgets too, and for
which subclasses, and how many total stars does it affect?

Method: for each of the 5 energy thresholds actually used in the Stage 5
sweep (0.93, 0.95, 0.97, 0.98, 0.985 -- pulled directly from
`results/sweep_results.csv`, not re-chosen), ran
`tucker_adaptive._hosvd_energy_rank` for every one of the 46 subclasses and
checked for ranks == (1,1,1).

**Result: pervasive, and concentrated in the common subclasses, not spread
evenly.**

Fraction of all 2220 stars sitting behind a degenerate (1,1,1)
reconstruction, by budget:

| threshold | n_params | subclasses degenerate | stars degenerate | % of dataset |
|---|---|---|---|---|
| 0.93 | 82,499 | 20/46 | 1458 | 65.7% |
| 0.95 | 167,714 | 13/46 | 1089 | 49.1% |
| 0.97 | 368,674 | 7/46 | 804 | 36.2% |
| 0.98 | 608,339 | 5/46 | 648 | 29.2% |
| 0.985 | 814,750 | 3/46 | 238 | 10.7% |

Per-subclass detail for the 4 "common" subclasses used in the headline
rare-vs-common comparison:

| Subclass | n_stars | 0.93 | 0.95 | 0.97 | 0.98 | 0.985 |
|---|---|---|---|---|---|---|
| F9 | 282 | FLAT | FLAT | FLAT | FLAT | (1,1,2) |
| F5 | 180 | FLAT | FLAT | FLAT | FLAT | FLAT |
| K3 | 165 | FLAT | FLAT | (3,7,5) | (10,19,9) | (16,28,13) |
| M5 | 178 | (52,34,16) | (70,43,21) | (93,54,26) | (109,63,28) | (119,68,30) |

F5 is flat at every single budget tested. F9 is flat at 4 of 5 (only gets
the barest non-degenerate structure, (1,1,2), at the highest budget). K3 is
flat at the 2 lowest budgets. M5 -- despite being a similarly large,
common subclass -- is never degenerate at any threshold tested. So even
within the 4-subclass "common" comparison group, the members behave
completely differently from each other: this is not "common subclasses are
systematically deprioritized," it's "2 or 3 *specific* common subclasses
happen to trigger a degenerate-rank failure mode that a 4th does not."

**Why this matters for interpretation, not for the data's correctness**:
the rare-minus-common gap numbers in the Stage 5 table and Section 2 of
FINDINGS.md are accurate measurements of what actually happened. But "common
subclass error is high" at low-to-mid budgets is, to a substantial degree,
"2-3 of the 4 common subclasses are being represented by a single flat
template with zero spectral information," not "common subclasses are
reconstructed adequately but less efficiently than rare ones." The
mechanism explanation already on record (uncentered HOSVD energy threshold
satisfied at rank 1 when a subclass's coefficient of variation is low
relative to its mean, from the original 2026-06-27 F9 investigation) is the
same root cause -- this entry extends that finding from "F9 specifically, at
one budget" to "F9 and F5 (always) and K3 (sometimes), across most of the
sweep, affecting up to two-thirds of the entire dataset at the lowest
budget." Updated FINDINGS.md Section 2 with this caveat, stated as
precisely as the original claim -- the headline finding (the gap exists, is
reproducible, and `tucker_adaptive` is uniquely insulated from it) stands,
but "adaptive rank allocation helps rare classes" is the wrong frame for
*why*; "the energy-threshold mechanism's blindness to population size
happens to be harmless for tiny subclasses and harmful for several large
ones" is the accurate one.

Not yet checked: whether any *rare* subclasses also show non-trivial
(rank > n_s would be impossible, but rank meaningfully resolving real
structure rather than just defaulting to the forced minimum) representations,
or whether literally all 21 rare subclasses are at the forced-exact floor
regardless of threshold. Worth a future check if this distinction matters
for the paper.

## 2026-06-28 -- Disentangling star-axis insulation from intrinsic
wavelength-domain compressibility for the rare-class advantage

Asked: is the rare-class advantage genuinely about the star-axis insulation
mechanism, or partly because rare subclasses are intrinsically easier to
compress along the wavelength/block axes for unrelated reasons (e.g. M
dwarfs' smoother TiO-band spectra)?

First checked the premise. Rare-subclass composition (21 subclasses, 112
stars total): `A9`:17, `F6`:17, `A1`:12, `B5`:11, `A5`:8, `A8`:7, `G5`:6,
`B3`:6, `G1`:4, `M7`:3, `K4`:3, `B9`:3, `G9`:3, `F3`:3, `B8`:2, `M8`:2,
`O8`:1, `G0.5`:1, `B2`:1, `M9`:1, `G3`:1. This is dominated by A/B-type (hot)
stars, not M dwarfs -- only 6/112 rare stars are M-type. The "M dwarfs are
smoother" framing doesn't describe this dataset's actual rare population.

Designed a controlled test to isolate the wavelength/block-mode question
from the star-axis effect: for 4 common subclasses (F9, F5, K3, M5) and 5
moderately-sized rare subclasses (A9, F6, A1, B5, A5 -- chosen for having
enough stars, 8-17, to make the comparison meaningful rather than trivial),
ran Tucker decomposition with the star-mode rank forced to `r1=n_s`
(mathematically exact for every subclass, common and rare alike -- this
removes the star-axis confound entirely for both groups) and swept
`r2=r3=k` from 1 to 20, measuring relative Frobenius error.

Result:

| Subclass | n_stars | k=1 | k=5 | k=12 | k=20 |
|---|---|---|---|---|---|
| F9 | 282 | 0.1298 | 0.1040 | 0.0934 | 0.0816 |
| F5 | 180 | 0.1207 | 0.0878 | 0.0748 | 0.0639 |
| K3 | 165 | 0.2093 | 0.1888 | 0.1686 | 0.1489 |
| M5 | 178 | 0.4966 | 0.4277 | 0.3956 | 0.3570 |
| A9 | 17 | 0.3919 | 0.2654 | 0.2319 | 0.2007 |
| F6 | 17 | 0.4573 | 0.3315 | 0.2980 | 0.2602 |
| A1 | 12 | 0.2360 | 0.2075 | 0.1800 | 0.1539 |
| B5 | 11 | 0.3552 | 0.3010 | 0.2665 | 0.2292 |
| A5 | 8 | 0.3301 | 0.2905 | 0.2586 | 0.2214 |

With the star-axis confound removed for everyone, F9 and F5 are the *most*
wavelength-compressible subclasses tested -- lower error than every rare
subclass at every k, not higher. K3 and M5 (also common) are comparable to
or worse than the rare group. This directly contradicts "rare subclasses
are intrinsically easier to compress in the wavelength dimension" -- if
anything the relationship runs the other way for the two subclasses (F9,
F5) that drive most of Section 2's flat-line effect.

Conclusion: the rare-class advantage is genuinely attributable to the
star-axis insulation mechanism (exact rank when n_s is small), not to
rare subclasses having simpler spectra for unrelated physical reasons. This
makes F9/F5's poor real-world aggregate performance more notable, not less:
they are easy to compress in the dimension that matters once the star axis
is fixed, so their bad performance in the actual sweep is attributable
almost entirely to the forced degenerate star-mode rank, with no
wavelength-domain disadvantage compounding it. Updated FINDINGS.md Section 2
with this confirmation. Not tested: whether this generalizes beyond the
specific 4 common / 5 rare subclasses sampled (would need a broader sweep
across all 46 subclasses to claim full generality).

## 2026-06-28 -- Resolving whether Stage 6 (equivalent width) is the same
finding as Stage 5 (degenerate rank) or a separate one. Priority check
before Stage 7: this determines whether the paper has one finding or two.

### Step 1: which subclasses are degenerate on the axes that actually
destroy line depth

The Stage 5 degenerate-rank check used the literal triple (1,1,1). But
what actually erases a single star's line structure is the wavelength-mode
rank (r2) and block-mode rank (r3) -- r1=1 alone (forced for tiny
subclasses) doesn't prevent real structure if r2/r3 are adequate, as seen
for several n=1 singleton subclasses below. Recomputed at threshold=0.97
(the exact Stage 6 headline config) for all 46 subclasses, flagging
`r2<=1 or r3<=1` as degenerate on the relevant axes:

Degenerate (`r2<=1` or `r3<=1`): `F9`(282), `F5`(180), `K1`(128), `A0`(113),
`G2`(57), `K7`(43), `A8`(7), `O8`(1) -- 811/2220 stars (36.5%), more
subclasses than the literal-(1,1,1) check caught for Stage 5's table.
Notably, several true singleton (n=1) subclasses -- `B2`, `G0.5`, `G3`,
`M9` -- get *non*-degenerate wavelength/block ranks (15-17) despite r1=1:
a single star's own true spectral structure requires real rank to explain
97% of its energy, so HOSVD correctly assigns it real rank; the degenerate
failure is specific to *large, DC-dominated* subclasses, not a generic
consequence of small r1.

### Step 2: split the actual Stage 6 EW results by this exact criterion

Re-grouped `results/equivalent_width_results.csv` by whether each star's
subclass is in the degenerate set above, for `tucker_adaptive` and the
other 3 methods, median % error and median absolute error (A):

**tucker_adaptive:**

| Line | Non-degenerate median % | Non-degenerate median A | Degenerate median % | Degenerate median A |
|---|---|---|---|---|
| Ca II K | 25.80% | 1.552A | 99.70% | 7.228A |
| Na D | 48.33% | 1.609A | 96.81% | 1.315A |
| H-alpha | 81.06% | 1.265A | 97.55% | 2.181A |

**Other 3 methods, non-degenerate group only (for comparison):**

| Line | pca | tucker_global | block_independent |
|---|---|---|---|
| Ca II K | 32.76% | 31.67% | 21.72% |
| Na D | 27.22% | 25.30% | 26.30% |
| H-alpha | 43.16% | 42.58% | 50.22% |

### Step 3: direct answer -- it's line-dependent, not one clean verdict

- **Ca II K: substantially the SAME finding as Stage 5.** Once restricted
  to non-degenerate subclasses, `tucker_adaptive`'s Ca II K error (25.80%)
  is *better than 2 of the 3* other methods (pca 32.76%, tucker_global
  31.67%) and only somewhat behind block_independent (21.72%). The original
  "92-98% worse" headline for this line was driven almost entirely by the
  degenerate-rank subclasses (`F9`, `F5` foremost).
- **Na D and H-alpha: a genuine, separate problem survives.**
  `tucker_adaptive` is still ~1.6-1.9x worse than every other method on
  these two lines even among non-degenerate subclasses (Na D: 48.33% vs
  25-27%; H-alpha: 81.06% vs 42-50%). This is real, independent evidence,
  not a restatement of the Stage 5 mechanism.

### Step 4: characterizing the separate Na D / H-alpha problem -- partial
explanation only, stated honestly

Tested the user's proposed mechanism (per-subclass model preserves broad
continuum shape but disproportionately distorts the narrow line core) by
computing, for non-degenerate-subclass stars only, the pixel-level relative
error *inside* each line's EW core window vs. the *rest* of that block, and
the ratio between them, for all 4 methods:

| Line | pca ratio | tucker_global ratio | tucker_adaptive ratio | block_independent ratio |
|---|---|---|---|---|
| Ca II K | 1.068 | 1.092 | 1.088 | 1.027 |
| Na D | 1.056 | 0.995 | **1.261** | 1.125 |
| H-alpha | 1.229 | 1.191 | 1.229 | 1.089 |

For **Na D**, this mechanism holds up directly: `tucker_adaptive`'s
core/rest error ratio (1.261) is clearly elevated above every other method
(0.995-1.125) -- it specifically distorts the narrow line core
disproportionately more than the surrounding continuum, more than the
other 3 methods do.

For **H-alpha**, this mechanism does **not** explain the result:
`tucker_adaptive`'s ratio (1.229) is statistically tied with `pca`'s
(1.229) -- both show the same degree of core-vs-continuum pixel error
amplification, yet `tucker_adaptive`'s actual EW percent error (81.06%) is
nearly double `pca`'s (43.16%). Pixel-level RMS error in the core region
does not explain the EW gap for this line. The most likely remaining
explanation -- not yet tested -- is that EW is sensitive to the *shape*
and *alignment* of the reconstructed dip (e.g. systematic narrowing,
broadening, or wavelength-shift of the line profile), not just the
magnitude of pointwise deviation that RMSE/the core-rest ratio captures;
two reconstructions with similar pixel-wise RMS error inside the line core
could integrate to very different equivalent widths if one is shape-
distorted and the other is upright-but-noisy. This is flagged as an open,
unresolved mechanism for H-alpha specifically, not asserted as solved --
stating this honestly rather than forcing a tidy single explanation across
all 3 lines.

### Conclusion for the paper

This is **two findings, not one, and not a single combined one either**:
1. The degenerate per-subclass rank issue (Stage 5), which also explains
   most of the original Ca II K equivalent-width result -- presented as one
   root cause with two symptoms (aggregate RMSE and Ca II K specifically).
2. A second, independent, and only partially-explained line-fidelity
   problem specific to Na D and H-alpha, present even when the per-subclass
   rank is adequate -- real evidence, not an artifact of finding #1, but
   the mechanism is only confirmed for Na D (disproportionate narrow-core
   distortion) and remains genuinely open for H-alpha.

Updated FINDINGS.md Section 5 to state both halves of this precisely,
replacing the earlier single-mechanism (not-yet-verified) hypothesis.

## 2026-06-28 -- H-alpha mechanism resolved: systematic amplitude
underestimation, not noise -- the core/rest ratio test measured the wrong
property

Followed up on the flagged-as-open H-alpha question: is the gap about
*direction* (systematic under/over-estimation of line depth) rather than
*magnitude* of error, which the core/rest pixel-RMS ratio test couldn't
have distinguished (RMS is sign-blind)?

Computed the signed error (`ew_reconstructed - ew_original`) for all 3
lines, non-degenerate-subclass stars only:

| Line | Method | mean signed error | % of measurements underestimated | mean ew_original | mean ew_reconstructed |
|---|---|---|---|---|---|
| Ca II K | pca / tucker_global / block_independent | +0.18 / +0.26 / -0.26 | 47-53% | ~6.0-6.1 | ~5.7-6.3 |
| Ca II K | **tucker_adaptive** | **-0.75** | **58.8%** | 6.44 | 5.68 |
| Na D | pca / tucker_global / block_independent | +0.12 / +0.03 / +0.06 | 52-56% | ~3.13 | ~3.16-3.25 |
| Na D | **tucker_adaptive** | **-0.47** | **62.7%** | 3.16 | 2.69 |
| H-alpha | pca / tucker_global / block_independent | +0.07 / +0.07 / +0.06 | 47-55% | 1.249 | ~1.31-1.32 |
| H-alpha | **tucker_adaptive** | **-0.74** | **70.4%** | 1.249 | **0.508** |

The other 3 methods are essentially unbiased on every line (signed error
near zero, ~50/50 split between over- and under-estimation -- balanced
noise, exactly what the core/rest magnitude test would predict for them).
`tucker_adaptive` shows a clear, one-directional, systematic
underestimation on **all 3 lines**, not just H-alpha -- confirms the user's
hypothesis that this is amplitude/depth underestimation, not scatter.

**The key additional finding**: the absolute bias is roughly *constant*
across lines (-0.75A, -0.47A, -0.74A for Ca II K / Na D / H-alpha
respectively) -- H-alpha isn't suffering a *larger* distortion, it's
suffering the *same* absolute distortion as the other two lines. What
differs is each line's typical true EW scale: Ca II K's mean true EW
(6.44A) and Na D's (3.16A) are large enough that a ~0.5-0.75A absolute bite
is a modest 12-15% relative hit, while H-alpha's mean true EW (1.25A) is
small enough that the *same* absolute bite removes ~59% of it --
`tucker_adaptive` recovers only 40.7% of the true H-alpha line strength on
average (vs ~85-88% for Ca II K/Na D, and ~100-105%, unbiased, for the
other 3 methods on every line).

This fully resolves the previously-flagged-as-open H-alpha mechanism: it is
not a separate, line-specific failure mode requiring its own explanation --
it's the *same* systematic-underestimation mechanism present on all 3
lines, made disproportionately visible in H-alpha's percent-error metric
specifically because H-alpha has the smallest absolute EW scale of the 3
required lines in these spectra. Likely root cause (plausible, consistent
with the truncated within-block wavelength-mode rank, but not separately
re-verified beyond this evidence): a low-rank wavelength-mode basis acts
like a low-pass filter, attenuating sharp/deep features by a roughly
fixed amount regardless of the specific line, which a non-degenerate but
modest per-subclass rank (see Section 2's per-subclass rank table -- most
non-degenerate subclasses get r2 well below tucker_global's r2=71 at this
budget) would produce naturally. Updated FINDINGS.md Section 5 to replace
the "H-alpha mechanism unresolved" framing with this confirmed explanation.

## 2026-06-28 -- Correcting Section 2: degenerate rank suppresses, not
drives, the common-subclass error (found while building Stage 7's figures)

While building the per-subclass bar chart for Stage 7 (eval/plots.py), the
degenerate (flat-line) subclasses showed visibly *lower* error than most
non-degenerate ones -- the opposite of what FINDINGS.md Section 2 claimed
("F9/F5 being flat lines ... drives most of the 'common subclasses do
worse' appearance"). Stopped immediately to verify rather than proceeding
to the report, per the standing rule that a final-writeup stage doesn't get
less scrutiny than earlier ones.

### Verifying the reversal

Pulled `tucker_adaptive`'s per-subclass error for `F9`, `F5` (degenerate at
nearly every budget) vs `M5`, `K3` (the other two original "common"
members) across all 5 clean-dataset budgets, filtering correctly this time
to only the 5 actual clean (`n_stars=2220`) `n_params_stored` values (a
naive query without that filter double-counts rows, since
`per_subclass_results.csv` has no `n_stars` column and silently contains
both the contaminated and clean runs together -- caught this ambiguity
while redoing the query cleanly):

| n_params | F9 | F5 | M5 | K3 | Common (all 4, original definition) |
|---|---|---|---|---|---|
| 82,499 | 0.1298 | 0.1207 | 0.3633 | 0.2093 | 0.2058 |
| 167,714 | 0.1298 | 0.1207 | 0.3256 | 0.2093 | 0.1963 |
| 368,674 | 0.1298 | 0.1207 | 0.2692 | 0.1900 | 0.1774 |
| 608,339 | 0.1298 | 0.1207 | 0.2282 | 0.1731 | 0.1629 |
| 814,750 | 0.1298 | 0.1207 | 0.1975 | 0.1603 | 0.1521 |

`F9` and `F5`'s error is **exactly constant** across every budget (their
reconstruction literally doesn't change once degenerate), and that constant
value (~0.12-0.13) is *lower* than `M5` and `K3`'s error at every budget,
including the highest. The mixed 4-subclass average is pulled down toward
F9/F5's low constant value, especially at low budgets where M5/K3 are very
bad (0.29-0.36) -- i.e. the degenerate members make "common" look *better*
than its genuinely-compressed members alone would, the opposite of the
original claim.

### Why: relative Frobenius error rewards getting the DC level right, independent of structure

This dataset is normalized (median flux ~1 per star) but never
mean-centered. Relative Frobenius error's squared-error budget is therefore
dominated by how well a reconstruction matches each star's *mean/DC flux
level*, not by whether it captures real line/continuum shape (a small
fraction of total squared energy by comparison -- exactly the point
established in the original 2026-06-27 F9 uncentered-vs-centered-energy
investigation, just not connected to its consequence for the *aggregate
sweep metric* until now). A degenerate rank-1 HOSVD fit, by construction,
captures whatever single direction explains the most *uncentered* energy --
which for a low-coefficient-of-variation subclass like F9/F5 is
overwhelmingly the DC level itself. The resulting flat-line reconstruction
nails that level and scores deceptively well on relative Frobenius error,
despite zero real spectral information.

**General conclusion, stated for the paper**: relative Frobenius error (or
any uncentered aggregate pixelwise metric) cannot be trusted to detect a
degenerate/flat-line reconstruction. A structure-sensitive metric is
required -- equivalent width is exactly that, which is why Stage 6 caught
the `F9`/`F5` degenerate-rank problem (via the bad Ca II K EW result) that
Stage 5's own RMSE-based sweep never flagged on its own. This is a genuine
methodological finding in its own right, not just a bookkeeping fix.

### Recomputing the headline comparison with a corrected "common" group

Redefined "common" as every subclass with >=20 stars that is **not**
degenerate (wavelength-mode or block-mode rank <=1) at that specific
budget -- built and saved `results/degenerate_subclass_analysis.csv` (all
46 subclasses x 5 budgets x ranks) as the source of truth, rather than
leaving this as an ad hoc inline computation as in earlier entries.
Membership ranges from 11 subclasses (82,499 params) to 21 (814,750 params).
Applied the *same* corrected grouping to all 4 methods:

| n_params (~) | pca | tucker_global | tucker_adaptive | block_independent |
|---|---|---|---|---|
| 85k | -0.0132 | -0.0073 | -0.0293 | -0.0227 |
| 170k | +0.0038 | +0.0075 | -0.0290 | +0.0075 |
| 340k | +0.0223 | +0.0255 | -0.0247 | +0.0270 |
| 600k | +0.0247 | +0.0248 | -0.0309 | +0.0247 |
| 880k | +0.0348 | +0.0332 | -0.0267 | +0.0332 |

This is a cleaner and different pattern than originally reported, not just
a corrected version of the same one: `pca`, `tucker_global`, and
`block_independent` all show a *widening* positive gap (rare subclasses
get progressively worse relative to common as budget grows -- consistent
with a shared basis increasingly specializing toward the populous
subclasses as more budget lets it fit them better). `tucker_adaptive`
shows a consistently *negative* gap in a tight band (-0.025 to -0.031),
with no crossing point at all in this corrected view -- it simply never
develops the other 3 methods' widening disadvantage. This is a stronger,
more mechanistically coherent finding than the original "gap crosses from
positive to negative" story, which was itself partly an artifact of how
averaging interacts with two very differently-behaved subclasses (F9/F5
constant-low, M5/K3 declining-fast) inside one bucket.

### Re-verifying the S/N>=2.0 robustness check under the same correction

Rebuilt the S/N>=2.0 tensor in memory (not persisted before; quick to
regenerate from `data/processed_spectra.npz` + `tensor/build_tensor.py`'s
block logic) and ran the same per-subclass rank check at that dataset's 5
actual thresholds, saved to
`results/degenerate_subclass_analysis_robustness_sn2.csv`. Recomputed the
gap table with this dataset's own non-degenerate-large set (13-24
subclasses depending on budget):

| n_params (~) | pca | tucker_global | tucker_adaptive | block_independent |
|---|---|---|---|---|
| 83k | +0.0235 | +0.0203 | -0.0126 | +0.0125 |
| 170k | +0.0361 | +0.0335 | -0.0137 | +0.0339 |
| 340k | +0.0386 | +0.0373 | -0.0185 | +0.0342 |
| 600k | +0.0441 | +0.0427 | -0.0175 | +0.0394 |
| 880k | +0.0455 | +0.0435 | -0.0131 | +0.0470 |

Replicates the corrected main-dataset pattern cleanly, if anything more
starkly (the 3 non-adaptive methods' widening gap reaches +0.044-0.047 here
vs +0.033-0.035 in the main dataset). Strong evidence the corrected finding
is real, not an artifact of the specific dataset or common-group
definition used to find it.

### Attempting the same check on the contaminated (BEFORE) dataset -- inconclusive, noted but not resolved

The contaminated dataset's tensor no longer exists on disk (overwritten
during the Stage 2 fix), so its degenerate-subclass membership can't be
directly recomputed. Tried a proxy: subclasses with low coefficient of
variation in their per-subclass error *across the 5 contaminated budgets*
(the same constant-error signature that flags degeneracy in the clean
data). `K7` and `F9` showed the signature (CV 0.05, 0.08, much lower than
everything else), consistent with the clean-data pattern -- but `F5`, `K1`,
`G2` (also degenerate in clean data) did *not* (CV 0.42-0.61, same range as
never-degenerate `M5`/`K3`/`K5`). The proxy doesn't reproduce a reliable
signature, most likely because the contamination itself (extreme outlier
pixel values, up to +-1900) distorted per-subclass HOSVD statistics in
ways that don't track the clean dataset's pattern. Did not force a
recomputation of Section 3(b)'s AFTER numbers under the corrected
definition for this reason -- added a note there instead pointing to
Section 2's corrected numbers, since this dataset is already superseded
for unrelated reasons (the contamination itself) and no current claim
depends on precisely reproducing its degenerate-subclass list.

### What this changes for the paper

The core empirical claim survives and is *stronger*: `tucker_adaptive` is
the only method whose rare-subclass performance doesn't degrade relative
to common subclasses as budget grows; the other 3 methods all show the
opposite, widening pattern. But the *mechanism* attributed to it changes:
this is not explained by the degenerate-rank artifact (which, if anything,
worked against finding this pattern in the original mixed-average
analysis). The degenerate-rank mechanism's real, confirmed role is
specifically the Section 5 Ca II K equivalent-width failure. These are
correctly understood as two separate mechanisms now, not one explaining the
other's aggregate symptom as the Stage 7 kickoff message (written before
this correction) had assumed. Updated FINDINGS.md Sections 2, 3, 4, 6, and
7 accordingly.

## 2026-06-28 -- Stage 7 deliverable complete: report/summary.md and eval/ figures

Built the final deliverables on top of the corrected understanding above
(not the original Stage 7 kickoff framing, which assumed Mechanism 1 caused
the aggregate gap -- corrected before any figure or report text was
finalized):

- `eval/plots.py` -- 4 figures, all built from already-logged results, no
  reconstructions recomputed:
  - `fig1_main_sweep.png`: global error vs. budget, annotated with the
    (deceptively-scoring, not failing) degenerate-fraction at each
    tucker_adaptive point.
  - `fig2_per_subclass_degenerate.png`: per-subclass error at the headline
    budget, degenerate (red) vs non-degenerate (blue), with rare-mean and
    non-degenerate-common-mean reference lines -- visually confirms red
    bars sit lower, demonstrating the metric artifact directly.
  - `fig3_headline_gap.png`: the actual headline result -- rare-minus-
    corrected-common gap vs. budget, all 4 methods. tucker_adaptive flat
    and negative; the other 3 widening positively.
  - `fig4_signed_error_bias.png`: Mechanism 2, signed EW error histograms
    per method per line, non-degenerate subclasses only.
- `report/summary.md` -- structured per the 8-section outline (research
  question, methods incl. full block_independent/Tucker disclosure,
  headline pattern with corrected framing, Mechanism 1 with the metric-
  artifact explanation and the wavelength-compressibility confirmatory
  test, Mechanism 2 with the signed-bias/scale-dependence finding, what did
  NOT hold up given equal prominence, limitations stated plainly including
  the exploratory/iterative nature of this investigation, future work
  motivated directly by Mechanism 1's discovery). Every number in it traces
  to a file already in `results/`, `data/`, or `tensor/` -- no new
  unlogged numbers were introduced; spot-checked the report's transcribed
  numbers against `results/FINDINGS.md` and the underlying CSVs before
  finalizing.

No new inconsistencies were found while writing the report itself (the one
substantial inconsistency found during this stage -- Mechanism 1's true
relationship to the headline gap -- was caught and fully corrected before
this entry, see the preceding 2026-06-28 entry).

**Final disk usage**: 1.0GB / 5GB budget. Breakdown: 502MB `data/`
(manifest, FITS cache, processed spectra), 59MB `tensor/`, 2.3MB
`results/` (all CSVs, RESEARCH_LOG.md, FINDINGS.md), 496KB `eval/` (4
figures), 20KB `report/` (summary.md), 52KB `methods/`, 48KB
`experiments/`, 448MB `venv/` (environment, not project data). Comfortably
within budget throughout the entire project -- never persisted
reconstructed arrays to disk per the Stage 4 kickoff's disk-budget rule,
which is why this stayed flat from Stage 4 onward despite 5 budgets x 4
methods x multiple re-runs of the full sweep.

This is the Stage 7 / final deliverable. Project complete pending user
review of `report/summary.md` and the `eval/` figures.

## 2026-06-28 -- Standing rule added + retroactive plot audit of every mechanism claim

The degenerate-rank correction earlier today established that a table of
correct numbers had supported a backwards causal claim for an entire
stage, undetected until a chart made it obvious. Added a standing rule to
`results/FINDINGS.md`'s introduction: no causal/mechanistic claim gets
written down as resolved without an actual supporting plot, not just a
table. Then audited every existing mechanism claim in `FINDINGS.md` and
`report/summary.md` against this rule, building a plot for each one that
didn't already have one:

1. **Mechanism 1's core claim** (degenerate = constant + lower error,
   not higher) -- built `eval/fig5_degenerate_constant_error.png`.
   Confirmed: degenerate subclasses' lines are flat and sit below every
   non-degenerate subclass's curve.
2. **Star-axis k-sweep claim** (F9/F5 more wavelength-compressible than
   tested rare subclasses) -- the underlying sweep had never been saved;
   recomputed and saved to `results/star_axis_k_sweep.csv`, built
   `eval/fig6_k_sweep_compressibility.png`. Confirmed exactly as stated.
3. **Mechanism 2 scale-dependence claim** (constant absolute bias, varying
   relative impact) -- built `eval/fig7_mechanism2_scale_dependence.png`.
   Confirmed, with a minor honest nuance noted: Na D's absolute bias
   (-0.47A) is somewhat lower than Ca II K/H-alpha's (-0.75A/-0.74A), so
   "roughly constant" is fair but not exact.
4. **Contamination-artifact claims** (PCA dominance, block_independent
   rare-class failure, both didn't survive the fix) -- built
   `eval/fig8_contamination_before_after.png`. Both confirmed.
5. Section 3's headline gap and Section 5's signed-bias claim already had
   figures from the original Stage 7 build (`fig3_headline_gap.png`,
   `fig4_signed_error_bias.png`); re-reviewed, both still hold.

No claim was found wrong on this pass. All 8 figures and the new CSV are
in `FINDINGS.md`'s Section 6 source-of-truth index.

## 2026-07-03 -- NaD S/N-dependence investigation and Mechanism 2 retraction

Pre-publication task: Task 4 (EW table restricted to S/N>20) showed an
apparent worsening of Tucker (adaptive)'s Na D bias at high S/N relative
to the full dataset. Investigated as instructed before touching any document.

### What was found

**Step 1 (monotonicity check)**: NaD signed bias in S/N bins shows NO
monotonic trend. The S/N 0-2 bin has *positive* mean bias (+0.339A, slight
overestimation); the S/N 2-5 bin is near-zero (-0.037A); then bias becomes
increasingly negative from S/N 5-20 and stays variable above 20.
Not a simple S/N effect.

**Step 2 (subclass composition)**: The S/N<=20 non-degenerate group is
dominated by M5 (153 stars, near-zero NaD bias +0.389A), M4.5 (78),
M3 (66), M1 (63). The S/N>20 group has 0 M5 stars; it is dominated by
K3 (62 stars, NaD bias -3.232A -- extreme outlier) and K5 (66 stars,
NaD bias -0.033A). The shift in mean bias between S/N groups is entirely
driven by which subclasses happen to be bright: K3 (high S/N, extreme
negative bias) replaces M5 (low S/N, near-zero bias). This is a
compositional confound, not a real S/N effect.

**Step 3 (mechanism for NaD)**: Computed per-subclass wavelength-mode rank
(r2) at threshold=0.97 and correlated with per-subclass mean NaD signed
bias. r(r2, NaD_bias) = 0.521. K3 (r2=7) has -3.23A bias; M5 (r2=54)
has +0.39A. Figure: `eval/fig_nad_r2_vs_bias.png`. Per-subclass NaD bias
spans -3.23 to +1.02A -- the population mean of -0.47A is a mixture, not
a characteristic value.

**Step 4 (partial correlation for H-alpha)**: Per request, checked whether
r2 also drives H-alpha bias after controlling for intrinsic EW_orig.
Partial correlation analysis (24 non-degenerate subclasses, n>=8):
- r(EW_orig, Ha_bias) = -0.688, p<0.001
- partial r(r2, Ha_bias | EW_orig) = 0.174, p=0.416 (not significant)
- partial r(EW_orig, Ha_bias | r2) = -0.655, p=0.001
- OLS: coefficient on r2 = 0.011 (effectively zero), on EW_orig = -0.507
- R² with EW_orig alone = 0.473; adding r2 raises it to only 0.489

H-alpha bias is not explained by r2 once EW_orig is controlled for. It is
explained by the physical depth of H-alpha per stellar type. Hot A/F stars
(EW_orig ~2-4A) show large negative bias (-2 to -3A); cool M stars
(EW_orig ~0.3-0.7A) show near-zero or positive bias. Figure:
`eval/fig_nad_r2_vs_bias.png` (right panel, colour = EW_orig).

### Retraction: "roughly constant absolute bias"

Earlier entries in this log (2026-06-28, "H-alpha mechanism resolved") and
the corresponding FINDINGS.md/summary.md sections stated that Tucker
(adaptive) shows "roughly constant absolute bias (~0.47-0.75A) across all
3 lines" and attributed H-alpha's extreme % error to its small EW scale
amplifying a common bias. This is now retracted:

- NaD's -0.47A population-mean bias is the average of per-subclass biases
  ranging from -3.23A (K3) to +1.02A (M6), driven by per-subclass r2.
- H-alpha's -0.74A population-mean bias is the average of per-subclass
  biases driven by intrinsic line depth per stellar type.
- Ca II K's -0.75A population-mean bias is similarly heterogeneous.
- The three population means are similar by coincidence of this particular
  subclass mix, not because there is one underlying "fixed bite" mechanism.

FINDINGS.md Section 5 and summary.md Section 5 have been rewritten with
the correct two-mechanism account and explicit retraction of the earlier
framing. The "H-alpha mechanism resolved" entry from 2026-06-28 is
superseded by this entry.

### What does NOT change

The empirical finding that Tucker (adaptive) has a genuine, separate EW
problem for Na D and H-alpha (in non-degenerate subclasses) is CONFIRMED
and STRONGER after this analysis -- we now know both lines have a specific,
mechanistically-identified explanation rather than a vague "fixed-bite"
story. The direction of the bias (systematic underestimation) and the
method ranking (tucker_adaptive uniquely bad for these lines) both hold.

## 2026-07-04 -- Task 1: bootstrap 95% CIs on the headline rare-minus-common gap

Pre-publication "hostile reviewer" task: every gap number reported in
FINDINGS.md Section 2 / summary.md Section 3 up to this point was a point
estimate with no uncertainty quantification. Built
`experiments/task1_bootstrap.py` to check whether each method's gap is
actually distinguishable from zero.

### Approach

The script computes per-star relative Frobenius errors for all 4 methods
at all 5 matched budgets (PCA via a single full SVD, truncated per budget;
Tucker (global) via `tensorly.decomposition.tucker` with `n_iter_max=20`
SVD-init rather than full HOOI convergence -- justified for this
verification purpose since SVD-init converges fast and full HOOI at the
larger ranks was the thing that made the star-level approach too slow, see
below), then runs two bootstrap variants:
- **(a) star-level**: resample individual stars within the rare group and
  within the non-degenerate-common group, with replacement, recompute the
  mean gap each draw.
- **(b) subclass-level**: resample which *subclasses* land in each group's
  mean (21 rare, 11-21 common depending on budget), with replacement.

Both use the same non-degenerate-common definition as Section 2 (rank<=1
on wavelength/block axes at that budget, from
`results/degenerate_subclass_analysis.csv`).

### What was actually run vs. what the script currently contains

The committed `experiments/task1_bootstrap.py` computes *both* (a) and (b)
in one pass and would, if run start-to-finish today, take on the order of
hours (the (a) per-star-error computation alone requires 5 Tucker (global)
HOOI-style fits and 5 adaptive-Tucker fits). **Only the subclass-level
bootstrap (b) results are in `results/bootstrap_gap_cis.csv`** -- the
saved CSV's columns (`ci_b_lo`, `ci_b_hi`, `ci_b_crosses_zero`, no `ci_a_*`,
no `n_boot`, no per-star counts) do not match the full dict this script
currently emits, meaning the actual production run that produced this CSV
used a leaner subclass-only code path, not the exact script as currently
committed. The star-level (a) computation was started, ran long enough to
project a 2-3 hour total runtime, and was killed -- it is NOT in the saved
CSV. This is a disclosed limitation carried into FINDINGS.md Section 2 and
summary.md Section 3/7: uncertainty was quantified via subclass-level
resampling only.

**Resample count discrepancy, found and flagged per the standing rule (do
not silently reconcile a contradiction).** `experiments/task1_bootstrap.py`
sets `N_BOOT = 1000` and its own docstring states "Both use 1000
resamples." An earlier draft of FINDINGS.md's source-of-truth index
entry for this result stated "2000 resamples" instead. Attempted to
settle this by reproducing the subclass-level bootstrap for
`tucker_adaptive` at n_params=82,499 from a cold RNG (seed=42, N_BOOT=1000):
got CI=[-0.0628, +0.0022], close to but not bit-identical to the saved
CSV's [-0.06334, +0.00049]. The small mismatch is expected and does not
indicate a different resample count -- the production run consumes the
same `np.random.default_rng(42)` object sequentially across all 4 methods
x 5 budgets x both approaches (a and b) in a fixed loop order, so a
cold-started single-budget reproduction cannot land on the exact same draw
sequence without replaying the entire run, including the abandoned
star-level (a) computation. Given the script's own code and docstring both
say 1000, and there is no artifact anywhere (script, saved CSV columns, or
any other file) that independently corroborates 2000, **1000 is treated as
the correct, source-verified number** and all "2000" references in
FINDINGS.md and summary.md have been corrected to 1000. Flagging this
explicitly rather than quietly picking one, per the standing rule on
contradictions -- if a run log or notebook surfaces later showing 2000 was
actually used, this should be revisited.

### Result

Subclass-level 95% CIs (`results/bootstrap_gap_cis.csv`, plotted in
`eval/fig9_bootstrap_gap_cis.png`): `pca`, `tucker_global`, and
`block_independent`'s gap CIs cross zero at all 5 budgets -- not one of
their 15 (method x budget) point estimates is statistically distinguishable
from zero at this sample size (21 rare + 11-21 common subclasses per
budget). `tucker_adaptive`'s CI excludes zero at 4 of 5 budgets (170k,
340k, 600k, 880k); at 85k the CI's upper bound is +0.00049, essentially
touching zero. Full write-up: FINDINGS.md Section 2, "Statistical
significance" subsection.

## 2026-07-04 -- Task 2: mean-centering control experiment (causal test of Mechanism 1)

Pre-publication task, requested directly: Mechanism 1 (degenerate rank-1
collapse for some large subclasses under uncentered per-subclass HOSVD) had
only ever been argued for inferentially -- the energy-threshold-on-
uncentered-data argument is consistent with the observed degeneracy pattern
but was never tested as a direct intervention. Built
`experiments/task2_mean_centering.py`: for the 6 confirmed-degenerate focus
subclasses (`F9`, `F5`, `K1`, `A0`, `G2`, `K7`), subtract each subclass's
own mean spectrum before the per-subclass HOSVD rank search and Tucker fit,
add it back after reconstruction (singleton/all-zero-after-centering
subclasses reconstruct exactly via the mean template alone, `n_params`
credited accordingly). Ran at both the ~85k (threshold=0.93) and ~340k
(threshold=0.97) budget labels, uncentered vs. centered, and logged the
resulting wavelength-mode rank (r2) and degeneracy flag for each focus
subclass (`results/task2_focus_subclass_ranks.csv`), plus the global/rare/
common error and gap at each config (`results/task2_mean_centering_results.csv`).

### Result

6/6 focus subclasses are degenerate (r2=1) uncentered at both budgets; 0/6
are degenerate centered at both budgets (r2 ranges 38-80 once centered).
Mean-centering eliminates the collapse completely, confirming Mechanism 1
by direct intervention rather than inference alone. Plotted in
`eval/fig10_mean_centering_causal.png` per the standing rule (no causal
claim without a plot).

**Important caveat, since this could be misread as a re-test of the
Section 2 headline finding.** Centering is not run at a matched parameter
budget -- centered reconstructions cost 9-23x more parameters to reach the
same energy threshold (e.g. nominal "~85k" is actually 82,499 params
uncentered vs. 1,933,528 centered), because storing a real per-subclass
structure at adequate rank is intrinsically more expensive than a
degenerate rank-1 template plus one shared mean vector is cheap. Because of
this budget mismatch, the rare-minus-common gap computed *within* this
experiment comes out **positive** at both budgets (+0.023 at ~85k, +0.015
at ~340k) -- the opposite sign from the headline `tucker_adaptive` gap in
Section 2's matched-budget sweep. This is not a contradiction: the
singleton/near-singleton star-axis-exactness advantage that drives the
headline finding is a budget-matched-comparison effect, and this experiment
does not hold budget fixed across the rare/common split. FINDINGS.md
Section 2 and summary.md Section 4 both state explicitly that this
experiment's only valid conclusion is the causal one (centering eliminates
degeneracy) and that the headline rare-vs-common comparison is addressed
separately, at matched budgets, in the bootstrap-CI'd sweep above -- so a
reader does not read the positive sign here as walking back the negative
headline gap.

## 2026-07-13 -- Phase 2 fresh-clone test surfaces a script/methodology mismatch in task1_bootstrap.py; fixed and re-verified

Pre-publication repo-hardening task ("Phase 2: make the reproducibility
claim true"): wired `experiments/task1_bootstrap.py`,
`experiments/task2_mean_centering.py`, and
`experiments/generate_degeneracy_analysis.py` into `reproduce_all.py`
(previously not run by "the full pipeline" at all -- QA Issue 20), then
actually cloned the repo fresh into a scratch directory and ran
`reproduce_all.py` end to end to prove the reproducibility claim true, not
just asserted.

### What the fresh-clone run found

Stages 1-8 completed and reproduced correctly (Stage 2 kept exactly 2220
stars / excluded 780, matching the committed numbers exactly; the full
Stage 5 sweep, Stage 6 EW check, and Stage 8 mean-centering test all
completed). Stage 9 (figure generation) crashed with a pandas
`InvalidIndexError` in `figure2_per_subclass_degenerate` -- traced to QA
Issue 2 (results CSVs are append-only): the fresh clone started from the
already-committed `sweep_results.csv`, which already contains the current
2220-star era's rows, so Stage 5 appended a second, value-identical copy
on top, and `degenerate_subclass_analysis.csv` (regenerated from the now-
doubled sweep) ended up with duplicate `(budget, subclass)` rows. Confirmed
the duplicates agree in value (zero disagreements checked across all
duplicated rows in both `sweep_results.csv` and
`degenerate_subclass_analysis.csv`) -- this is row multiplication from
re-running an append-only pipeline, not a real data disagreement. Fixed
the crash with a targeted dedup in `figure2_per_subclass_degenerate`
(`eval/plots.py`); the root cause (append-only CSVs) remains open, tracked
for the provenance/dedup phase of this hardening effort.

### A more serious finding, while checking Stage 7 wasn't corrupted by the same duplication

Sanity-checking that Stage 7 (`task1_bootstrap.py`)'s output wasn't
silently doubled by the same duplication turned up something unrelated and
bigger: `bootstrap_gap_cis.csv`'s `observed_gap` values, freshly computed
by the exact script committed in the repo, did NOT match the currently
published CSV -- not approximately, by a real margin (e.g. pca at ~340k:
fresh +0.05085 vs. published +0.02235, roughly 2x). This is not bootstrap
noise: `observed_gap` is a deterministic point estimate with no randomness
in it. Reproduced this discrepancy from a completely clean, untouched copy
of the repo (not a fresh-clone artifact) to rule out an environment cause.

**Root cause, confirmed by exact-match reproduction.** There are two
different ways to compute "rare minus common error":
- **Subclass-unweighted** (what the headline table uses, FINDINGS.md
  Section 2 / `eval/plots.py::_corrected_gap_table`): each subclass
  contributes its own already-logged `relative_frobenius_error_subclass`
  value from `results/per_subclass_results.csv`, and the group mean gives
  every subclass equal weight regardless of star count.
- **Star-weighted** (what the previously-committed `task1_bootstrap.py`
  actually computed): recompute per-star errors from scratch and average
  over all individual stars, so large subclasses dominate the mean.

Recomputing the subclass-unweighted gap by hand for pca at n_params=86505
gave -0.01319 -- an exact match (5 decimal places) to the published CSV.
This confirms the currently-published `bootstrap_gap_cis.csv` was produced
using the subclass-unweighted methodology (consistent with the earlier
finding in the 2026-07-04 entry above, that the published CSV traces to "a
leaner subclass-only code path," not the full script as committed) --
while the actual committed script recomputes per-star errors and averages
them star-weighted instead, a materially different statistic whenever
subclass sizes vary this much (21 rare subclasses average ~5 stars each;
common subclasses range up to ~280).

### Fix and re-verification

Rewrote `experiments/task1_bootstrap.py` to implement ONLY the published,
subclass-unweighted methodology: read `per_subclass_results.csv` directly
(same source and same non-degenerate-common definition as the headline
table), no reconstruction recomputation, no per-star weighting. Dropped
the star-level "approach (a)" entirely -- it was already abandoned as too
expensive (2-3hr projected runtime, 2026-07-04 entry) and is a different
statistic besides; its absence stays a disclosed limitation, not a hidden
one. This also incidentally resolves several QA-flagged fragilities that
no longer apply once the script stops recomputing reconstructions: no
tensor/npz loading (Issue 6's consistency-check gap becomes moot here),
no `eval()` needed (Issue 22, already fixed to `ast.literal_eval` before
this rewrite, now removed entirely), no mismatched Tucker convergence
settings vs. the sweep (Issue 25, moot).

Ran the rewritten script against the real data: **`observed_gap` matched
the published CSV exactly on all 20 rows (method x budget), to 5 decimal
places.** CI bounds (`ci_b_lo`/`ci_b_hi`) shifted by roughly ±0.002-0.005
from published -- expected, since the previous production run's RNG
consumption sequence (interleaved across both abandoned approach (a) and
kept approach (b) draws, all 4 methods x 5 budgets) can't be replayed
exactly by a script that no longer runs approach (a) at all. **Checked
every `crosses_zero` flag under the regenerated CIs against the published
ones: all 20 are identical.** `tucker_adaptive`'s 4-of-5 significance
pattern is unchanged; pca/tucker_global/block_independent remain not
significant at any of the 5 budgets. The significance conclusion in
FINDINGS.md Section 2, summary.md Section 3, and README does not change.

Regenerated `results/bootstrap_gap_cis.csv` from the fixed, reproducible
script and updated the specific CI bracket values quoted in FINDINGS.md
Section 2 and summary.md Section 3 to match (point estimates were already
correct and did not need updating). The script and the committed CSV are
now a reproducible pair -- re-running `task1_bootstrap.py` reproduces
`bootstrap_gap_cis.csv` exactly, which was not true before this fix.

### What this means

The published bootstrap significance claim was correct throughout -- the
number that had drifted was the un-run, uncommitted-methodology *script*,
not the *finding*. But the repo could not actually reproduce its own
headline verification result before this fix, which is exactly the kind
of gap "make the reproducibility claim true" exists to catch. Found only
because Phase 2 required actually cloning the repo and running the full
pipeline end to end, rather than trusting that a script which "looks
right" produces the numbers next to it.

## 2026-07-13 -- Phase 3: provenance columns and clear-before-write, so QA Issue 2 can't bite again

Pre-publication repo-hardening task, final phase: `results/sweep_results.csv`
and `results/per_subclass_results.csv` are append-only and already mix 3
incompatible eras (the Stage 4 checkpoint's 100-star subset, the
pre-contamination-fix 2306-star era, the current 2220-star era). Every
number published so far has been verified correct against this file
regardless (exact-`n_params`-match happens not to collide across eras --
checked directly, more than once, this session) but that was a coincidence
of the specific numbers involved, not a structural guarantee. A reviewer
asking "how do I know which rows are which" had no column-based answer
before this entry.

### What changed

**Schema**: added a `dataset_version` column (short tags:
`sn1.0_skymasked_2220` for the current main dataset, `contaminated_pre_fix_2306`
for the pre-fix era, `checkpoint_100subset` for the Stage 4 checkpoint,
`sn2.0` for the S/N>=2.0 robustness subset) to every results CSV the
pipeline writes. `results/per_subclass_results.csv` and
`results/per_subclass_results_robustness_sn2.csv` didn't have an `n_stars`
column at all before this -- added, backfilled by joining against
`sweep_results.csv` on `(method, n_params_stored)` for the rows where that
join is unambiguous (it is, for 100% of existing rows -- verified, not
assumed: every `(method, n_params_stored)` pair in `per_subclass_results.csv`
matched exactly one `sweep_results.csv` row before the join was trusted).
Historical per-subclass rows never had a per-row timestamp recorded, so
`timestamp` was left blank for backfilled rows rather than fabricated --
disclosed here, not guessed at.

**Write path**: added `methods/common.py::clear_previous_run(path,
dataset_version)`, called once at the start of each sweep stage
(`run_comparison.py`, `robustness_sn2.py`, `stage4_checkpoint.py`) before
its own logging calls. It deletes only the rows already tagged with that
exact `dataset_version` from the target CSV, then lets the normal
per-row append proceed for the rest of that run -- so re-running a stage
replaces its own prior output cleanly instead of appending a duplicate
copy (the exact mechanism that broke `figure2_per_subclass_degenerate`
and inflated `task1_bootstrap.py`'s row count during the Phase 2
fresh-clone test), while leaving OTHER eras' rows (the checkpoint subset,
the pre-fix comparison data) untouched, since those are kept deliberately
for historical/comparison purposes and must not be silently deleted by an
unrelated stage's re-run. Unit-tested directly: seeded a CSV with rows
from 3 different `dataset_version` tags, cleared one, confirmed exactly
the matching rows were removed and the other two tags' rows survived
untouched.

### Re-verification

Backfill ran with a hard assertion that every row's era was unambiguously
determinable (no guessing) -- passed on the first try, no unknown rows.
After backfilling, recomputed the Section 2 headline gap table filtering
by the new `dataset_version` column instead of the old exact-`n_params`
coincidence: all 20 values matched the published table exactly. Re-ran
`experiments/task1_bootstrap.py` and `experiments/generate_degeneracy_analysis.py`
against the backfilled files and diffed their output against the
pre-backfill versions: byte-identical. Re-ran `eval/verify_figures_current.py`:
all 12 committed figures still current. No published number moved.

### What this does not fix

The append-only *files* still exist (their content is provenance-tagged
and cleared per-version now, not restructured); a truly different dataset
sharing an exact `(method, n_params_stored)` pair with an existing era
would still need the `dataset_version` column to disambiguate rather than
relying on an accidental non-collision -- which is now possible, where
before it was not. The remaining crash-hardening items from the QA pass
(empty manifests, NaN subclasses, zero-norm inputs, and similar edge
cases that don't touch any published number) are deliberately deferred and
documented publicly in `KNOWN_ISSUES.md`, linked from the README, rather
than fixed here or silently left undocumented.
