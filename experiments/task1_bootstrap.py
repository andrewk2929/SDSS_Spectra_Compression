"""
Task 1: Bootstrap 95% CIs on the headline rare-minus-common relative
Frobenius error gap, for each method x budget.

REWRITTEN 2026-07-13 to fix a real script/methodology mismatch found by the
fresh-clone reproducibility test (Phase 2): the previous version of this
script recomputed per-star reconstruction errors from scratch and combined
them two ways -- (a) star-weighted (resample individual stars) and (b) a
"subclass-level" bootstrap that still started from those same per-star
numbers (mean of per-star errors within a subclass, then resampled). But
the actually-published `results/bootstrap_gap_cis.csv` was produced by a
different, leaner calculation (see results/RESEARCH_LOG.md, 2026-07-04
entry) that matches the headline table's own methodology exactly: a
subclass-UNWEIGHTED mean of the already-logged, official per-subclass
relative Frobenius ratio in results/per_subclass_results.csv (each
subclass contributes one number, regardless of its star count -- NOT a
star-count-weighted average, and NOT a per-star recomputation). Running
the previous version of this script against the real data produced
`observed_gap` values roughly 2x the published ones at several budgets --
confirmed deterministic, not bootstrap noise -- because star-weighted and
subclass-unweighted are genuinely different statistics when subclass sizes
vary this much (21 rare subclasses average ~5 stars each; common
subclasses range up to ~280).

This version implements ONLY the published methodology: reads
per_subclass_results.csv directly (same source as the headline table and
the `_corrected_gap_table` helper in eval/plots.py), no reconstruction
recomputation, no per-star weighting. Approach (a) (star-level resampling)
is not implemented here -- it was attempted separately and abandoned as
too expensive (projected 2-3 hour runtime; see RESEARCH_LOG.md, 2026-07-04
entry) and is a different statistic besides. Its absence is a disclosed
limitation (FINDINGS.md Section 2, summary.md Section 3/7), not an
oversight.

1000 resamples, fixed seed. Results saved to results/bootstrap_gap_cis.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RNG_SEED = 42
N_BOOT = 1000


def bootstrap_gap_subclass(rare_vals, common_vals, n_boot, rng):
    """95% CI on mean(rare) - mean(common), resampling WHICH SUBCLASSES
    land in each group with replacement (each subclass's already-computed
    relative_frobenius_error_subclass value is the unit being resampled,
    not a per-star value)."""
    rare_arr = np.array(rare_vals)
    common_arr = np.array(common_vals)
    gaps = np.empty(n_boot)
    for i in range(n_boot):
        r = rng.choice(rare_arr, len(rare_arr), replace=True).mean()
        c = rng.choice(common_arr, len(common_arr), replace=True).mean()
        gaps[i] = r - c
    return gaps


def ci95(gaps):
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


def run():
    sweep = pd.read_csv(ROOT / 'results/sweep_results.csv')
    sweep = sweep[sweep.n_stars == 2220]
    # results/ CSVs are append-only (QA Issue 2, unresolved -- Phase 3):
    # re-running Stage 5 on top of an already-committed sweep_results.csv
    # appends a second, value-identical copy of the current-era rows
    # rather than replacing them. Confirmed duplicates agree in value
    # (results/RESEARCH_LOG.md, 2026-07-13 entry) -- dedup here is safe.
    sweep = sweep.drop_duplicates(subset=['method', 'n_params_stored'], keep='first')
    sub = pd.read_csv(ROOT / 'results/per_subclass_results.csv')
    sub = sub.drop_duplicates(subset=['method', 'n_params_stored', 'subclass'], keep='first')
    degen = pd.read_csv(ROOT / 'results/degenerate_subclass_analysis.csv')
    ta_budgets = sorted(degen.n_params_budget.unique())

    rng = np.random.default_rng(RNG_SEED)
    rows = []

    for method in ['pca', 'tucker_global', 'tucker_adaptive', 'block_independent']:
        m_rows = sweep[sweep.method == method].sort_values('n_params_stored')
        for _, r in m_rows.iterrows():
            p = int(r.n_params_stored)

            # Same non-degenerate-common definition as the headline table
            # (FINDINGS.md Section 2 / eval/plots.py::_corrected_gap_table):
            # nearest tucker_adaptive budget's degeneracy flags decide which
            # large subclasses count as "common."
            nearest = min(ta_budgets, key=lambda b: abs(b - p))
            d = degen[degen.n_params_budget == nearest]
            large = d[d.n_stars_in_subclass >= 20]
            non_deg_large = large.loc[~large.is_degenerate_wavelength_block, 'subclass'].tolist()

            s = sub[(sub.method == method) & (sub.n_params_stored == p)]
            rare_vals = s.loc[s.n_spectra_in_subclass < 20, 'relative_frobenius_error_subclass'].tolist()
            common_vals = s.loc[s.subclass.isin(non_deg_large), 'relative_frobenius_error_subclass'].tolist()

            rare_err = float(np.mean(rare_vals))
            common_err = float(np.mean(common_vals))
            observed_gap = rare_err - common_err

            boot_gaps = bootstrap_gap_subclass(rare_vals, common_vals, N_BOOT, rng)
            lo, hi = ci95(boot_gaps)

            rows.append({
                'method': method,
                'n_params': p,
                'observed_gap': round(observed_gap, 5),
                'ci_b_lo': round(lo, 5),
                'ci_b_hi': round(hi, 5),
                'ci_b_crosses_zero': lo < 0 < hi,
                'n_rare_subclasses': len(rare_vals),
                'n_common_subclasses': len(common_vals),
            })
            print(f'  {method} n_params={p}: gap={observed_gap:+.5f}  '
                  f'CI=[{lo:+.5f},{hi:+.5f}]  crosses_zero={lo < 0 < hi}')

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'results/bootstrap_gap_cis.csv', index=False)
    print(f'\nSaved {ROOT / "results/bootstrap_gap_cis.csv"}')

    print('\n=== SUMMARY ===')
    for method in ['pca', 'tucker_global', 'tucker_adaptive', 'block_independent']:
        m = df[df.method == method]
        print(f'{method}: gaps {m.observed_gap.values} -- '
              f'any CI crosses zero: {m.ci_b_crosses_zero.any()}, '
              f'all CIs cross zero: {m.ci_b_crosses_zero.all()}')


if __name__ == '__main__':
    run()
