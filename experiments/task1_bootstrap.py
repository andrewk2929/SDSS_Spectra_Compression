"""
Task 1: Bootstrap 95% CIs on the rare-minus-common relative Frobenius
error gap, for each method × budget.

Approach (a): resample individual stars within the rare/common groups
  (requires recomputing per-star errors from reconstructions)
Approach (b): resample subclasses within each group
  (uses per_subclass_results.csv directly)

Both use 1000 resamples. Results saved to results/bootstrap_gap_cis.csv.
"""
import ast
import sys, time
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'methods'))

import numpy as np
import pandas as pd
import tensorly as tl
from pca_baseline import pca_compress
from tucker_global import tucker_compress
from tucker_adaptive import adaptive_tucker_compress
from block_independent import block_independent_compress

RNG_SEED = 42
N_BOOT = 1000

def per_star_frob(orig_flat, recon_flat):
    return (np.linalg.norm(orig_flat - recon_flat, axis=1) /
            np.linalg.norm(orig_flat, axis=1))

def bootstrap_gap(rare_errors, common_errors, n_boot=N_BOOT, rng=None):
    """Bootstrap CI on mean(rare) - mean(common), resampling individual points."""
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    gaps = np.empty(n_boot)
    n_r, n_c = len(rare_errors), len(common_errors)
    for i in range(n_boot):
        r = rng.choice(rare_errors, n_r, replace=True).mean()
        c = rng.choice(common_errors, n_c, replace=True).mean()
        gaps[i] = r - c
    return gaps

def bootstrap_gap_subclass(rare_sub_errs, common_sub_errs, n_boot=N_BOOT, rng=None):
    """Bootstrap CI on mean(rare) - mean(common), resampling subclass-level means."""
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    rare_arr = np.array(rare_sub_errs)
    common_arr = np.array(common_sub_errs)
    gaps = np.empty(n_boot)
    for i in range(n_boot):
        r = rng.choice(rare_arr, len(rare_arr), replace=True).mean()
        c = rng.choice(common_arr, len(common_arr), replace=True).mean()
        gaps[i] = r - c
    return gaps

def ci95(gaps):
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))

def run():
    print('Loading data...')
    data = np.load(ROOT / 'data/processed_spectra.npz')
    tensor = np.load(ROOT / 'tensor/spectral_tensor.npz')['tensor']
    flux = data['flux']
    subclass = data['subclass']

    degen_csv = pd.read_csv(ROOT / 'results/degenerate_subclass_analysis.csv')
    sub_results = pd.read_csv(ROOT / 'results/per_subclass_results.csv')
    sweep = pd.read_csv(ROOT / 'results/sweep_results.csv')
    clean = sweep[sweep.n_stars == 2220]

    # build per-star method configs from sweep_results
    configs = {
        'pca': [],
        'tucker_global': [],
        'tucker_adaptive': [],
        'block_independent': [],
    }
    for method in configs:
        rows = clean[clean.method == method].sort_values('n_params_stored')
        for _, r in rows.iterrows():
            configs[method].append(r.to_dict())

    all_results = []
    rng = np.random.default_rng(RNG_SEED)

    # ---- Compute per-star errors ----
    # PCA: compute full SVD once, truncate to each k
    print('\nComputing PCA reconstructions (full SVD once)...')
    mean_flux = flux.mean(axis=0)
    centered_flux = flux - mean_flux
    U, S, Vt = np.linalg.svd(centered_flux, full_matrices=False)
    # flux_flat for per-star error
    flux_flat = flux.reshape(len(flux), -1)

    pca_star_errors = {}  # n_params -> per-star errors
    for cfg in configs['pca']:
        k = int(cfg['rank_config'].replace('k=', ''))
        scores = U[:, :k] * S[:k]
        recon = mean_flux + scores @ Vt[:k, :]
        errs = per_star_frob(flux_flat, recon.reshape(len(flux), -1))
        pca_star_errors[int(cfg['n_params_stored'])] = errs
        print(f'  PCA k={k}: done', flush=True)

    # Tucker global -- use n_iter_max=20 (SVD init converges fast; avoids HOOI
    # slowdown at large ranks for this verification/bootstrap purpose)
    print('\nComputing Tucker (global) reconstructions...', flush=True)
    tensor_flat = tensor.reshape(len(tensor), -1)
    tg_star_errors = {}
    from tensorly.decomposition import tucker as _tucker_direct
    for cfg in configs['tucker_global']:
        ranks = ast.literal_eval(cfg['rank_config'])
        t0 = time.time()
        core, factors = _tucker_direct(tensor, rank=list(ranks), init='svd', n_iter_max=20, tol=1e-5)
        recon = tl.tucker_to_tensor((core, factors))
        errs = per_star_frob(tensor_flat, recon.reshape(len(tensor), -1))
        tg_star_errors[int(cfg['n_params_stored'])] = errs
        print(f'  tucker_global {ranks}: {time.time()-t0:.0f}s', flush=True)

    # Tucker adaptive
    print('\nComputing Tucker (adaptive) reconstructions...')
    ta_star_errors = {}
    for cfg in configs['tucker_adaptive']:
        thr = float(cfg['energy_threshold'])
        t0 = time.time()
        recon, p = adaptive_tucker_compress(tensor, subclass, thr)
        errs = per_star_frob(tensor_flat, recon.reshape(len(tensor), -1))
        ta_star_errors[int(cfg['n_params_stored'])] = errs
        print(f'  tucker_adaptive thr={thr}: {time.time()-t0:.0f}s', flush=True)

    # Block-independent
    print('\nComputing block-independent reconstructions...')
    bi_star_errors = {}
    n_blocks = tensor.shape[2]
    for cfg in configs['block_independent']:
        r = int(cfg['rank_config'].replace('uniform r=', ''))
        t0 = time.time()
        recon, p = block_independent_compress(tensor, [r]*n_blocks)
        errs = per_star_frob(tensor_flat, recon.reshape(len(tensor), -1))
        bi_star_errors[int(cfg['n_params_stored'])] = errs
        print(f'  block_independent r={r}: {time.time()-t0:.0f}s', flush=True)

    star_errors_by_method = {
        'pca': pca_star_errors,
        'tucker_global': tg_star_errors,
        'tucker_adaptive': ta_star_errors,
        'block_independent': bi_star_errors,
    }

    # ---- Bootstrap ----
    print('\nRunning bootstraps...')

    for method, star_err_dict in star_errors_by_method.items():
        method_configs = {int(cfg['n_params_stored']): cfg for cfg in configs[method]}
        for n_params, star_errs in sorted(star_err_dict.items()):
            cfg = method_configs[n_params]

            # Get non-degenerate common definition at this budget
            # (use tucker_adaptive's degeneracy; same definition used in main analysis)
            # find nearest tucker_adaptive budget
            ta_budgets = sorted(degen_csv.n_params_budget.unique())
            nearest = min(ta_budgets, key=lambda b: abs(b-n_params))
            degen_at = degen_csv[degen_csv.n_params_budget == nearest]
            degen_subs = set(degen_at[degen_at.is_degenerate_wavelength_block].subclass)
            n_stars_per = {sc: int(sum(subclass==sc)) for sc in np.unique(subclass)}
            rare_scs = [sc for sc in np.unique(subclass) if n_stars_per[sc] < 20]
            common_scs = [sc for sc in np.unique(subclass)
                         if n_stars_per[sc] >= 20 and sc not in degen_subs]

            rare_mask = np.isin(subclass, rare_scs)
            common_mask = np.isin(subclass, common_scs)
            rare_errs = star_errs[rare_mask]
            common_errs = star_errs[common_mask]
            observed_gap = rare_errs.mean() - common_errs.mean()

            # (a) Bootstrap resampling individual stars
            boot_gaps_a = bootstrap_gap(rare_errs, common_errs, n_boot=N_BOOT, rng=rng)
            lo_a, hi_a = ci95(boot_gaps_a)

            # (b) Bootstrap resampling subclasses
            rare_sub_means = [star_errs[subclass==sc].mean() for sc in rare_scs]
            common_sub_means = [star_errs[subclass==sc].mean() for sc in common_scs]
            boot_gaps_b = bootstrap_gap_subclass(rare_sub_means, common_sub_means, n_boot=N_BOOT, rng=rng)
            lo_b, hi_b = ci95(boot_gaps_b)

            result = {
                'method': method,
                'n_params': n_params,
                'observed_gap': round(observed_gap, 5),
                'ci_a_lo': round(lo_a, 5), 'ci_a_hi': round(hi_a, 5),
                'ci_a_crosses_zero': lo_a < 0 < hi_a,
                'ci_b_lo': round(lo_b, 5), 'ci_b_hi': round(hi_b, 5),
                'ci_b_crosses_zero': lo_b < 0 < hi_b,
                'n_rare_stars': int(rare_mask.sum()),
                'n_common_stars': int(common_mask.sum()),
                'n_rare_subclasses': len(rare_scs),
                'n_common_subclasses': len(common_scs),
            }
            all_results.append(result)
            print(f'  {method} n_params={n_params}: gap={observed_gap:+.4f}'
                  f'  CIa=[{lo_a:+.4f},{hi_a:+.4f}]'
                  f'  CIb=[{lo_b:+.4f},{hi_b:+.4f}]')

    df = pd.DataFrame(all_results)
    df.to_csv(ROOT / 'results/bootstrap_gap_cis.csv', index=False)
    print('\nSaved results/bootstrap_gap_cis.csv')

    # Summary
    print('\n=== SUMMARY ===')
    for method in ['pca','tucker_global','tucker_adaptive','block_independent']:
        m = df[df.method==method]
        any_cross_zero_a = m.ci_a_crosses_zero.any()
        any_cross_zero_b = m.ci_b_crosses_zero.any()
        gaps = m.observed_gap.values
        print(f'{method}: gaps {gaps}')
        print(f'  CI(a) crosses zero: {any_cross_zero_a}  CI(b) crosses zero: {any_cross_zero_b}')


if __name__ == '__main__':
    run()
