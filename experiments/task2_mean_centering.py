"""
Task 2: Mean-centering control experiment for Mechanism 1.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'methods'))

import numpy as np
import pandas as pd
import tensorly as tl
from tensorly.decomposition import tucker
from tucker_adaptive import _hosvd_energy_rank, adaptive_tucker_compress


def hosvd_rank_centered(sub_tensor, mode, threshold):
    mean = sub_tensor.mean(axis=0, keepdims=True)
    centered = sub_tensor - mean
    unfolded = tl.unfold(centered, mode)
    sv = np.linalg.svd(unfolded, compute_uv=False)
    total = np.sum(sv**2)
    if total == 0:
        return 1
    cum = np.cumsum(sv**2) / total
    rank = int(np.searchsorted(cum, threshold) + 1)
    # cap at the TRUE number of singular values (min of both unfolding dims),
    # not just this mode's own dimension -- QA Issue 19, same bug as
    # methods/tucker_adaptive.py::_hosvd_energy_rank (duplicated here rather
    # than shared; empirically confirmed never to trigger on the real
    # dataset at any threshold used in this project, see QA_STATUS.md, but
    # fixed for correctness regardless)
    return min(rank, unfolded.shape[0], unfolded.shape[1])


def centered_adaptive_tucker(tensor, labels, threshold):
    n_stars, bw, nb = tensor.shape
    recon = np.empty_like(tensor)
    n_params = 0
    ranks_log = {}
    for sc in np.unique(labels):
        idx = np.flatnonzero(labels == sc)
        sub = tensor[idx]
        mean_tmpl = sub.mean(axis=0)   # (bw, nb)
        centered = sub - mean_tmpl
        n_s = len(idx)

        # Singleton (or all-zero after centering): trivially exact on star axis
        if n_s == 1 or np.linalg.norm(centered) < 1e-12:
            recon[idx] = sub   # exact reconstruction
            ranks = (n_s, 0, 0)
            n_params += bw * nb  # mean template only
            ranks_log[sc] = (n_s, ranks, True)
            continue

        ranks = tuple(hosvd_rank_centered(sub, mode, threshold) for mode in range(3))
        # Clamp ranks to avoid degenerate Tucker (rank-0 not valid)
        ranks = tuple(max(1, r) for r in ranks)
        core, factors = tucker(centered, rank=list(ranks), init='svd', n_iter_max=50, tol=1e-5)
        recon[idx] = tl.tucker_to_tensor((core, factors)) + mean_tmpl
        r1, r2, r3 = ranks
        n_params += r1*r2*r3 + n_s*r1 + bw*r2 + nb*r3 + bw*nb  # +mean template
        ranks_log[sc] = (n_s, ranks, bool(r2<=1 or r3<=1))
    return recon, n_params, ranks_log


def per_star_err(tensor, recon):
    orig_flat = tensor.reshape(len(tensor), -1)
    diff_flat = (tensor - recon).reshape(len(tensor), -1)
    return np.linalg.norm(diff_flat, axis=1) / np.linalg.norm(orig_flat, axis=1)


def run():
    data = np.load(ROOT / 'data/processed_spectra.npz')
    tensor = np.load(ROOT / 'tensor/spectral_tensor.npz')['tensor']
    subclass = data['subclass']

    FOCUS = ['F9','F5','K1','A0','G2','K7']
    present = set(np.unique(subclass))
    missing = [sc for sc in FOCUS if sc not in present]
    if missing:
        print(f"WARNING: focus subclass(es) {missing} not present in this dataset -- "
              f"skipped (would otherwise crash on an empty sub-tensor). FOCUS was "
              f"chosen as the 6 confirmed-degenerate subclasses in the 2220-star "
              f"dataset; a different dataset will have a different degenerate set.")
    FOCUS = [sc for sc in FOCUS if sc in present]
    if not FOCUS:
        raise RuntimeError(
            "None of the hardcoded FOCUS subclasses are present in this dataset -- "
            "this script tests a specific causal claim about specific subclasses "
            "(F9/F5/K1/A0/G2/K7) confirmed degenerate in the 2220-star dataset; "
            "re-derive a degenerate-subclass list for this dataset first "
            "(see results/degenerate_subclass_analysis.csv / generate_degeneracy_analysis.py)."
        )
    results, ranks_table = [], []

    for budget_label, thr in [('~85k', 0.93), ('~340k', 0.97)]:
        print(f'\n{"="*60}')
        print(f'Budget {budget_label}  (threshold={thr})')

        # --- Uncentered (original) ---
        recon_u, p_u = adaptive_tucker_compress(tensor, subclass, thr)
        err_u = np.linalg.norm(tensor - recon_u) / np.linalg.norm(tensor)
        print(f'\nUNCENTERED: n_params={p_u:,}  global_rel_frob={err_u:.4f}')
        print('  Focus subclass ranks:')
        degen_u_count = 0
        for sc in FOCUS:
            idx = np.flatnonzero(subclass == sc)
            sub = tensor[idx]
            r = tuple(_hosvd_energy_rank(sub, m, thr) for m in range(3))
            degen = r[1] <= 1 or r[2] <= 1
            if degen: degen_u_count += 1
            tag = '*** DEGENERATE ***' if degen else ''
            print(f'    {sc:5s}(n={len(idx):3d}): {r} {tag}')
            ranks_table.append({'budget':budget_label,'centering':'uncentered','subclass':sc,
                                 'n_s':len(idx),'r1':r[0],'r2':r[1],'r3':r[2],'degenerate':degen})

        # --- Centered ---
        recon_c, p_c, ranks_log = centered_adaptive_tucker(tensor, subclass, thr)
        err_c = np.linalg.norm(tensor - recon_c) / np.linalg.norm(tensor)
        print(f'\nCENTERED:   n_params={p_c:,}  global_rel_frob={err_c:.4f}')
        print('  Focus subclass ranks:')
        degen_c_count = 0
        for sc in FOCUS:
            n_s, r, degen = ranks_log[sc]
            if degen: degen_c_count += 1
            tag = '*** DEGENERATE ***' if degen else ''
            print(f'    {sc:5s}(n={n_s:3d}): {r} {tag}')
            ranks_table.append({'budget':budget_label,'centering':'centered','subclass':sc,
                                 'n_s':n_s,'r1':r[0],'r2':r[1],'r3':r[2],'degenerate':degen})

        print(f'\n  Focus subclasses degenerate: {degen_u_count}/6 uncentered -> {degen_c_count}/6 centered')

        # --- Gap comparison ---
        for label, recon in [('uncentered', recon_u), ('centered', recon_c)]:
            pse = per_star_err(tensor, recon)
            # rare: n < 20
            rare_mask = np.array([sum(subclass==sc)<20 for sc in subclass])
            # non-degenerate common: n>=20 AND not degenerate (use respective ranks log)
            if label == 'centered':
                degen_subs = {sc for sc,(n_s,r,d) in ranks_log.items() if d}
            else:
                degen_subs_unc = {sc for sc in FOCUS}  # previously degenerate ones
                # actually check properly
                degen_subs = set()
                for sc in np.unique(subclass):
                    idx = np.flatnonzero(subclass==sc)
                    sub = tensor[idx]
                    r = tuple(_hosvd_energy_rank(sub, m, thr) for m in range(3))
                    if r[1]<=1 or r[2]<=1:
                        degen_subs.add(sc)

            common_mask = np.array([
                sum(subclass==sc)>=20 and sc not in degen_subs for sc in subclass
            ])
            rare_err = float(pse[rare_mask].mean())
            common_err = float(pse[common_mask].mean()) if common_mask.any() else float('nan')
            gap = rare_err - common_err
            p = p_u if label=='uncentered' else p_c
            print(f'  [{label}] rare_err={rare_err:.4f}  common_err={common_err:.4f}  gap={gap:+.4f}  n_params={p:,}')
            results.append({'budget':budget_label,'threshold':thr,'centering':label,
                            'n_params':p,'global_err':err_u if label=='uncentered' else err_c,
                            'rare_err':rare_err,'common_err':common_err,'gap':gap,
                            'n_degenerate_focus':degen_u_count if label=='uncentered' else degen_c_count})

    pd.DataFrame(results).to_csv(ROOT / 'results/task2_mean_centering_results.csv', index=False)
    pd.DataFrame(ranks_table).to_csv(ROOT / 'results/task2_focus_subclass_ranks.csv', index=False)
    print('\nSaved results/task2_mean_centering_results.csv')
    print('Saved results/task2_focus_subclass_ranks.csv')


if __name__ == '__main__':
    run()
