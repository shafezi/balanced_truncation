"""
Exhaustive enumeration of all C(k,r) balanced subsets.

For each r-subset of singular directions of H = S^T R, construct
the BT-compatible projection and evaluate stability margin + TF error.
Compare against the standard top-r SVD choice and the optimizer's solution.

Run with: python notebooks/experiment_enumerate_subsets.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from itertools import combinations
from src_small.convdiff_problem import build_convdiff_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.penalty_small import build_small_bt_warm_start_from_adi, eval_small_balance
from src_small.stability_experiment import optimize_XY_stability

freqs = np.logspace(-1, 3, 150)


def enumerate_all_subsets(A, B, C, Z_P, Z_Q, kk, rr, freqs, G_cache=None):
    """
    Enumerate all C(kk, rr) balanced subsets and evaluate each.

    Returns
    -------
    results : list of dicts, one per subset
    G_cache : precomputed full TF values
    """
    D = np.zeros((C.shape[0], B.shape[1]))
    R = truncate_factor(Z_P, k=kk)
    S = truncate_factor(Z_Q, k=kk)
    ko, kc = S.shape[1], R.shape[1]

    H = S.T @ R
    U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)

    A_small = S.T @ (A @ R)
    B_small = S.T @ B
    C_small = C @ R

    M = H @ H.T
    N = H.T @ H

    results = []
    all_indices = list(range(min(len(sig_H), kk)))

    for subset in combinations(all_indices, rr):
        subset = list(subset)
        sig_sub = sig_H[subset]

        if np.any(sig_sub < 1e-14):
            continue

        sig_isq = 1.0 / np.sqrt(sig_sub)
        X_s = U_H[:, subset] * sig_isq
        Y_s = VT_H[subset, :].T * sig_isq

        A_r = X_s.T @ A_small @ Y_s
        B_r = X_s.T @ B_small
        C_r = C_small @ Y_s

        eig_Ar = np.linalg.eigvals(A_r)
        max_re = float(max(eig_Ar.real))
        stable = bool(all(eig_Ar.real < 0))
        margin = -max_re

        eig_sym = np.linalg.eigvalsh(0.5 * (A_r + A_r.T))

        f_sm, sm_terms, _, _ = eval_small_balance(M, N, H, X_s, Y_s)

        if stable:
            err, G_cache_out = transfer_function_error(
                A, B, C, D, A_r, B_r, C_r, D, freqs,
                G_full_cache=G_cache,
            )
            if G_cache is None:
                G_cache = G_cache_out
            peak_tf = float(np.max(err))
        else:
            peak_tf = float('inf')

        is_top_r = (subset == list(range(rr)))

        results.append({
            'subset': tuple(subset),
            'is_top_r': is_top_r,
            'hsv_selected': sig_sub.tolist(),
            'margin': margin,
            'max_re': max_re,
            'stable': stable,
            'peak_tf': peak_tf,
            'f_small': float(f_sm),
            'max_eig_sym': float(max(eig_sym)),
            'A_r': A_r,
            'X': X_s,
            'Y': Y_s,
        })

    return results, G_cache, R, S


def compare_optimizer_to_subsets(A, B, C, R, S, X_opt, Y_opt, subset_results, freqs, G_cache):
    """Check if the optimizer's solution matches any subset solution."""
    D = np.zeros((C.shape[0], B.shape[1]))
    H = S.T @ R
    M = H @ H.T
    N = H.T @ H
    A_small = S.T @ (A @ R)
    B_small = S.T @ B
    C_small = C @ R

    A_r_opt = X_opt.T @ A_small @ Y_opt
    B_r_opt = X_opt.T @ B_small
    C_r_opt = C_small @ Y_opt

    eig_opt = np.linalg.eigvals(A_r_opt)
    margin_opt = -max(eig_opt.real)

    err_opt, _ = transfer_function_error(
        A, B, C, D, A_r_opt, B_r_opt, C_r_opt, D, freqs, G_cache
    )
    peak_tf_opt = float(np.max(err_opt))

    f_sm_opt, _, _, _ = eval_small_balance(M, N, H, X_opt, Y_opt)

    # Check distance to each subset solution
    distances = []
    for sr in subset_results:
        # Compare A_r matrices (invariant to X,Y reparametrization)
        dist_Ar = np.linalg.norm(A_r_opt - sr['A_r'], 'fro')
        distances.append(dist_Ar)

    min_dist_idx = int(np.argmin(distances))
    min_dist = distances[min_dist_idx]
    nearest_subset = subset_results[min_dist_idx]

    return {
        'margin': margin_opt,
        'peak_tf': peak_tf_opt,
        'f_small': float(f_sm_opt),
        'nearest_subset': nearest_subset['subset'],
        'nearest_subset_dist': min_dist,
        'nearest_subset_margin': nearest_subset['margin'],
        'nearest_subset_tf': nearest_subset['peak_tf'],
        'A_r': A_r_opt,
    }


# ============================================================================
# MAIN
# ============================================================================

cases = [
    {'label': 'eps=0.005, c=(2,1)', 'eps': 0.005, 'c1': 2.0, 'c2': 1.0},
    {'label': 'eps=0.002, c=(2,1)', 'eps': 0.002, 'c1': 2.0, 'c2': 1.0},
]

kk, rr = 8, 5
from math import comb
print(f"k={kk}, r={rr}: C({kk},{rr}) = {comb(kk, rr)} subsets to enumerate")
print()

for case in cases:
    A, B, C = build_convdiff_problem(
        grid_size=30, epsilon=case['eps'], c1=case['c1'], c2=case['c2'], m=3, p=3
    )
    D = np.zeros((C.shape[0], B.shape[1]))

    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)

    print(f"{'=' * 100}")
    print(f"{case['label']}, k={kk}, r={rr}")
    print(f"{'=' * 100}")

    # 1. Enumerate all subsets
    subs, G_cache, R0, S0 = enumerate_all_subsets(
        A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, freqs
    )

    # 2. Find top-r, best-margin, best-TF subsets
    top_r = [s for s in subs if s['is_top_r']][0]

    stable_subs = [s for s in subs if s['stable']]
    best_margin = max(stable_subs, key=lambda s: s['margin'])
    best_tf = min(stable_subs, key=lambda s: s['peak_tf'])

    # Also find best combined (Pareto-dominating top-r in both metrics)
    dominating = [s for s in stable_subs
                  if s['margin'] >= top_r['margin'] and s['peak_tf'] <= top_r['peak_tf']
                  and s['subset'] != top_r['subset']]

    print(f"\nAll {len(subs)} subsets enumerated. {len(stable_subs)} are stable.\n")

    print(f"{'Subset':>20} {'Margin':>8} {'Peak TF':>10} {'f_small':>10} {'Stable':>7}")
    print("-" * 65)
    print(f"{'top-r ' + str(top_r['subset']):>20} {top_r['margin']:8.4f} {top_r['peak_tf']:10.4e} "
          f"{top_r['f_small']:10.2e} {str(top_r['stable']):>7}")
    print(f"{'best-margin ' + str(best_margin['subset']):>20} {best_margin['margin']:8.4f} "
          f"{best_margin['peak_tf']:10.4e} {best_margin['f_small']:10.2e} {str(best_margin['stable']):>7}")
    print(f"{'best-TF ' + str(best_tf['subset']):>20} {best_tf['margin']:8.4f} "
          f"{best_tf['peak_tf']:10.4e} {best_tf['f_small']:10.2e} {str(best_tf['stable']):>7}")

    if dominating:
        print(f"\nSubsets that DOMINATE top-r (better margin AND better TF): {len(dominating)}")
        # Sort by margin descending
        dominating.sort(key=lambda s: s['margin'], reverse=True)
        for d in dominating[:10]:
            print(f"  {str(d['subset']):>20} margin={d['margin']:8.4f} TF={d['peak_tf']:10.4e}")
    else:
        print(f"\nNo subset dominates top-r in both metrics.")

    # Rank of top-r among all stable subsets
    margins_sorted = sorted([s['margin'] for s in stable_subs], reverse=True)
    tfs_sorted = sorted([s['peak_tf'] for s in stable_subs])
    top_r_margin_rank = margins_sorted.index(top_r['margin']) + 1 if top_r['stable'] else 'N/A'
    top_r_tf_rank = tfs_sorted.index(top_r['peak_tf']) + 1 if top_r['stable'] else 'N/A'

    print(f"\nTop-r ranking among {len(stable_subs)} stable subsets:")
    print(f"  Margin rank: {top_r_margin_rank} / {len(stable_subs)}")
    print(f"  TF rank: {top_r_tf_rank} / {len(stable_subs)}")

    # 3. Run optimizer and compare
    print(f"\n--- Optimizer comparison ---")
    X0, Y0 = None, None
    _, _, X0, Y0 = build_small_bt_warm_start_from_adi(
        adi_P['Z'], adi_Q['Z'], k_P=kk, k_Q=kk, r=rr
    )

    for nu_val, delta_val in [(1e-10, 2.0), (1e-6, 2.0), (1.0, 2.0)]:
        res = optimize_XY_stability(
            R0, S0, A, B, C, X0.copy(), Y0.copy(),
            mu=1.0, nu=nu_val, delta=delta_val, maxiter=500,
        )

        comp = compare_optimizer_to_subsets(
            A, B, C, R0, S0, res['X'], res['Y'], subs, freqs, G_cache
        )

        print(f"\n  nu={nu_val:.1e}, delta={delta_val}:")
        print(f"    Optimizer:  margin={comp['margin']:.4f}, TF={comp['peak_tf']:.4e}, f_small={comp['f_small']:.2e}")
        print(f"    Nearest subset: {comp['nearest_subset']}, dist(A_r)={comp['nearest_subset_dist']:.4e}")
        print(f"    That subset:    margin={comp['nearest_subset_margin']:.4f}, TF={comp['nearest_subset_tf']:.4e}")
        on_subset = comp['nearest_subset_dist'] < 1e-3
        print(f"    On a subset solution: {on_subset}")

    # 4. Full distribution summary
    print(f"\n--- Distribution of all {len(stable_subs)} stable subsets ---")
    margins_arr = np.array([s['margin'] for s in stable_subs])
    tfs_arr = np.array([s['peak_tf'] for s in stable_subs])
    print(f"  Margin: min={margins_arr.min():.4f}, median={np.median(margins_arr):.4f}, "
          f"max={margins_arr.max():.4f}, mean={margins_arr.mean():.4f}")
    print(f"  TF:     min={tfs_arr.min():.4e}, median={np.median(tfs_arr):.4e}, "
          f"max={tfs_arr.max():.4e}, mean={tfs_arr.mean():.4e}")
    print(f"  Top-r:  margin={top_r['margin']:.4f} (percentile={100*(margins_arr <= top_r['margin']).mean():.0f}%), "
          f"TF={top_r['peak_tf']:.4e} (percentile={100*(tfs_arr >= top_r['peak_tf']).mean():.0f}%)")

    print()


print("=" * 100)
print("ENUMERATION COMPLETE")
print("=" * 100)
