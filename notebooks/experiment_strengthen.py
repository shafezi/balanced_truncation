"""
Strengthening experiments for stability-margin postprocessing.

Experiment 1: Robustness on best k=10 cases (perturb k, tau, seed_B)
Experiment 2: Rank-gap sweep (k vs margin gain)
Experiment 3: Out-of-family generalization (convection-diffusion-reaction)

Run with: python notebooks/experiment_strengthen.py
"""

import sys, os, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src_small.convdiff_problem import build_convdiff_problem
from src_small.convdiff_reaction_problem import build_convdiff_reaction_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability

freqs = np.logspace(-1, 3, 150)
rr = 5
nu_fixed = 1.0


def run_one_case(A, B, C, kk, rr, delta, adi_tau=1e-8, adi_jmax=150):
    """Run BT baseline + stability-penalized optimization. Returns result dict."""
    D = np.zeros((C.shape[0], B.shape[1]))
    t0 = time.time()

    adi_P = run_strategy('W-shift', A, B, tau=adi_tau, jmax=adi_jmax)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=adi_tau, jmax=adi_jmax)

    if adi_P['rank_Z'] < kk or adi_Q['rank_Z'] < kk:
        return None

    Z_P = truncate_factor(adi_P['Z'], k=kk)
    Z_Q = truncate_factor(adi_Q['Z'], k=kk)
    Ar_bt, Br_bt, Cr_bt, _, _ = build_rom_from_adi(A, B, C, D, Z_P, Z_Q, rr)
    eig_bt = np.linalg.eigvals(Ar_bt)
    bt_margin = -max(eig_bt.real)
    bt_stable = all(eig_bt.real < 0)

    err_bt, G_cache = transfer_function_error(A, B, C, D, Ar_bt, Br_bt, Cr_bt, D, freqs)
    bt_peak = np.max(err_bt)

    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        adi_P['Z'], adi_Q['Z'], k_P=kk, k_Q=kk, r=rr
    )

    res = optimize_XY_stability(
        R0, S0, A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=nu_fixed, delta=delta, maxiter=500,
    )
    err_pen, _ = transfer_function_error(
        A, B, C, D, res['A_r'], res['B_r'], res['C_r'], res['D_r'], freqs, G_cache
    )
    pen_peak = np.max(err_pen)
    elapsed = time.time() - t0

    return {
        'bt_margin': bt_margin,
        'bt_stable': bt_stable,
        'bt_peak_tf': bt_peak,
        'pen_margin': res['stability_margin'],
        'pen_stable': res['stable'],
        'pen_peak_tf': pen_peak,
        'margin_gain_pct': (res['stability_margin'] / bt_margin - 1) * 100 if bt_margin > 0 else float('inf'),
        'tf_ratio': pen_peak / bt_peak,
        'f_small': res['f_small'],
        'nfev': res['nfev'],
        'elapsed': elapsed,
    }


# ============================================================================
# EXPERIMENT 1: Robustness on best k=10 cases
# ============================================================================
print("=" * 100)
print("EXPERIMENT 1: Robustness on best k=10 cases")
print("=" * 100)

exp1_cases = [
    {"label": "Case A: eps=0.005, c=(2,1)", "eps": 0.005, "c1": 2.0, "c2": 1.0},
    {"label": "Case B: eps=0.002, c=(2,1)", "eps": 0.002, "c1": 2.0, "c2": 1.0},
]

delta_robustness = 2

for case in exp1_cases:
    print(f"\n--- {case['label']} ---")
    print(f"{'Variation':>25} {'k':>3} {'BT_margin':>10} {'Pen_margin':>10} {'Gain%':>7} "
          f"{'TF_ratio':>9} {'f_small':>10} {'stable':>7} {'time':>6}")
    print("-" * 100)

    # 1a: k sweep
    for kk in [9, 10, 11, 12]:
        A, B, C = build_convdiff_problem(
            grid_size=30, epsilon=case['eps'], c1=case['c1'], c2=case['c2'], m=3, p=3
        )
        r = run_one_case(A, B, C, kk, rr, delta_robustness)
        if r is None:
            print(f"{'k=' + str(kk):>25} {kk:>3}   ADI rank too low")
            continue
        print(f"{'k=' + str(kk):>25} {kk:>3} {r['bt_margin']:10.4f} {r['pen_margin']:10.4f} "
              f"{r['margin_gain_pct']:+6.0f}% {r['tf_ratio']:9.2f} {r['f_small']:10.2e} "
              f"{str(r['pen_stable']):>7} {r['elapsed']:5.1f}s")

    # 1b: ADI tau sweep (at k=10)
    for tau in [1e-6, 1e-8, 1e-10]:
        A, B, C = build_convdiff_problem(
            grid_size=30, epsilon=case['eps'], c1=case['c1'], c2=case['c2'], m=3, p=3
        )
        r = run_one_case(A, B, C, 10, rr, delta_robustness, adi_tau=tau)
        if r is None:
            print(f"{'tau=' + f'{tau:.0e}':>25} {10:>3}   ADI rank too low")
            continue
        print(f"{'tau=' + f'{tau:.0e}':>25} {10:>3} {r['bt_margin']:10.4f} {r['pen_margin']:10.4f} "
              f"{r['margin_gain_pct']:+6.0f}% {r['tf_ratio']:9.2f} {r['f_small']:10.2e} "
              f"{str(r['pen_stable']):>7} {r['elapsed']:5.1f}s")

    # 1c: seed_B sweep (at k=10)
    for seed in [0, 1, 2]:
        A, B, C = build_convdiff_problem(
            grid_size=30, epsilon=case['eps'], c1=case['c1'], c2=case['c2'],
            m=3, p=3, seed_B=seed
        )
        r = run_one_case(A, B, C, 10, rr, delta_robustness)
        if r is None:
            print(f"{'seed_B=' + str(seed):>25} {10:>3}   ADI rank too low")
            continue
        print(f"{'seed_B=' + str(seed):>25} {10:>3} {r['bt_margin']:10.4f} {r['pen_margin']:10.4f} "
              f"{r['margin_gain_pct']:+6.0f}% {r['tf_ratio']:9.2f} {r['f_small']:10.2e} "
              f"{str(r['pen_stable']):>7} {r['elapsed']:5.1f}s")


# ============================================================================
# EXPERIMENT 2: Rank-gap sweep
# ============================================================================
print("\n" + "=" * 100)
print("EXPERIMENT 2: Rank-gap sweep (eps=0.005, c=(2,1), r=5)")
print("=" * 100)

A, B, C = build_convdiff_problem(grid_size=30, epsilon=0.005, c1=2.0, c2=1.0, m=3, p=3)
D = np.zeros((C.shape[0], B.shape[1]))

k_values = [6, 7, 8, 10, 13, 15]
delta_values = [0, 2, 3, 5]

print(f"\n{'k':>3} {'k-r':>4} {'delta':>6} {'BT_margin':>10} {'Pen_margin':>10} {'Gain%':>7} "
      f"{'peak_TF':>10} {'TF_ratio':>9} {'f_small':>10} {'stable':>7}")
print("-" * 100)

rank_gap_summary = []

for kk in k_values:
    best_for_k = None
    for delta in delta_values:
        r = run_one_case(A, B, C, kk, rr, delta)
        if r is None:
            print(f"{kk:>3} {kk-rr:>4} {delta:>6}   ADI rank too low")
            continue
        print(f"{kk:>3} {kk-rr:>4} {delta:>6} {r['bt_margin']:10.4f} {r['pen_margin']:10.4f} "
              f"{r['margin_gain_pct']:+6.0f}% {r['pen_peak_tf']:10.4e} {r['tf_ratio']:9.2f} "
              f"{r['f_small']:10.2e} {str(r['pen_stable']):>7}")
        if r['pen_stable'] and r['tf_ratio'] <= 1.15:
            if best_for_k is None or r['margin_gain_pct'] > best_for_k['margin_gain_pct']:
                best_for_k = {**r, 'k': kk, 'delta': delta, 'gap': kk - rr}
    if best_for_k:
        rank_gap_summary.append(best_for_k)
    print()

print("\nRank-gap summary (best sweet-spot per k, TF ratio <= 1.15):")
print(f"{'k':>3} {'k-r':>4} {'delta':>6} {'margin_gain':>12} {'TF_ratio':>9}")
print("-" * 45)
for s in rank_gap_summary:
    print(f"{s['k']:>3} {s['gap']:>4} {s['delta']:>6} {s['margin_gain_pct']:+10.0f}% {s['tf_ratio']:9.2f}")


# ============================================================================
# EXPERIMENT 3: Out-of-family generalization (reaction term)
# ============================================================================
print("\n" + "=" * 100)
print("EXPERIMENT 3: Convection-diffusion-reaction generalization")
print("=" * 100)

sigma_values = [0.1, 1.0, 5.0]
delta_gen = [0, 2, 3]
kk_gen = 10

print(f"\n{'sigma':>6} {'delta':>6} {'BT_margin':>10} {'Pen_margin':>10} {'Gain%':>7} "
      f"{'peak_TF':>10} {'TF_ratio':>9} {'f_small':>10} {'stable':>7}")
print("-" * 90)

for sigma in sigma_values:
    A, B, C = build_convdiff_reaction_problem(
        grid_size=30, epsilon=0.005, c1=2.0, c2=1.0,
        sigma=sigma, m=3, p=3,
    )
    for delta in delta_gen:
        r = run_one_case(A, B, C, kk_gen, rr, delta)
        if r is None:
            print(f"{sigma:>6.1f} {delta:>6}   ADI rank too low")
            continue
        print(f"{sigma:>6.1f} {delta:>6} {r['bt_margin']:10.4f} {r['pen_margin']:10.4f} "
              f"{r['margin_gain_pct']:+6.0f}% {r['pen_peak_tf']:10.4e} {r['tf_ratio']:9.2f} "
              f"{r['f_small']:10.2e} {str(r['pen_stable']):>7}")
    print()


print("\n" + "=" * 100)
print("ALL EXPERIMENTS COMPLETE")
print("=" * 100)
