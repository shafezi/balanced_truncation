"""
Rerun all four regimes with the TRUE H2 objective (Lyapunov-based).

This is the 'fixed' version after validation showed the sampled objective
was a grid-dependent proxy.

Compares: BT, old proxy, sampled-H2 (the buggy one), TRUE H2 (the fix).
Reports: true H2 relative error (via Lyapunov), peak TF on dense test grid,
stability margin, wall-clock.

Run: python notebooks_direct_h2/run_true_h2_experiments.py
"""

import sys, os, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from scipy import linalg as la

from src.problems import build_fdm1_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error

from src_small.convdiff_problem import build_convdiff_problem
from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.stability_experiment import optimize_XY_stability

from src_direct_h2.direct_optimizer import optimize_direct_h2, bt_warm_start
from src_direct_h2.true_h2_optimizer import optimize_direct_true_h2
from src_direct_h2.true_h2 import true_h2_error_sq


TEST_FREQS = np.logspace(-3, 4, 500)


def peak_tf_on_grid(A, B, C, A_r, B_r, C_r, freqs):
    D_full = np.zeros((C.shape[0], B.shape[1]))
    err, _ = transfer_function_error(A, B, C, D_full, A_r, B_r, C_r, D_full, freqs)
    return float(np.max(err))


def setup_regime(regime_id):
    if regime_id == 'R1':
        A, B, C = build_convdiff_problem(grid_size=30, epsilon=0.005,
                                            c1=2.0, c2=1.0, m=3, p=3)
        adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)
        kk, r = 10, 5
        delta, kappa = 2.0, 1.0
    elif regime_id == 'R2':
        A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
        adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
        kk, r = 10, 5
        delta, kappa = 0.5, 1.0
    elif regime_id == 'R3':
        A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
        adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
        kk, r = 3, 2
        delta, kappa = 0.1, 0.1
    elif regime_id == 'R4':
        A, B, C = build_fdm1_problem(grid_size=30, m=3, p=3)
        adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
        kk, r = 20, 5
        delta, kappa = 0.5, 1.0

    R_f = truncate_factor(adi_P['Z'], k=kk)
    S_f = truncate_factor(adi_Q['Z'], k=kk)
    return dict(A=A, B=B, C=C, R=R_f, S=S_f, r=r, kk=kk,
                 kappa=kappa, delta=delta, regime_id=regime_id)


def run_regime(cfg):
    rid = cfg['regime_id']
    print(f"\n{'=' * 90}\n{rid}\n{'=' * 90}")
    A, B, C = cfg['A'], cfg['B'], cfg['C']
    n = A.shape[0]
    D_full = np.zeros((C.shape[0], B.shape[1]))
    print(f"n={n}, kc={cfg['R'].shape[1]}, ko={cfg['S'].shape[1]}, r={cfg['r']}")

    # BT baseline
    A_r, B_r, C_r, _, _ = build_rom_from_adi(
        A, B, C, D_full, cfg['R'], cfg['S'], cfg['r'],
    )
    eig = np.linalg.eigvals(A_r)
    h2_BT_sq, _, h2_BT_rel = true_h2_error_sq(A, B, C, A_r, B_r, C_r)
    peak_BT = peak_tf_on_grid(A, B, C, A_r, B_r, C_r, TEST_FREQS)
    margin_BT = float(-max(eig.real))
    print(f"\nBT: true_H2_rel = {h2_BT_rel:.4e}, peak_TF = {peak_BT:.4e}, margin = {margin_BT:.4f}")

    # Old proxy
    X0, Y0 = bt_warm_start(cfg['R'], cfg['S'], cfg['r'])
    res_p = optimize_XY_stability(
        cfg['R'], cfg['S'], A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=1.0, delta=2.0, maxiter=500,
    )
    _, _, h2_P_rel = true_h2_error_sq(A, B, C, res_p['A_r'], res_p['B_r'], res_p['C_r'])
    peak_P = peak_tf_on_grid(A, B, C, res_p['A_r'], res_p['B_r'], res_p['C_r'], TEST_FREQS)
    margin_P = float(-max(np.linalg.eigvals(res_p['A_r']).real))
    print(f"Old proxy: true_H2_rel = {h2_P_rel:.4e} ({h2_P_rel/h2_BT_rel:.3f}x BT), "
          f"peak_TF = {peak_P:.4e} ({peak_P/peak_BT:.3f}x BT), margin = {margin_P:.4f}")

    # Sampled direct-H2 (the buggy one — for comparison)
    freqs_old = np.logspace(-1, 3, 150)
    t0 = time.time()
    res_s = optimize_direct_h2(A, B, C, cfg['R'], cfg['S'], cfg['r'], freqs_old,
                                 kappa=cfg['kappa'], delta=cfg['delta'], maxiter=500)
    t_s = time.time() - t0
    _, _, h2_S_rel = true_h2_error_sq(A, B, C, res_s['A_r'], res_s['B_r'], res_s['C_r'])
    peak_S = peak_tf_on_grid(A, B, C, res_s['A_r'], res_s['B_r'], res_s['C_r'], TEST_FREQS)
    print(f"Sampled H2 (buggy): true_H2_rel = {h2_S_rel:.4e} ({h2_S_rel/h2_BT_rel:.3f}x BT), "
          f"peak_TF = {peak_S:.4e} ({peak_S/peak_BT:.3f}x BT), "
          f"margin = {res_s['margin']:.4f}, nfev = {res_s['nfev']}, time = {t_s:.1f}s")

    # TRUE H2 direct method (the fix)
    t0 = time.time()
    res_t = optimize_direct_true_h2(
        A, B, C, cfg['R'], cfg['S'], cfg['r'],
        kappa=cfg['kappa'], delta=cfg['delta'], maxiter=500,
    )
    t_t = time.time() - t0
    _, _, h2_T_rel = true_h2_error_sq(A, B, C, res_t['A_r'], res_t['B_r'], res_t['C_r'])
    peak_T = peak_tf_on_grid(A, B, C, res_t['A_r'], res_t['B_r'], res_t['C_r'], TEST_FREQS)
    print(f"TRUE H2 (fixed):    true_H2_rel = {h2_T_rel:.4e} ({h2_T_rel/h2_BT_rel:.3f}x BT), "
          f"peak_TF = {peak_T:.4e} ({peak_T/peak_BT:.3f}x BT), "
          f"margin = {res_t['margin']:.4f}, nfev = {res_t['nfev']}, time = {t_t:.1f}s")

    return {
        'regime_id': rid,
        'BT': {'h2_rel': h2_BT_rel, 'peak_tf': peak_BT, 'margin': margin_BT},
        'proxy': {'h2_rel': h2_P_rel, 'peak_tf': peak_P, 'margin': margin_P},
        'sampled': {'h2_rel': h2_S_rel, 'peak_tf': peak_S,
                     'margin': res_s['margin'], 'time': t_s},
        'true': {'h2_rel': h2_T_rel, 'peak_tf': peak_T,
                  'margin': res_t['margin'], 'time': t_t},
    }


all_results = []
for rid in ['R1', 'R2', 'R3', 'R4']:
    cfg = setup_regime(rid)
    all_results.append(run_regime(cfg))


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

print("\n" + "=" * 110)
print("SUMMARY — TRUE H2 (Lyapunov-based) is the correct metric")
print("=" * 110)
print(f"{'Regime':>8} {'Method':>14} {'true H2 rel':>14} "
       f"{'vs BT':>8} {'peak TF':>10} {'vs BT':>8} {'margin':>10}")
print('-' * 80)
for r in all_results:
    rid = r['regime_id']
    bt = r['BT']
    print(f"{rid:>8} {'BT':>14} {bt['h2_rel']:14.4e} "
          f"{1.0:8.3f} {bt['peak_tf']:10.4e} {1.0:8.3f} {bt['margin']:10.4f}")
    for key, name in [('proxy', 'old proxy'), ('sampled', 'sampled-H2 BUG'), ('true', 'TRUE H2 FIX')]:
        m = r[key]
        print(f"{'':>8} {name:>14} {m['h2_rel']:14.4e} "
              f"{m['h2_rel']/bt['h2_rel']:8.3f} "
              f"{m['peak_tf']:10.4e} {m['peak_tf']/bt['peak_tf']:8.3f} "
              f"{m['margin']:10.4f}")


# Verdict
print("\n" + "=" * 110)
print("VERDICT")
print("=" * 110)

true_better = sum(1 for r in all_results
                   if r['true']['h2_rel'] < r['BT']['h2_rel'])
true_tied = sum(1 for r in all_results
                 if 0.99 <= r['true']['h2_rel'] / r['BT']['h2_rel'] <= 1.01)
true_worse = sum(1 for r in all_results
                  if r['true']['h2_rel'] > r['BT']['h2_rel'] * 1.01)
print(f"TRUE-H2 method vs BT on true H2:")
print(f"  better: {true_better}/4")
print(f"  tied:   {true_tied}/4")
print(f"  worse:  {true_worse}/4")
