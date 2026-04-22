"""
Nu-continuation experiment: disambiguate whether TF improvements come from
the stability penalty's magnitude or from its directional effect.

Sweeps nu from 0 to 100 at fixed delta=2, comparing margin and TF error.

Run with: python notebooks/experiment_nu_continuation.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src_small.convdiff_problem import build_convdiff_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability

freqs = np.logspace(-1, 3, 150)

cases = [
    {'label': 'eps=0.005, c=(2,1), k=10', 'eps': 0.005, 'c1': 2.0, 'c2': 1.0, 'kk': 10},
    {'label': 'eps=0.002, c=(2,1), k=10', 'eps': 0.002, 'c1': 2.0, 'c2': 1.0, 'kk': 10},
]

nu_values = [0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]

for case in cases:
    A, B, C = build_convdiff_problem(grid_size=30, epsilon=case['eps'],
                                      c1=case['c1'], c2=case['c2'], m=3, p=3)
    D = np.zeros((C.shape[0], B.shape[1]))
    kk = case['kk']

    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)

    Z_P = truncate_factor(adi_P['Z'], k=kk)
    Z_Q = truncate_factor(adi_Q['Z'], k=kk)
    Ar_bt, Br_bt, Cr_bt, _, _ = build_rom_from_adi(A, B, C, D, Z_P, Z_Q, 5)
    eig_bt = np.linalg.eigvals(Ar_bt)
    bt_margin = -max(eig_bt.real)
    err_bt, G_cache = transfer_function_error(A, B, C, D, Ar_bt, Br_bt, Cr_bt, D, freqs)
    bt_peak = np.max(err_bt)

    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        adi_P['Z'], adi_Q['Z'], k_P=kk, k_Q=kk, r=5
    )

    print(f'\n{"=" * 95}')
    print(f'{case["label"]}  |  BT margin={bt_margin:.4f}, BT peak TF={bt_peak:.4e}')
    print(f'{"=" * 95}')
    print(f'{"nu":>12} {"margin":>8} {"gain%":>7} {"peak_TF":>10} {"TF_ratio":>9} '
          f'{"f_small":>10} {"f_stab":>10} {"nfev":>5}')
    print('-' * 85)

    for nu_val in nu_values:
        res = optimize_XY_stability(
            R0, S0, A, B, C, X0.copy(), Y0.copy(),
            mu=1.0, nu=nu_val, delta=2.0, maxiter=500,
        )
        err, _ = transfer_function_error(
            A, B, C, D, res['A_r'], res['B_r'], res['C_r'], res['D_r'], freqs, G_cache
        )
        peak_tf = np.max(err)
        ratio = peak_tf / bt_peak
        gain = (res['stability_margin'] / bt_margin - 1) * 100 if bt_margin > 0 else float('inf')
        print(f'{nu_val:12.1e} {res["stability_margin"]:8.4f} {gain:+6.0f}% '
              f'{peak_tf:10.4e} {ratio:9.4f} {res["f_small"]:10.2e} '
              f'{res["f_stab"]:10.2e} {res["nfev"]:5d}')

print("\nDONE")
