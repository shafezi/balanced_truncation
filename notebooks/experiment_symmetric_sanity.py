"""
Sanity check: does the stability-margin postprocessing do anything on
the symmetric FDM1 benchmark?

Uses the CURRENT stability-margin objective (NOT the old symmetry penalty).
Same settings as the earlier symmetric experiment: kc=ko=40, r=10.

Run with: python notebooks/experiment_symmetric_sanity.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt

from src.problems import build_fdm1_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability
from src_small.balance_diagnostics import compute_balance_diagnostics


def run_sym_sanity(kc=40, ko=40, r=10, nu_fixed=1.0,
                   deltas=(0, 2, 3, 5)):
    A, B, C = build_fdm1_problem(grid_size=60, m=5, p=5)
    D = np.zeros((C.shape[0], B.shape[1]))
    n = A.shape[0]

    from scipy.sparse import linalg as spla
    print(f"FDM1 symmetric benchmark: n={n}, ||A-A^T|| = {spla.norm(A - A.T):.2e}")
    print(f"kc={kc}, ko={ko}, r={r}")

    # LR-ADI warm start
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)

    Z_P = truncate_factor(adi_P['Z'], k=kc)
    Z_Q = truncate_factor(adi_Q['Z'], k=ko)
    Ar_bt, Br_bt, Cr_bt, _, _ = build_rom_from_adi(A, B, C, D, Z_P, Z_Q, r)
    eig_bt = np.linalg.eigvals(Ar_bt)
    bt_margin = -max(eig_bt.real)

    freqs = np.logspace(-2, 4, 200)
    err_bt, G_cache = transfer_function_error(
        A, B, C, D, Ar_bt, Br_bt, Cr_bt, D, freqs
    )
    bt_peak = np.max(err_bt)

    print(f"\nBT baseline: margin = {bt_margin:.4f}, peak TF = {bt_peak:.4e}")
    print(f"BT eig(Ar) real parts: {np.sort(eig_bt.real)}")
    print(f"||Ar - Ar^T||_F for BT: {np.linalg.norm(Ar_bt - Ar_bt.T):.4e}")

    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        adi_P['Z'], adi_Q['Z'], k_P=kc, k_Q=ko, r=r
    )

    # BT baseline diagnostics
    U_bt = R0 @ Y0
    W_bt = S0 @ X0
    d_bt = compute_balance_diagnostics(U_bt, W_bt, R0, S0)

    rows = []
    rows.append({
        "delta": "BT",
        "margin": bt_margin,
        "peak_tf": bt_peak,
        "tf_ratio": 1.0,
        "biorth": d_bt['biorth'],
        "diag_P_rel": d_bt['diag_P_rel'],
        "diag_Q_rel": d_bt['diag_Q_rel'],
        "match_rel": d_bt['match_rel'],
        "asym": float(np.linalg.norm(Ar_bt - Ar_bt.T)),
        "max_eig_sym": float(max(np.linalg.eigvalsh(0.5 * (Ar_bt + Ar_bt.T)))),
        "stable": bool(all(eig_bt.real < 0)),
        "tf_errors": err_bt,
    })

    print(f"\n{'delta':>6} {'margin':>8} {'gain%':>7} {'peak_TF':>10} {'TF_ratio':>9} "
          f"{'biorth':>10} {'diag_P':>8} {'asym':>8} {'maxEigSym':>10} {'stable':>7}")
    print('-' * 100)
    print(f"{'BT':>6} {bt_margin:8.4f} {'---':>7} {bt_peak:10.4e} {1.0:9.4f} "
          f"{d_bt['biorth']:10.2e} {d_bt['diag_P_rel']:8.4f} "
          f"{np.linalg.norm(Ar_bt - Ar_bt.T):8.2e} "
          f"{max(np.linalg.eigvalsh(0.5 * (Ar_bt + Ar_bt.T))):10.4f} True")

    for delta_val in deltas:
        res = optimize_XY_stability(
            R0, S0, A, B, C, X0.copy(), Y0.copy(),
            mu=1.0, nu=nu_fixed, delta=delta_val, maxiter=500,
        )
        U = R0 @ res['Y']
        W = S0 @ res['X']
        d = compute_balance_diagnostics(U, W, R0, S0)

        err, _ = transfer_function_error(
            A, B, C, D, res['A_r'], res['B_r'], res['C_r'], res['D_r'],
            freqs, G_cache,
        )
        peak_tf = np.max(err)
        ratio = peak_tf / bt_peak
        gain = (res['stability_margin'] / bt_margin - 1) * 100
        asym = np.linalg.norm(res['A_r'] - res['A_r'].T)
        max_eig_sym = max(np.linalg.eigvalsh(0.5 * (res['A_r'] + res['A_r'].T)))

        rows.append({
            "delta": delta_val,
            "margin": res['stability_margin'],
            "peak_tf": peak_tf,
            "tf_ratio": ratio,
            "biorth": d['biorth'],
            "diag_P_rel": d['diag_P_rel'],
            "diag_Q_rel": d['diag_Q_rel'],
            "match_rel": d['match_rel'],
            "asym": float(asym),
            "max_eig_sym": float(max_eig_sym),
            "stable": res['stable'],
            "tf_errors": err,
        })

        print(f"{delta_val:6.1f} {res['stability_margin']:8.4f} {gain:+6.0f}% "
              f"{peak_tf:10.4e} {ratio:9.4f} "
              f"{d['biorth']:10.2e} {d['diag_P_rel']:8.4f} "
              f"{asym:8.2e} {max_eig_sym:10.4f} {str(res['stable']):>7}")

    return rows, freqs


def plot_results(rows, freqs):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: TF error curves
    ax = axes[0]
    for row in rows:
        if row['delta'] == "BT":
            ax.loglog(freqs, row['tf_errors'], 'k-', linewidth=2,
                      label=f"BT (margin={row['margin']:.2f})")
        else:
            ax.loglog(freqs, row['tf_errors'], '--',
                      label=f"delta={row['delta']} (margin={row['margin']:.2f})")
    ax.set_xlabel("$\\omega$")
    ax.set_ylabel("$\\|G(j\\omega) - G_r(j\\omega)\\|_2$")
    ax.set_title("TF error: symmetric FDM1")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: margin vs TF ratio
    ax = axes[1]
    for row in rows:
        if row['delta'] == "BT":
            ax.plot(row['margin'], row['tf_ratio'], 'k*', markersize=15, label='BT')
        else:
            ax.plot(row['margin'], row['tf_ratio'], 'o', markersize=10,
                    label=f"delta={row['delta']}")
    ax.axhline(1.0, color='gray', linestyle=':', linewidth=1)
    ax.set_xlabel("Stability margin")
    ax.set_ylabel("TF ratio vs BT")
    ax.set_title("Pareto: symmetric FDM1")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/shafezi/Documents/LB/notebooks/symmetric_sanity.png', dpi=100)
    print(f"\nPlot saved to notebooks/symmetric_sanity.png")
    plt.close()


if __name__ == "__main__":
    rows, freqs = run_sym_sanity()
    plot_results(rows, freqs)
    print("\nDONE")
