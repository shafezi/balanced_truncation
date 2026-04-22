"""
Run the direct-H2 method on all four previously-studied first-order regimes
and compare against BT baseline and old proxy method.

Regimes:
  R1. 2D nonsymmetric convection-diffusion  (main positive case, under-saturated BT)
  R2. 1D nonsymmetric convection-diffusion  (saturated, r=5 — negative regime)
  R3. 1D nonsymmetric convection-diffusion  (favorable, r=2)
  R4. 2D symmetric FDM1                     (no-op sanity case)

For each regime:
  - Standard BT (build_rom_from_adi)
  - Old proxy method (optimize_XY_stability from src_small)
  - Direct-H2 method (new, in src_direct_h2)
  - Report: peak TF error, stability margin, H2 relative error, structural diagnostics

Run: python notebooks_direct_h2/run_all_experiments.py
"""

import sys, os, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg as la

from src.problems import build_fdm1_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error

from src_small.convdiff_problem import build_convdiff_problem
from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability

from src_direct_h2.h2_objective import compute_fom_tf, trapezoid_weights
from src_direct_h2.direct_optimizer import (
    optimize_direct_h2, bt_warm_start, precompute_small_ops,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

TF_FREQS = np.logspace(-1, 3, 150)


def compute_h2_relative(A, B, C, A_r, B_r, C_r, freqs=None, G_cache=None):
    """Sampled relative H2 error = ||G - G_r||^2 / ||G||^2."""
    if freqs is None:
        freqs = TF_FREQS
    if G_cache is None:
        G_cache = compute_fom_tf(A, B, C, np.zeros((C.shape[0], B.shape[1])), freqs)
    weights = trapezoid_weights(freqs)
    r = A_r.shape[0]
    I_r = np.eye(r)
    err_sq = 0.0
    fom_sq = 0.0
    for i, w in enumerate(freqs):
        s = 1j * w
        G_r_i = C_r @ la.solve(s * I_r - A_r, B_r)
        E = G_cache[i] - G_r_i
        err_sq += weights[i] * float(np.sum(np.real(E * np.conj(E))))
        fom_sq += weights[i] * float(np.sum(np.real(G_cache[i] * np.conj(G_cache[i]))))
    return err_sq / max(fom_sq, 1e-30), err_sq, fom_sq


def run_regime(label, A, B, C, R_factor, S_factor, r, kk,
                kappa, delta, regime_id,
                proxy_delta=None, proxy_nu=1.0):
    """
    Run BT baseline, old proxy method, and direct-H2 method at a regime.

    Parameters
    ----------
    R_factor, S_factor : truncated Gramian factors (R, S).
    r : ROM order.
    kk : truncation rank (for BT).
    kappa, delta : direct-H2 stability penalty parameters.
    proxy_delta, proxy_nu : old-method stability penalty parameters.
    regime_id : short identifier for plot filenames.
    """
    print(f"\n{'=' * 90}")
    print(f"REGIME {regime_id}: {label}")
    print('=' * 90)

    n = A.shape[0]
    D_full = np.zeros((C.shape[0], B.shape[1]))
    print(f"  n = {n}, m = {B.shape[1]}, p = {C.shape[0]}, "
          f"kc = {R_factor.shape[1]}, ko = {S_factor.shape[1]}, r = {r}")

    # --- Cache FOM TF for efficiency (used for both methods) ---
    G_cache = compute_fom_tf(A, B, C, D_full, TF_FREQS)

    # ----- 1. Standard BT baseline -----
    A_r_BT, B_r_BT, C_r_BT, _, _ = build_rom_from_adi(
        A, B, C, D_full, R_factor, S_factor, r,
    )
    eig_BT = np.linalg.eigvals(A_r_BT)
    margin_BT = float(-max(eig_BT.real))
    err_BT, _ = transfer_function_error(
        A, B, C, D_full, A_r_BT, B_r_BT, C_r_BT, D_full, TF_FREQS, G_cache,
    )
    peak_BT = float(np.max(err_BT))
    h2_BT, _, _ = compute_h2_relative(A, B, C, A_r_BT, B_r_BT, C_r_BT,
                                        TF_FREQS, G_cache)
    print(f"\n  BT baseline:")
    print(f"    margin = {margin_BT:.4f}, peak TF = {peak_BT:.4e}, "
          f"H2 rel err² = {h2_BT:.4e}")

    # ----- 2. Old proxy method -----
    if proxy_delta is None:
        proxy_delta = delta
    X0_proxy, Y0_proxy = bt_warm_start(R_factor, S_factor, r)
    try:
        res_proxy = optimize_XY_stability(
            R_factor, S_factor, A, B, C,
            X0_proxy.copy(), Y0_proxy.copy(),
            mu=1.0, nu=proxy_nu, delta=proxy_delta, maxiter=500,
        )
        A_r_P = res_proxy['A_r']
        B_r_P = res_proxy['B_r']
        C_r_P = res_proxy['C_r']
        eig_P = np.linalg.eigvals(A_r_P)
        margin_P = float(-max(eig_P.real))
        err_P, _ = transfer_function_error(
            A, B, C, D_full, A_r_P, B_r_P, C_r_P, D_full, TF_FREQS, G_cache,
        )
        peak_P = float(np.max(err_P))
        h2_P, _, _ = compute_h2_relative(A, B, C, A_r_P, B_r_P, C_r_P,
                                           TF_FREQS, G_cache)
        print(f"\n  Old proxy method (nu={proxy_nu}, delta={proxy_delta}):")
        print(f"    margin = {margin_P:.4f}, peak TF = {peak_P:.4e}, "
              f"H2 rel err² = {h2_P:.4e}")
        print(f"    ratio vs BT: margin {margin_P/margin_BT:.3f}x, "
              f"peak TF {peak_P/peak_BT:.3f}x, H2 {h2_P/h2_BT:.3f}x")
        proxy_res = {
            'A_r': A_r_P, 'margin': margin_P, 'peak_tf': peak_P,
            'h2_rel': h2_P, 'tf_curve': err_P, 'nfev': res_proxy['nfev'],
            'stable': bool(all(eig_P.real < 0)),
        }
    except Exception as e:
        print(f"\n  Old proxy method FAILED: {e}")
        proxy_res = None

    # ----- 3. Direct-H2 method -----
    res_direct = optimize_direct_h2(
        A, B, C, R_factor, S_factor, r, TF_FREQS,
        kappa=kappa, delta=delta, maxiter=500,
    )
    A_r_D, B_r_D, C_r_D = res_direct['A_r'], res_direct['B_r'], res_direct['C_r']
    margin_D = res_direct['margin']
    err_D, _ = transfer_function_error(
        A, B, C, D_full, A_r_D, B_r_D, C_r_D, D_full, TF_FREQS, G_cache,
    )
    peak_D = float(np.max(err_D))
    h2_D, _, _ = compute_h2_relative(A, B, C, A_r_D, B_r_D, C_r_D,
                                       TF_FREQS, G_cache)
    print(f"\n  Direct-H2 method (kappa={kappa}, delta={delta}):")
    print(f"    margin = {margin_D:.4f}, peak TF = {peak_D:.4e}, "
          f"H2 rel err² = {h2_D:.4e}")
    print(f"    ratio vs BT: margin {margin_D/margin_BT:.3f}x, "
          f"peak TF {peak_D/peak_BT:.3f}x, H2 {h2_D/h2_BT:.3f}x")
    print(f"    nfev = {res_direct['nfev']}, "
          f"time = {res_direct['elapsed']:.1f}s, stable = {res_direct['stable']}")

    direct_res = {
        'A_r': A_r_D, 'margin': margin_D, 'peak_tf': peak_D,
        'h2_rel': h2_D, 'tf_curve': err_D, 'nfev': res_direct['nfev'],
        'elapsed': res_direct['elapsed'],
        'stable': res_direct['stable'],
    }

    # ----- 4. Plot TF error curves -----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(TF_FREQS, err_BT, 'k-', linewidth=2, label=f'BT (peak {peak_BT:.3e})')
    if proxy_res is not None:
        ax.loglog(TF_FREQS, proxy_res['tf_curve'], 'C1--',
                   label=f'Old proxy (peak {proxy_res["peak_tf"]:.3e})')
    ax.loglog(TF_FREQS, err_D, 'C0-', linewidth=2,
               label=f'Direct-H2 (peak {peak_D:.3e})')
    ax.set_xlabel(r'$\omega$')
    ax.set_ylabel(r'$\|G(j\omega) - G_r(j\omega)\|_2$')
    ax.set_title(f'Regime {regime_id}: {label}')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(f'notebooks_direct_h2/tf_{regime_id}.png', dpi=110,
                 bbox_inches='tight')
    plt.close(fig)

    return {
        'label': label,
        'BT': {'margin': margin_BT, 'peak_tf': peak_BT,
                'h2_rel': h2_BT, 'stable': True},
        'proxy': proxy_res,
        'direct': direct_res,
        'regime_id': regime_id,
    }


# ---------------------------------------------------------------------------
# Regime set-ups
# ---------------------------------------------------------------------------

def setup_R1_2d_convdiff():
    """Main positive regime: 2D nonsymmetric convdiff, k=10, r=5."""
    A, B, C = build_convdiff_problem(grid_size=30, epsilon=0.005,
                                        c1=2.0, c2=1.0, m=3, p=3)
    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)
    kk, r = 10, 5
    R_f = truncate_factor(adi_P['Z'], k=kk)
    S_f = truncate_factor(adi_Q['Z'], k=kk)
    return dict(A=A, B=B, C=C, R_factor=R_f, S_factor=S_f, r=r, kk=kk,
                 kappa=1.0, delta=2.0,
                 label="2D conv-diff, eps=0.005, c=(2,1), k=10, r=5",
                 regime_id="R1_2d_main",
                 proxy_delta=2.0, proxy_nu=1.0)


def setup_R2_1d_saturated():
    """Saturated 1D regime: 1D nonsymmetric convdiff, k=10, r=5."""
    A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
    kk, r = 10, 5
    R_f = truncate_factor(adi_P['Z'], k=kk)
    S_f = truncate_factor(adi_Q['Z'], k=kk)
    return dict(A=A, B=B, C=C, R_factor=R_f, S_factor=S_f, r=r, kk=kk,
                 kappa=1.0, delta=0.5,
                 label="1D conv-diff saturated, eps=0.005, c=2, k=10, r=5",
                 regime_id="R2_1d_saturated",
                 proxy_delta=2.0, proxy_nu=1.0)


def setup_R3_1d_small_r():
    """Favorable 1D regime: 1D nonsymmetric convdiff, k=3, r=2."""
    A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
    kk, r = 3, 2
    R_f = truncate_factor(adi_P['Z'], k=kk)
    S_f = truncate_factor(adi_Q['Z'], k=kk)
    return dict(A=A, B=B, C=C, R_factor=R_f, S_factor=S_f, r=r, kk=kk,
                 kappa=0.1, delta=0.1,
                 label="1D conv-diff small-r, eps=0.005, c=2, k=3, r=2",
                 regime_id="R3_1d_small_r",
                 proxy_delta=2.0, proxy_nu=1.0)


def setup_R4_fdm1_symmetric():
    """No-op regime: FDM1 symmetric, k=20, r=5."""
    A, B, C = build_fdm1_problem(grid_size=30, m=3, p=3)
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
    kk, r = 20, 5
    R_f = truncate_factor(adi_P['Z'], k=kk)
    S_f = truncate_factor(adi_Q['Z'], k=kk)
    return dict(A=A, B=B, C=C, R_factor=R_f, S_factor=S_f, r=r, kk=kk,
                 kappa=1.0, delta=0.5,
                 label="FDM1 symmetric diffusion, k=20, r=5 (no-op)",
                 regime_id="R4_fdm1_symmetric",
                 proxy_delta=2.0, proxy_nu=1.0)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

all_results = []
setups = [
    setup_R1_2d_convdiff,
    setup_R2_1d_saturated,
    setup_R3_1d_small_r,
    setup_R4_fdm1_symmetric,
]
for setup_fn in setups:
    cfg = setup_fn()
    print(f"\n### Setting up {cfg['regime_id']} ###")
    result = run_regime(**cfg)
    all_results.append(result)


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

print("\n" + "=" * 120)
print("SUMMARY TABLE")
print("=" * 120)

header = (f"{'Regime':>22} {'Method':>12} {'Margin':>10} {'Peak TF':>12} "
           f"{'H2 rel err^2':>14} {'margin/BT':>10} {'peakTF/BT':>10} "
           f"{'H2/BT':>10} {'stable':>7}")
print(header)
print('-' * len(header))

for r in all_results:
    bt = r['BT']
    proxy = r['proxy']
    direct = r['direct']
    rid = r['regime_id'][:22]
    print(f"{rid:>22} {'BT':>12} {bt['margin']:10.4f} "
          f"{bt['peak_tf']:12.4e} {bt['h2_rel']:14.4e} "
          f"{1.0:10.3f} {1.0:10.3f} {1.0:10.3f} {str(bt['stable']):>7}")
    if proxy is not None:
        print(f"{'':>22} {'old proxy':>12} {proxy['margin']:10.4f} "
              f"{proxy['peak_tf']:12.4e} {proxy['h2_rel']:14.4e} "
              f"{proxy['margin']/bt['margin']:10.3f} "
              f"{proxy['peak_tf']/bt['peak_tf']:10.3f} "
              f"{proxy['h2_rel']/bt['h2_rel']:10.3f} "
              f"{str(proxy['stable']):>7}")
    print(f"{'':>22} {'direct-H2':>12} {direct['margin']:10.4f} "
          f"{direct['peak_tf']:12.4e} {direct['h2_rel']:14.4e} "
          f"{direct['margin']/bt['margin']:10.3f} "
          f"{direct['peak_tf']/bt['peak_tf']:10.3f} "
          f"{direct['h2_rel']/bt['h2_rel']:10.3f} "
          f"{str(direct['stable']):>7}")


# ---------------------------------------------------------------------------
# Save results JSON for later inspection
# ---------------------------------------------------------------------------

def serialize(r):
    out = {'label': r['label'], 'regime_id': r['regime_id']}
    for k in ['BT', 'proxy', 'direct']:
        sub = r[k]
        if sub is None:
            out[k] = None
        else:
            out[k] = {
                'margin': float(sub['margin']),
                'peak_tf': float(sub['peak_tf']),
                'h2_rel': float(sub['h2_rel']),
                'stable': bool(sub['stable']),
            }
    return out


with open('notebooks_direct_h2/results.json', 'w') as f:
    json.dump([serialize(r) for r in all_results], f, indent=2)

print("\nSaved: notebooks_direct_h2/results.json")
print("Plots saved: notebooks_direct_h2/tf_R{1-4}_*.png")
print("\nDONE")
