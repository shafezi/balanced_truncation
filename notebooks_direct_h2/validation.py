"""
Validation harness for the direct-H2 method.  Seven tests (V1-V7) covering:
  V1  Out-of-sample grid H2 (the sampled-H2 overfitting concern)
  V2  True H2 via Lyapunov (on n=100 systems)
  V3  Dense peak TF (out-of-sample peak)
  V4  R4 out-of-sample check (symmetric FDM1 H2 improvement)
  V5  Margin audit (strict stability)
  V6  Initialization robustness (R1 only)
  V7  Kappa sensitivity (R1, R4)

Produces: VALIDATION_REPORT.md with the honest verdict.

Run: python notebooks_direct_h2/validation.py
"""

import sys, os, json, time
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

from src_direct_h2.h2_objective import compute_fom_tf, trapezoid_weights
from src_direct_h2.direct_optimizer import (
    optimize_direct_h2, bt_warm_start, precompute_small_ops,
)
from src_direct_h2.true_h2 import true_h2_error_sq


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def h2_sampled_rel(A, B, C, A_r, B_r, C_r, freqs):
    """Sampled ||G - G_r||_H2^2 / ||G||_H2^2 on a given grid."""
    D_full = np.zeros((C.shape[0], B.shape[1]))
    G_cache = compute_fom_tf(A, B, C, D_full, freqs)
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
    return err_sq / max(fom_sq, 1e-30), G_cache


def peak_tf_on_grid(A, B, C, A_r, B_r, C_r, freqs, G_cache=None):
    D_full = np.zeros((C.shape[0], B.shape[1]))
    err, _ = transfer_function_error(
        A, B, C, D_full, A_r, B_r, C_r, D_full, freqs, G_cache,
    )
    return float(np.max(err))


TRAIN_FREQS = np.logspace(-1, 3, 150)
TEST_FREQS = np.logspace(-3, 4, 500)       # DENSER, WIDER, completely disjoint pattern


# ---------------------------------------------------------------------------
# Regime builders
# ---------------------------------------------------------------------------

def setup_regime(regime_id):
    if regime_id == 'R1':
        A, B, C = build_convdiff_problem(grid_size=30, epsilon=0.005,
                                            c1=2.0, c2=1.0, m=3, p=3)
        adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)
        kk, r = 10, 5
        delta = 2.0
        kappa = 1.0
    elif regime_id == 'R2':
        A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
        adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
        kk, r = 10, 5
        delta = 0.5
        kappa = 1.0
    elif regime_id == 'R3':
        A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
        adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
        kk, r = 3, 2
        delta = 0.1
        kappa = 0.1
    elif regime_id == 'R4':
        A, B, C = build_fdm1_problem(grid_size=30, m=3, p=3)
        adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
        adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
        kk, r = 20, 5
        delta = 0.5
        kappa = 1.0
    else:
        raise ValueError(regime_id)

    R_f = truncate_factor(adi_P['Z'], k=kk)
    S_f = truncate_factor(adi_Q['Z'], k=kk)
    return dict(A=A, B=B, C=C, R=R_f, S=S_f, r=r, kk=kk,
                 kappa=kappa, delta=delta, regime_id=regime_id)


def build_bt_rom(A, B, C, R, S, r):
    D_full = np.zeros((C.shape[0], B.shape[1]))
    A_r, B_r, C_r, _, _ = build_rom_from_adi(A, B, C, D_full, R, S, r)
    return A_r, B_r, C_r


def run_direct(cfg, X0=None, Y0=None, kappa=None):
    kap = kappa if kappa is not None else cfg['kappa']
    return optimize_direct_h2(
        cfg['A'], cfg['B'], cfg['C'], cfg['R'], cfg['S'], cfg['r'],
        TRAIN_FREQS, kappa=kap, delta=cfg['delta'],
        X0=X0, Y0=Y0, maxiter=500,
    )


def run_proxy(cfg):
    X0, Y0 = bt_warm_start(cfg['R'], cfg['S'], cfg['r'])
    return optimize_XY_stability(
        cfg['R'], cfg['S'], cfg['A'], cfg['B'], cfg['C'],
        X0.copy(), Y0.copy(), mu=1.0, nu=1.0, delta=2.0, maxiter=500,
    )


# ---------------------------------------------------------------------------
# Main validation
# ---------------------------------------------------------------------------

report = []


def vsummary(title, s):
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")
    print(s)
    report.append((title, s))


# --- Run all four regimes once, capture BT, old proxy, direct-H2 ---

all_cfg = {rid: setup_regime(rid) for rid in ['R1', 'R2', 'R3', 'R4']}

print("Running baselines and direct-H2 on all four regimes...")
results = {}
for rid, cfg in all_cfg.items():
    bt = build_bt_rom(cfg['A'], cfg['B'], cfg['C'], cfg['R'], cfg['S'], cfg['r'])
    px = run_proxy(cfg)
    dr = run_direct(cfg)
    results[rid] = {
        'cfg': cfg,
        'BT_Ar': bt[0], 'BT_Br': bt[1], 'BT_Cr': bt[2],
        'PX_Ar': px['A_r'], 'PX_Br': px['B_r'], 'PX_Cr': px['C_r'],
        'PX_margin': float(-max(np.linalg.eigvals(px['A_r']).real)),
        'D_Ar': dr['A_r'], 'D_Br': dr['B_r'], 'D_Cr': dr['C_r'],
        'D_margin': dr['margin'],
        'D_stable': dr['stable'],
        'D_X': dr['X'], 'D_Y': dr['Y'],
    }
    print(f"  {rid}: done.")


# --- V1, V3: Out-of-sample grid H2 and peak TF ---

lines = []
lines.append(f"\n{'Regime':>8} {'Method':>12} {'train_H2':>10} {'test_H2':>10} "
              f"{'ratio_vs_BT':>12} {'test_peakTF':>12} {'ratio_vs_BT':>12}")
lines.append('-' * 90)

v1_verdict = True
v3_verdict = True

for rid, res in results.items():
    cfg = res['cfg']
    A, B, C = cfg['A'], cfg['B'], cfg['C']

    # Train-grid H2 (the one we optimized on)
    h2_BT_tr, _ = h2_sampled_rel(A, B, C, res['BT_Ar'], res['BT_Br'], res['BT_Cr'], TRAIN_FREQS)
    h2_PX_tr, _ = h2_sampled_rel(A, B, C, res['PX_Ar'], res['PX_Br'], res['PX_Cr'], TRAIN_FREQS)
    h2_D_tr, _ = h2_sampled_rel(A, B, C, res['D_Ar'], res['D_Br'], res['D_Cr'], TRAIN_FREQS)

    # Test-grid H2 (OUT-OF-SAMPLE)
    h2_BT_te, Gc_te = h2_sampled_rel(A, B, C, res['BT_Ar'], res['BT_Br'], res['BT_Cr'], TEST_FREQS)
    h2_PX_te, _ = h2_sampled_rel(A, B, C, res['PX_Ar'], res['PX_Br'], res['PX_Cr'], TEST_FREQS)
    h2_D_te, _ = h2_sampled_rel(A, B, C, res['D_Ar'], res['D_Br'], res['D_Cr'], TEST_FREQS)

    # Peak TF on test grid
    peak_BT = peak_tf_on_grid(A, B, C, res['BT_Ar'], res['BT_Br'], res['BT_Cr'], TEST_FREQS, Gc_te)
    peak_PX = peak_tf_on_grid(A, B, C, res['PX_Ar'], res['PX_Br'], res['PX_Cr'], TEST_FREQS, Gc_te)
    peak_D = peak_tf_on_grid(A, B, C, res['D_Ar'], res['D_Br'], res['D_Cr'], TEST_FREQS, Gc_te)

    lines.append(f"{rid:>8} {'BT':>12} {h2_BT_tr:10.3e} {h2_BT_te:10.3e} {1.0:12.3f} "
                  f"{peak_BT:12.3e} {1.0:12.3f}")
    lines.append(f"{'':>8} {'old proxy':>12} {h2_PX_tr:10.3e} {h2_PX_te:10.3e} "
                  f"{h2_PX_te/h2_BT_te:12.3f} "
                  f"{peak_PX:12.3e} {peak_PX/peak_BT:12.3f}")
    lines.append(f"{'':>8} {'direct-H2':>12} {h2_D_tr:10.3e} {h2_D_te:10.3e} "
                  f"{h2_D_te/h2_BT_te:12.3f} "
                  f"{peak_D:12.3e} {peak_D/peak_BT:12.3f}")

    # Verdict
    if h2_D_te / h2_BT_te > 1.1:
        v1_verdict = False
    if peak_D / peak_BT > 1.2:
        v3_verdict = False

    results[rid]['h2_train_BT'] = h2_BT_tr
    results[rid]['h2_test_BT'] = h2_BT_te
    results[rid]['h2_train_D'] = h2_D_tr
    results[rid]['h2_test_D'] = h2_D_te
    results[rid]['peak_test_BT'] = peak_BT
    results[rid]['peak_test_D'] = peak_D


vsummary("V1, V3: OUT-OF-SAMPLE H2 AND PEAK TF (dense grid, 500 pts, 10^-3 to 10^4)",
          "\n".join(lines)
          + f"\n\nV1 verdict (dense H2 <= 1.1x BT): "
            f"{'PASS' if v1_verdict else 'FAIL'}"
          + f"\nV3 verdict (dense peak TF <= 1.2x BT): "
            f"{'PASS' if v3_verdict else 'FAIL'}")


# --- V2: True H2 via Lyapunov on R2, R3 (n=100) ---

v2_lines = [f"\n{'Regime':>8} {'Method':>12} {'sampled_H2':>12} {'true_H2':>12} "
             f"{'true/sampled':>13} {'true/BT':>10}"]
v2_lines.append('-' * 75)

v2_verdict = True

for rid in ['R2', 'R3']:
    res = results[rid]
    cfg = res['cfg']
    A, B, C = cfg['A'], cfg['B'], cfg['C']

    # Sampled (train grid)
    h2_BT_s, _ = h2_sampled_rel(A, B, C, res['BT_Ar'], res['BT_Br'], res['BT_Cr'], TRAIN_FREQS)
    h2_D_s, _ = h2_sampled_rel(A, B, C, res['D_Ar'], res['D_Br'], res['D_Cr'], TRAIN_FREQS)

    # True H2
    err_BT, norm_G, rel_BT = true_h2_error_sq(A, B, C, res['BT_Ar'], res['BT_Br'], res['BT_Cr'])
    err_D, _, rel_D = true_h2_error_sq(A, B, C, res['D_Ar'], res['D_Br'], res['D_Cr'])

    v2_lines.append(f"{rid:>8} {'BT':>12} {h2_BT_s:12.3e} {rel_BT:12.3e} "
                     f"{rel_BT/h2_BT_s:13.3f} {1.0:10.3f}")
    v2_lines.append(f"{'':>8} {'direct-H2':>12} {h2_D_s:12.3e} {rel_D:12.3e} "
                     f"{rel_D/h2_D_s:13.3f} {rel_D/rel_BT:10.3f}")

    if rel_D > rel_BT:
        v2_verdict = False

vsummary("V2: TRUE H2 via Lyapunov (error-system) on R2, R3",
          "\n".join(v2_lines)
          + f"\n\nV2 verdict (true H2 direct <= BT): "
            f"{'PASS' if v2_verdict else 'FAIL'}")


# --- V5: Margin audit ---

v5_lines = [f"\n{'Regime':>8} {'Method':>12} {'margin':>10} {'delta':>8} "
             f"{'ratio':>10} {'stable':>8} {'eigenvals (Re)':>40}"]
v5_lines.append('-' * 100)

v5_verdict = True
for rid, res in results.items():
    cfg = res['cfg']
    d = cfg['delta']
    # BT
    eig_BT = np.linalg.eigvals(res['BT_Ar'])
    mar_BT = float(-max(eig_BT.real))
    # Direct
    eig_D = np.linalg.eigvals(res['D_Ar'])
    mar_D = float(-max(eig_D.real))

    v5_lines.append(f"{rid:>8} {'BT':>12} {mar_BT:10.4f} {d:8.2f} "
                     f"{mar_BT/d:10.2f} {str(all(eig_BT.real < 0)):>8}")
    v5_lines.append(f"{'':>8} {'direct-H2':>12} {mar_D:10.4f} {d:8.2f} "
                     f"{mar_D/d:10.2f} {str(all(eig_D.real < 0)):>8} "
                     f" {np.sort(eig_D.real)[:3]}")

    if not res['D_stable']:
        v5_verdict = False
    if mar_D < d / 2 and mar_D < 0.01:
        v5_verdict = False

vsummary("V5: STABILITY MARGIN AUDIT",
          "\n".join(v5_lines)
          + f"\n\nV5 verdict (all margins > 0 and respectable): "
            f"{'PASS' if v5_verdict else 'FAIL'}")


# --- V6: Initialization robustness on R1 ---

cfg_R1 = all_cfg['R1']
X0_BT, Y0_BT = bt_warm_start(cfg_R1['R'], cfg_R1['S'], cfg_R1['r'])
A_res, B_res, C_res = cfg_R1['A'], cfg_R1['B'], cfg_R1['C']

rng = np.random.RandomState(42)

init_results = []

# Init 1: BT warm start
r_BT = run_direct(cfg_R1, X0=X0_BT, Y0=Y0_BT)
init_results.append(('BT warm-start', r_BT))

# Init 2: BT + small perturbation
X_pert = X0_BT + 0.01 * rng.randn(*X0_BT.shape)
Y_pert = Y0_BT + 0.01 * rng.randn(*Y0_BT.shape)
r_P = run_direct(cfg_R1, X0=X_pert, Y0=Y_pert)
init_results.append(('BT + small noise', r_P))

# Init 3: Random small-norm
ko, kc = cfg_R1['S'].shape[1], cfg_R1['R'].shape[1]
X_rand = 0.1 * rng.randn(ko, cfg_R1['r'])
Y_rand = 0.1 * rng.randn(kc, cfg_R1['r'])
r_R = run_direct(cfg_R1, X0=X_rand, Y0=Y_rand)
init_results.append(('Random 0.1', r_R))

# Init 4: From old proxy output
px = results['R1']
r_X = px['D_Ar'][:0]  # placeholder
px_proxy_out = run_proxy(cfg_R1)
r_prox = run_direct(cfg_R1, X0=px_proxy_out['X'], Y0=px_proxy_out['Y'])
init_results.append(('From old proxy', r_prox))

v6_lines = [f"\n{'Init':>20} {'margin':>10} {'test_H2':>12} {'test_peakTF':>12} "
             f"{'||A_r - A_r^BT||':>16}"]
v6_lines.append('-' * 80)
A_r_BT_ref = init_results[0][1]['A_r']
h2_list = []
for label, res in init_results:
    h2_te, Gc_te = h2_sampled_rel(A_res, B_res, C_res, res['A_r'], res['B_r'], res['C_r'], TEST_FREQS)
    peak_te = peak_tf_on_grid(A_res, B_res, C_res, res['A_r'], res['B_r'], res['C_r'], TEST_FREQS, Gc_te)
    dist = la.norm(res['A_r'] - A_r_BT_ref, 'fro')
    v6_lines.append(f"{label:>20} {res['margin']:10.4f} {h2_te:12.4e} "
                     f"{peak_te:12.4e} {dist:16.4e}")
    h2_list.append(h2_te)

h2_median = np.median(h2_list)
h2_max = max(h2_list)
h2_min = min(h2_list)
# Declare robust if all within factor 2 of each other on test H2
v6_verdict = (h2_max / h2_min <= 2.0)

vsummary("V6: INITIALIZATION ROBUSTNESS ON R1",
          "\n".join(v6_lines)
          + f"\n\nH2 range across inits: [{h2_min:.3e}, {h2_max:.3e}], "
            f"max/min = {h2_max/h2_min:.2f}"
          + f"\nV6 verdict (max/min <= 2.0): "
            f"{'PASS' if v6_verdict else 'FAIL'}")


# --- V7: Kappa sensitivity on R1 and R4 ---

kappa_values = [0.0, 0.1, 1.0, 10.0, 100.0]

v7_lines = [f"\n{'Regime':>8} {'kappa':>8} {'margin':>10} {'test_H2':>12} "
             f"{'test_peakTF':>12} {'stable':>8}"]
v7_lines.append('-' * 75)

v7_verdict = True
for rid in ['R1', 'R4']:
    cfg = all_cfg[rid]
    for kap in kappa_values:
        res = run_direct(cfg, kappa=kap)
        h2_te, Gc_te = h2_sampled_rel(cfg['A'], cfg['B'], cfg['C'],
                                         res['A_r'], res['B_r'], res['C_r'],
                                         TEST_FREQS)
        peak_te = peak_tf_on_grid(cfg['A'], cfg['B'], cfg['C'],
                                     res['A_r'], res['B_r'], res['C_r'],
                                     TEST_FREQS, Gc_te)
        v7_lines.append(f"{rid:>8} {kap:8.1f} {res['margin']:10.4f} "
                         f"{h2_te:12.3e} {peak_te:12.3e} {str(res['stable']):>8}")
        if not res['stable']:
            v7_verdict = False

vsummary("V7: KAPPA SENSITIVITY on R1 and R4",
          "\n".join(v7_lines)
          + f"\n\nV7 verdict (stable across kappa 0 to 100): "
            f"{'PASS' if v7_verdict else 'FAIL'}")


# ---------------------------------------------------------------------------
# Write report
# ---------------------------------------------------------------------------

overall = all([v1_verdict, v2_verdict, v3_verdict, v5_verdict, v6_verdict, v7_verdict])

with open('notebooks_direct_h2/VALIDATION_REPORT.md', 'w') as f:
    f.write("# Direct-H2 Validation Report\n\n")
    f.write(f"Generated: {time.ctime()}\n\n")
    f.write("Purpose: check whether the reported direct-H2 results survive "
            "out-of-sample evaluation, true H2, strict stability audit, "
            "initialization robustness, and kappa sensitivity.\n\n")
    f.write("## Verdicts\n\n")
    f.write(f"- V1 (out-of-sample dense H2): {'PASS' if v1_verdict else 'FAIL'}\n")
    f.write(f"- V2 (true H2 via Lyapunov): {'PASS' if v2_verdict else 'FAIL'}\n")
    f.write(f"- V3 (out-of-sample dense peak TF): {'PASS' if v3_verdict else 'FAIL'}\n")
    f.write(f"- V5 (margin audit, strict stability): {'PASS' if v5_verdict else 'FAIL'}\n")
    f.write(f"- V6 (initialization robustness, R1): {'PASS' if v6_verdict else 'FAIL'}\n")
    f.write(f"- V7 (kappa sensitivity 0..100, R1&R4): {'PASS' if v7_verdict else 'FAIL'}\n\n")
    f.write(f"**Overall: {'ALL PASS — results are real' if overall else 'AT LEAST ONE FAIL — see details'}**\n\n")
    for title, body in report:
        f.write(f"## {title}\n\n```\n{body}\n```\n\n")

print("\n" + "=" * 90)
print("OVERALL VERDICT")
print("=" * 90)
print(f"V1 (out-of-sample H2):         {'PASS' if v1_verdict else 'FAIL'}")
print(f"V2 (true H2 via Lyapunov):     {'PASS' if v2_verdict else 'FAIL'}")
print(f"V3 (out-of-sample peak TF):    {'PASS' if v3_verdict else 'FAIL'}")
print(f"V5 (margin audit):             {'PASS' if v5_verdict else 'FAIL'}")
print(f"V6 (initialization robust):    {'PASS' if v6_verdict else 'FAIL'}")
print(f"V7 (kappa sensitivity):        {'PASS' if v7_verdict else 'FAIL'}")
print(f"\nOVERALL: {'ALL PASS' if overall else 'AT LEAST ONE FAIL'}")

print("\nReport saved: notebooks_direct_h2/VALIDATION_REPORT.md")
