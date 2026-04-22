"""
Parametric ROM Milestone 0: does the small-space framework extend to
parameter-dependent systems under warm-started chaining?

Setup:
  - 1D convection-diffusion, epsilon varies, c fixed.
  - Fixed global factor space (R, S) built from stacked per-parameter Gramians.
  - Small-space optimization at each epsilon_i, warm-started from previous epsilon.

Methods compared:
  1. Point-wise BT             (independent BT at each epsilon, no coupling)
  2. Global BT                 (one basis from global R, S, applied everywhere)
  3. Small-space chain FORWARD (eps_1 -> eps_N)
  4. Small-space chain BACKWARD (eps_N -> eps_1)

Diagnostics:
  - TF error and stability margin vs epsilon for all methods
  - Smoothness: ||X_i - X_{i-1}|| and ||A_r(eps_i) - A_r(eps_{i-1})|| vs FOM step
  - Forward/backward consistency: ||X_fwd - X_bwd||, ||A_r_fwd - A_r_bwd||

Run: python notebooks/experiment_parametric_milestone0.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg as la

from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom, build_rom_from_adi, transfer_function_error

from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.stability_experiment import optimize_XY_stability
from src_small.balance_diagnostics import compute_balance_diagnostics


freqs = np.logspace(-1, 3, 150)


# ---------------------------------------------------------------------------
# Setup: parameter grid, fixed B, C
# ---------------------------------------------------------------------------

grid_size = 100
c = 2.0
r_p = 5
r = r_p  # first-order ROM order
N_train = 8
eps_values = np.logspace(np.log10(0.001), np.log10(0.05), N_train)

print(f"Parametric sweep: {N_train} eps values in "
      f"[{eps_values[0]:.4f}, {eps_values[-1]:.4f}]")
print(f"Grid size n={grid_size}, c={c}, r={r}\n")

# Build systems at each eps
A_list = []
for eps in eps_values:
    A_eps, B_ref, C_ref, _ = build_convdiff_1d_problem(
        grid_size=grid_size, epsilon=eps, c=c,
    )
    A_list.append(A_eps)

# B, C are the same across all eps (fixed localized Gaussians)
B = B_ref
C = C_ref
D_full = np.zeros((C.shape[0], B.shape[1]))
n = A_list[0].shape[0]
print(f"n = {n}, B shape = {B.shape}, C shape = {C.shape}\n")


# ---------------------------------------------------------------------------
# Step 1: Per-parameter Gramian factors via LR-ADI
# ---------------------------------------------------------------------------

print("Computing per-parameter Gramian factors via LR-ADI...")
Z_P_list = []
Z_Q_list = []
for i, eps in enumerate(eps_values):
    A_eps = A_list[i]
    adi_P = run_strategy('W-shift', A_eps, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A_eps.T.tocsc(), C.T, tau=1e-10, jmax=250)
    Z_P_list.append(adi_P['Z'])
    Z_Q_list.append(adi_Q['Z'])
    print(f"  eps={eps:.4f}: rank_P={adi_P['rank_Z']}, rank_Q={adi_Q['rank_Z']}")


# ---------------------------------------------------------------------------
# Step 2: Build global factor space via stacked SVD
# ---------------------------------------------------------------------------

print("\nBuilding global factor space...")

# Truncate each per-parameter factor to keep memory manageable
k_per_param = 20
Z_P_trunc = [truncate_factor(Z, k=k_per_param) for Z in Z_P_list]
Z_Q_trunc = [truncate_factor(Z, k=k_per_param) for Z in Z_Q_list]

# Stack all
R_stack = np.hstack(Z_P_trunc)
S_stack = np.hstack(Z_Q_trunc)
print(f"  Stacked R shape: {R_stack.shape}")
print(f"  Stacked S shape: {S_stack.shape}")

# SVD truncate for global basis
U_R, sig_R, _ = np.linalg.svd(R_stack, full_matrices=False)
rel_tol = 1e-10
mask_R = sig_R > sig_R[0] * rel_tol
K_R = min(int(np.sum(mask_R)), 50)   # cap at 50
R_global = U_R[:, :K_R] * sig_R[:K_R]

U_S, sig_S, _ = np.linalg.svd(S_stack, full_matrices=False)
mask_S = sig_S > sig_S[0] * rel_tol
K_S = min(int(np.sum(mask_S)), 50)
S_global = U_S[:, :K_S] * sig_S[:K_S]

# Use the minimum rank as the common K
K = min(K_R, K_S)
R_global = R_global[:, :K]
S_global = S_global[:, :K]
print(f"  Global factor rank K = {K}\n")


# ---------------------------------------------------------------------------
# Step 3: Point-wise BT baseline
# ---------------------------------------------------------------------------

print("Computing point-wise BT baselines...")
pwBT_results = []
G_cache_list = []
for i, eps in enumerate(eps_values):
    A_eps = A_list[i]
    Z_P_t = truncate_factor(Z_P_list[i], k=k_per_param)
    Z_Q_t = truncate_factor(Z_Q_list[i], k=k_per_param)
    A_r, B_r, C_r, D_r, hsv = build_rom_from_adi(
        A_eps, B, C, D_full, Z_P_t, Z_Q_t, r,
    )
    eig = np.linalg.eigvals(A_r)
    margin = float(-max(eig.real))
    err, G_cache = transfer_function_error(
        A_eps, B, C, D_full, A_r, B_r, C_r, D_full, freqs,
    )
    pwBT_results.append({
        'A_r': A_r, 'B_r': B_r, 'C_r': C_r,
        'margin': margin, 'peak_tf': float(np.max(err)),
        'tf_curve': err, 'stable': bool(all(eig.real < 0)),
    })
    G_cache_list.append(G_cache)
    print(f"  eps={eps:.4f}: margin={margin:.4f}, peak TF={np.max(err):.3e}")


# ---------------------------------------------------------------------------
# Step 4: Global BT baseline
# ---------------------------------------------------------------------------

print("\nComputing global BT baseline...")
H_global = S_global.T @ R_global
U_H, sig_H, VT_H = np.linalg.svd(H_global, full_matrices=False)
sig_isq = 1.0 / np.sqrt(sig_H[:r])
U_glob = R_global @ (VT_H[:r, :].T * sig_isq)
W_glob = S_global @ (U_H[:, :r] * sig_isq)

globalBT_results = []
for i, eps in enumerate(eps_values):
    A_eps = A_list[i]
    A_r = W_glob.T @ (A_eps @ U_glob)
    B_r = W_glob.T @ B
    C_r = C @ U_glob
    eig = np.linalg.eigvals(A_r)
    margin = float(-max(eig.real))
    err, _ = transfer_function_error(
        A_eps, B, C, D_full, A_r, B_r, C_r, D_full,
        freqs, G_cache_list[i],
    )
    globalBT_results.append({
        'A_r': A_r, 'margin': margin, 'peak_tf': float(np.max(err)),
        'tf_curve': err, 'stable': bool(all(eig.real < 0)),
    })
    print(f"  eps={eps:.4f}: margin={margin:.4f}, peak TF={np.max(err):.3e}")


# ---------------------------------------------------------------------------
# Step 5: Small-space chain (forward)
# ---------------------------------------------------------------------------

# Initial (X_0, Y_0) from SVD of H_global (global BT warm start)
Y0_shared = VT_H[:r, :].T * sig_isq
X0_shared = U_H[:, :r] * sig_isq

mu_bal, nu_stab, delta = 1.0, 1.0, 2.0

def run_chain(eps_order, A_order, label):
    print(f"\nRunning small-space chain {label} "
          f"(eps order: {eps_order[0]:.4f} -> {eps_order[-1]:.4f})...")
    results = [None] * len(eps_order)
    X_prev, Y_prev = X0_shared.copy(), Y0_shared.copy()
    for step, (i_orig, eps) in enumerate(zip(
        [list(eps_values).index(e) for e in eps_order], eps_order
    )):
        A_eps = A_list[i_orig]
        res = optimize_XY_stability(
            R_global, S_global, A_eps, B, C,
            X_prev.copy(), Y_prev.copy(),
            mu=mu_bal, nu=nu_stab, delta=delta, maxiter=500,
        )
        U_opt = R_global @ res['Y']
        W_opt = S_global @ res['X']
        A_r = W_opt.T @ (A_eps @ U_opt)
        B_r = W_opt.T @ B
        C_r = C @ U_opt
        eig = np.linalg.eigvals(A_r)
        margin = float(-max(eig.real))
        err, _ = transfer_function_error(
            A_eps, B, C, D_full, A_r, B_r, C_r, D_full,
            freqs, G_cache_list[i_orig],
        )
        results[i_orig] = {
            'X': res['X'].copy(), 'Y': res['Y'].copy(),
            'U': U_opt, 'W': W_opt,
            'A_r': A_r, 'margin': margin,
            'peak_tf': float(np.max(err)), 'tf_curve': err,
            'stable': bool(all(eig.real < 0)),
            'nfev': res['nfev'],
        }
        print(f"  step {step}: eps={eps:.4f}, margin={margin:.4f}, "
              f"peak TF={np.max(err):.3e}, nfev={res['nfev']}")
        X_prev, Y_prev = res['X'].copy(), res['Y'].copy()
    return results


fwd_results = run_chain(eps_values, A_list, "FORWARD")
bwd_results = run_chain(eps_values[::-1], A_list[::-1], "BACKWARD")


# ---------------------------------------------------------------------------
# Step 6: Smoothness diagnostics for FORWARD chain
# ---------------------------------------------------------------------------

print("\n" + "=" * 90)
print("SMOOTHNESS DIAGNOSTICS (forward chain)")
print("=" * 90)

print(f"\n{'i':>3} {'eps':>8} {'rho_FOM':>12} {'rho_step':>12} "
      f"{'rho_Ar':>12} {'ratio_step':>12} {'ratio_Ar':>12}")
print('-' * 80)

smooth = []
for i in range(1, N_train):
    # FOM step
    rho_fom = (la.norm(A_list[i].toarray() - A_list[i - 1].toarray(), 'fro')
               / la.norm(A_list[i - 1].toarray(), 'fro'))

    # Small coord step
    dX = fwd_results[i]['X'] - fwd_results[i - 1]['X']
    dY = fwd_results[i]['Y'] - fwd_results[i - 1]['Y']
    norm_prev = np.sqrt(la.norm(fwd_results[i - 1]['X']) ** 2
                         + la.norm(fwd_results[i - 1]['Y']) ** 2)
    rho_step = (np.sqrt(la.norm(dX) ** 2 + la.norm(dY) ** 2) / norm_prev)

    # A_r step
    rho_Ar = (la.norm(fwd_results[i]['A_r'] - fwd_results[i - 1]['A_r'], 'fro')
              / la.norm(fwd_results[i - 1]['A_r'], 'fro'))

    ratio_step = rho_step / rho_fom
    ratio_Ar = rho_Ar / rho_fom

    smooth.append({
        'i': i, 'eps': eps_values[i],
        'rho_FOM': rho_fom, 'rho_step': rho_step, 'rho_Ar': rho_Ar,
        'ratio_step': ratio_step, 'ratio_Ar': ratio_Ar,
    })
    print(f"{i:>3} {eps_values[i]:8.4f} {rho_fom:12.3e} {rho_step:12.3e} "
          f"{rho_Ar:12.3e} {ratio_step:12.2f} {ratio_Ar:12.2f}")


# ---------------------------------------------------------------------------
# Step 7: Forward/backward consistency
# ---------------------------------------------------------------------------

print("\n" + "=" * 90)
print("FORWARD/BACKWARD CONSISTENCY")
print("=" * 90)

print(f"\n{'i':>3} {'eps':>8} {'||dX||':>12} {'||dY||':>12} "
      f"{'||A_r fwd||':>13} {'||dA_r||/||A_r||':>16} "
      f"{'margin_f':>10} {'margin_b':>10}")
print('-' * 105)

consistency = []
for i in range(N_train):
    dX = fwd_results[i]['X'] - bwd_results[i]['X']
    dY = fwd_results[i]['Y'] - bwd_results[i]['Y']
    dAr = fwd_results[i]['A_r'] - bwd_results[i]['A_r']
    Ar_norm = la.norm(fwd_results[i]['A_r'], 'fro')
    dAr_rel = la.norm(dAr, 'fro') / Ar_norm

    consistency.append({
        'i': i, 'eps': eps_values[i],
        'dX_abs': float(la.norm(dX)),
        'dY_abs': float(la.norm(dY)),
        'Ar_norm': float(Ar_norm),
        'dAr_rel': float(dAr_rel),
        'margin_fwd': fwd_results[i]['margin'],
        'margin_bwd': bwd_results[i]['margin'],
    })
    print(f"{i:>3} {eps_values[i]:8.4f} {la.norm(dX):12.3e} {la.norm(dY):12.3e} "
          f"{Ar_norm:13.4e} {dAr_rel:16.3e} "
          f"{fwd_results[i]['margin']:10.4f} {bwd_results[i]['margin']:10.4f}")


# ---------------------------------------------------------------------------
# Step 8: Stability margin table
# ---------------------------------------------------------------------------

print("\n" + "=" * 90)
print("STABILITY MARGIN TABLE")
print("=" * 90)

print(f"\n{'eps':>8} {'pwBT':>10} {'globBT':>10} {'chainFWD':>10} "
      f"{'chainBWD':>10} {'allStable?':>12}")
print('-' * 70)
for i, eps in enumerate(eps_values):
    all_stable = (pwBT_results[i]['stable']
                   and globalBT_results[i]['stable']
                   and fwd_results[i]['stable']
                   and bwd_results[i]['stable'])
    print(f"{eps:8.4f} {pwBT_results[i]['margin']:10.4f} "
          f"{globalBT_results[i]['margin']:10.4f} "
          f"{fwd_results[i]['margin']:10.4f} "
          f"{bwd_results[i]['margin']:10.4f} "
          f"{str(all_stable):>12}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

# Plot 1: TF error vs eps
fig, ax = plt.subplots(figsize=(9, 5))
ax.loglog(eps_values, [r['peak_tf'] for r in pwBT_results], 'o-',
           label='Point-wise BT', markersize=8)
ax.loglog(eps_values, [r['peak_tf'] for r in globalBT_results], 's-',
           label='Global BT', markersize=8)
ax.loglog(eps_values, [r['peak_tf'] for r in fwd_results], '^-',
           label='Small-space chain FWD', markersize=7)
ax.loglog(eps_values, [r['peak_tf'] for r in bwd_results], 'v--',
           label='Small-space chain BWD', markersize=7, alpha=0.8)
ax.set_xlabel(r'$\epsilon$')
ax.set_ylabel('Peak TF error')
ax.set_title('Parametric TF error across methods')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('notebooks/parametric_tf_error.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("\nSaved: notebooks/parametric_tf_error.png")


# Plot 2: smoothness metrics
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.loglog([s['rho_FOM'] for s in smooth], [s['rho_step'] for s in smooth],
            'o-', markersize=8, label='rho_step (small coords)')
ax1.loglog([s['rho_FOM'] for s in smooth], [s['rho_Ar'] for s in smooth],
            's-', markersize=8, label='rho_Ar (reduced op)')
lims = [min(s['rho_FOM'] for s in smooth) * 0.5,
         max(s['rho_FOM'] for s in smooth) * 2]
ax1.plot(lims, lims, 'k--', alpha=0.5, label='y=x')
ax1.plot(lims, [3 * l for l in lims], 'r:', alpha=0.5, label='y=3x')
ax1.set_xlabel('rho_FOM (relative FOM step)')
ax1.set_ylabel('rho_step / rho_Ar')
ax1.set_title('Smoothness: small-space steps vs FOM steps')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3, which='both')

ax2.plot(range(1, N_train), [s['ratio_step'] for s in smooth], 'o-',
          label='ratio_step')
ax2.plot(range(1, N_train), [s['ratio_Ar'] for s in smooth], 's-',
          label='ratio_Ar')
ax2.axhline(3.0, color='r', linestyle=':', alpha=0.6,
            label='3x threshold')
ax2.set_xlabel('step i')
ax2.set_ylabel('ratio to FOM step')
ax2.set_title('Small-space step size / FOM step size')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('notebooks/parametric_smoothness.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("Saved: notebooks/parametric_smoothness.png")


# Plot 3: forward/backward consistency
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.semilogy(eps_values, [c['dX_abs'] for c in consistency], 'o-',
              label='||X_fwd - X_bwd||_F')
ax1.semilogy(eps_values, [c['dY_abs'] for c in consistency], 's-',
              label='||Y_fwd - Y_bwd||_F')
ax1.set_xlabel(r'$\epsilon$')
ax1.set_ylabel('Absolute difference (log)')
ax1.set_title('Forward/backward small-coord consistency')
ax1.set_xscale('log')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3, which='both')

ax2.semilogy(eps_values, [c['dAr_rel'] for c in consistency], 'o-',
              label='||A_r^fwd - A_r^bwd||_F / ||A_r^fwd||_F')
ax2.set_xlabel(r'$\epsilon$')
ax2.set_ylabel('Relative A_r difference (log)')
ax2.set_title('Forward/backward reduced-operator consistency')
ax2.set_xscale('log')
ax2.axhline(1e-3, color='green', linestyle=':', alpha=0.6,
            label='1e-3 threshold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('notebooks/parametric_fwdbwd.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("Saved: notebooks/parametric_fwdbwd.png")


# ---------------------------------------------------------------------------
# Milestone summary
# ---------------------------------------------------------------------------

print("\n" + "=" * 90)
print("MILESTONE 0 SUMMARY")
print("=" * 90)

# Smoothness: are step ratios bounded?
max_ratio_step = max(s['ratio_step'] for s in smooth)
max_ratio_Ar = max(s['ratio_Ar'] for s in smooth)
smooth_ok = max_ratio_step <= 3.0 and max_ratio_Ar <= 3.0
print(f"\n(a) Smoothness: max ratio_step={max_ratio_step:.2f}, "
      f"max ratio_Ar={max_ratio_Ar:.2f}")
print(f"    Within 3x of FOM step: {'YES' if smooth_ok else 'NO'}")

# Stability: all ROMs stable?
all_stable = all(r['stable'] for r in fwd_results + bwd_results)
print(f"\n(b) All small-space ROMs stable (fwd and bwd): "
      f"{'YES' if all_stable else 'NO'}")

# Forward/backward consistency
max_dAr_rel = max(c['dAr_rel'] for c in consistency)
consistent = max_dAr_rel < 1e-3
print(f"\n(c) Forward/backward consistency: "
      f"max ||dA_r||/||A_r|| = {max_dAr_rel:.3e}")
print(f"    Below 1e-3 (path-independent): "
      f"{'YES' if consistent else 'NO - hysteresis present'}")

# Does small-space improve over global BT in TF?
fwd_better_than_global = sum(
    1 for i in range(N_train)
    if fwd_results[i]['peak_tf'] < globalBT_results[i]['peak_tf']
)
print(f"\n(d) Small-space fwd beats global BT in TF error at "
      f"{fwd_better_than_global}/{N_train} eps values")

# Does small-space match point-wise BT?
fwd_close_to_pwBT = sum(
    1 for i in range(N_train)
    if fwd_results[i]['peak_tf'] < 2 * pwBT_results[i]['peak_tf']
)
print(f"    Small-space fwd within 2x of point-wise BT TF at "
      f"{fwd_close_to_pwBT}/{N_train} eps values")

print("\nVerdict:")
if smooth_ok and all_stable and consistent:
    print("  PARAMETRIC EXTENSION VIABLE: smooth, stable, path-independent.")
    print("  Next step: interpolation of (X, Y) between training points.")
elif all_stable and not consistent:
    print("  Chain is stable but hysteresis detected.")
    print("  Local branches differ between fwd and bwd traversal.")
    print("  Next step: add smoothness penalty across eps (V_para_v2).")
elif smooth_ok and consistent and not all_stable:
    print("  Smooth and consistent but some ROMs unstable.")
    print("  Next step: parameter-dependent delta or larger delta.")
else:
    print("  Mixed / negative: need further diagnosis before extension.")

print("\nDONE")
