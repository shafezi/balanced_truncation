"""
1D convection-diffusion benchmark sweep.

Tests whether the small-space stability-margin postprocessing helps on a
1D nonsymmetric PDE benchmark, complementing the 2D positive result.

Run with: python notebooks/experiment_1d_convdiff.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve

from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability
from src_small.balance_diagnostics import compute_balance_diagnostics


freqs = np.logspace(-1, 3, 200)


def simulate_fom_states(A, B, u_func, times):
    n = A.shape[0]
    dt = times[1] - times[0]
    M = (sp.eye(n, format='csc') - dt * A).tocsc()
    lu = splu(M)
    x = np.zeros(n)
    states = np.zeros((len(times), n))
    for i, t in enumerate(times):
        u = u_func(t)
        x = lu.solve(x + dt * (B @ u))
        states[i] = x
    return states


def simulate_rom_states(A_r, B_r, u_func, times):
    r = A_r.shape[0]
    dt = times[1] - times[0]
    piv = lu_factor(np.eye(r) - dt * A_r)
    x = np.zeros(r)
    states = np.zeros((len(times), r))
    for i, t in enumerate(times):
        u = u_func(t)
        x = lu_solve(piv, x + dt * (B_r @ u))
        states[i] = x
    return states


def build_bt_rom(A, B, C, Z_P, Z_Q, kk, rr):
    Z_P_t = truncate_factor(Z_P, k=kk)
    Z_Q_t = truncate_factor(Z_Q, k=kk)
    H = Z_Q_t.T @ Z_P_t
    U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)
    r_use = min(rr, int(np.sum(sig_H > sig_H[0] * 1e-14)))
    sig_isq = 1.0 / np.sqrt(sig_H[:r_use])
    V_r = Z_P_t @ (VT_H[:r_use, :].T * sig_isq)
    W_r = Z_Q_t @ (U_H[:, :r_use] * sig_isq)
    A_r = W_r.T @ (A @ V_r)
    B_r = W_r.T @ B
    C_r = C @ V_r
    eig = np.linalg.eigvals(A_r)
    return {'A_r': A_r, 'B_r': B_r, 'C_r': C_r,
            'V': V_r, 'W': W_r,
            'margin': float(-max(eig.real)),
            'stable': bool(all(eig.real < 0))}


def build_new_rom(A, B, C, Z_P, Z_Q, kk, rr, delta, nu=1.0):
    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        Z_P, Z_Q, k_P=kk, k_Q=kk, r=rr
    )
    res = optimize_XY_stability(
        R0, S0, A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=nu, delta=delta, maxiter=500,
    )
    return {
        'A_r': res['A_r'], 'B_r': res['B_r'], 'C_r': res['C_r'],
        'V': res['U'], 'W': res['W'],
        'R': R0, 'S': S0,
        'margin': res['stability_margin'],
        'stable': res['stable'],
        'f_small': res['f_small'],
        'nfev': res['nfev'],
    }


# ============================================================================
# Sweep
# ============================================================================

param_cases = [
    {'label': 'moderate: eps=0.01, c=1',  'eps': 0.01,  'c': 1.0},
    {'label': 'stronger: eps=0.005, c=2', 'eps': 0.005, 'c': 2.0},
]

k_values = [6, 8, 10]
delta_values = [0, 2, 3, 5]
rr = 5
D_out_shape = (1, 1)
grid_size = 100

summary = []

for pcase in param_cases:
    print(f"\n{'=' * 110}")
    print(f"1D benchmark: {pcase['label']}, grid_size={grid_size}, r={rr}")
    print('=' * 110)

    A, B, C, grid = build_convdiff_1d_problem(
        grid_size=grid_size, epsilon=pcase['eps'], c=pcase['c'],
    )
    n = A.shape[0]
    D = np.zeros((C.shape[0], B.shape[1]))

    from scipy.sparse import linalg as spla
    print(f"  n = {n}, ||A - A^T|| = {spla.norm(A - A.T):.2e}")

    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
    print(f"  ADI ranks: P={adi_P['rank_Z']}, Q={adi_Q['rank_Z']}")

    for kk in k_values:
        if adi_P['rank_Z'] < kk or adi_Q['rank_Z'] < kk:
            print(f"\n  k={kk}: ADI rank too low")
            continue

        bt = build_bt_rom(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
        Z_P_t = truncate_factor(adi_P['Z'], k=kk)
        Z_Q_t = truncate_factor(adi_Q['Z'], k=kk)
        err_bt, G_cache = transfer_function_error(
            A, B, C, D, bt['A_r'], bt['B_r'], bt['C_r'], D, freqs,
        )
        bt_peak = np.max(err_bt)

        print(f"\n  --- k={kk} ---")
        print(f"  BT baseline: margin={bt['margin']:.4f}, "
              f"peak TF={bt_peak:.4e}, stable={bt['stable']}")

        if not bt['stable']:
            print(f"    (BT is unstable, penalty can rescue it)")

        print(f"    {'delta':>6} {'margin':>8} {'gain%':>7} "
              f"{'peak_TF':>10} {'TF_ratio':>9} {'biorth':>10} "
              f"{'diag_P':>8} {'match':>8} {'f_small':>10} {'stable':>7}")
        print('    ' + '-' * 95)

        for delta in delta_values:
            new = build_new_rom(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta)
            err_new, _ = transfer_function_error(
                A, B, C, D, new['A_r'], new['B_r'], new['C_r'], D,
                freqs, G_cache,
            )
            peak_tf = np.max(err_new)
            ratio = peak_tf / bt_peak if bt['stable'] else float('inf')

            diag = compute_balance_diagnostics(new['V'], new['W'],
                                                 new['R'], new['S'])
            gain = (new['margin'] / bt['margin'] - 1) * 100 if bt['margin'] > 0 else float('inf')

            print(f"    {delta:6.1f} {new['margin']:8.4f} "
                  f"{gain:+6.0f}% {peak_tf:10.4e} {ratio:9.2f} "
                  f"{diag['biorth']:10.2e} {diag['diag_P_rel']:8.4f} "
                  f"{diag['match_rel']:8.4f} {new['f_small']:10.2e} "
                  f"{str(new['stable']):>7}")

            summary.append({
                'case': pcase['label'],
                'k': kk, 'delta': delta,
                'bt_margin': bt['margin'],
                'new_margin': new['margin'],
                'gain_pct': gain,
                'bt_peak_tf': bt_peak,
                'new_peak_tf': peak_tf,
                'tf_ratio': ratio,
                'biorth': diag['biorth'],
                'diag_P_rel': diag['diag_P_rel'],
                'match_rel': diag['match_rel'],
                'f_small': new['f_small'],
                'stable': new['stable'],
            })


# ============================================================================
# Visualizations
# ============================================================================

print("\n" + "=" * 110)
print("GENERATING PLOTS")
print("=" * 110)

# For visualization, pick the 'stronger' case, k=10, delta=2
plot_case = param_cases[1]   # stronger
plot_kk = 10
plot_delta = 2

A, B, C, grid = build_convdiff_1d_problem(
    grid_size=grid_size, epsilon=plot_case['eps'], c=plot_case['c'],
)
D = np.zeros((C.shape[0], B.shape[1]))

adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)

bt = build_bt_rom(A, B, C, adi_P['Z'], adi_Q['Z'], plot_kk, rr)
new = build_new_rom(A, B, C, adi_P['Z'], adi_Q['Z'], plot_kk, rr, plot_delta)

# Simulate
t_pulse, sigma_pulse = 0.3, 0.05
def u_func(t):
    return np.array([np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))])

T_max = 2.0
dt = 0.005
times = np.arange(0, T_max + dt, dt)

print(f"  Simulating with {len(times)} steps...")
x_fom = simulate_fom_states(A, B, u_func, times)
y_fom = x_fom @ C.T

z_bt = simulate_rom_states(bt['A_r'], bt['B_r'], u_func, times)
y_bt = z_bt @ bt['C_r'].T
x_bt_recon = z_bt @ bt['V'].T

z_new = simulate_rom_states(new['A_r'], new['B_r'], u_func, times)
y_new = z_new @ new['C_r'].T
x_new_recon = z_new @ new['V'].T

# -------------------- Figure 1: output + error over time --------------------

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6),
                                 gridspec_kw={'height_ratios': [2, 1]})
ax1.plot(times, y_fom[:, 0], 'k-', linewidth=2, label='FOM')
ax1.plot(times, y_bt[:, 0], '--', color='tab:orange',
         label=f'BT (margin={bt["margin"]:.2f})')
ax1.plot(times, y_new[:, 0], '--', color='tab:blue',
         label=f'New ROM (margin={new["margin"]:.2f})')
ax1.set_ylabel('$y(t)$')
ax1.set_title(f"1D conv-diff: {plot_case['label']}, k={plot_kk}, r={rr}, delta={plot_delta}")
ax1.legend()
ax1.grid(True, alpha=0.3)

err_bt = np.linalg.norm(y_bt - y_fom, axis=1)
err_new = np.linalg.norm(y_new - y_fom, axis=1)
ax2.semilogy(times, np.maximum(err_bt, 1e-16), color='tab:orange', label='|y_BT - y_FOM|')
ax2.semilogy(times, np.maximum(err_new, 1e-16), color='tab:blue', label='|y_new - y_FOM|')
ax2.set_xlabel('t')
ax2.set_ylabel('output error')
ax2.legend()
ax2.grid(True, alpha=0.3, which='both')

plt.tight_layout()
fig.savefig('notebooks/convdiff_1d_output.png', dpi=110, bbox_inches='tight')
print("  Saved: notebooks/convdiff_1d_output.png")
plt.close(fig)

# -------------------- Figure 2: state profiles u(x, t) --------------------

snapshot_times = [0.25, 0.5, 0.8, 1.2, 1.8]
fig, axes = plt.subplots(1, len(snapshot_times), figsize=(16, 3.2),
                          sharey=True)

vmax_state = max(np.abs(x_fom).max(), np.abs(x_bt_recon).max(),
                  np.abs(x_new_recon).max())

for ax, t_s in zip(axes, snapshot_times):
    i = int(np.argmin(np.abs(times - t_s)))
    ax.plot(grid, x_fom[i], 'k-', linewidth=2, label='FOM')
    ax.plot(grid, x_bt_recon[i], '--', color='tab:orange',
            label='BT recon', alpha=0.9)
    ax.plot(grid, x_new_recon[i], '--', color='tab:blue',
            label='New ROM recon', alpha=0.9)
    ax.set_xlabel('x')
    ax.set_title(f't = {times[i]:.2f}')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-vmax_state * 1.1, vmax_state * 1.1)
    if ax is axes[0]:
        ax.set_ylabel('u(x, t)')
        ax.legend(fontsize=8, loc='upper right')

fig.suptitle(f"1D conv-diff state profiles: {plot_case['label']}, k={plot_kk}, r={rr}",
              fontsize=12, y=1.02)
plt.tight_layout()
fig.savefig('notebooks/convdiff_1d_profiles.png', dpi=110, bbox_inches='tight')
print("  Saved: notebooks/convdiff_1d_profiles.png")
plt.close(fig)

# -------------------- Figure 3: error profiles --------------------

fig, axes = plt.subplots(1, len(snapshot_times), figsize=(16, 3.2),
                          sharey=True)
vmax_err = max(
    max(np.abs(x_bt_recon[i] - x_fom[i]).max()
        for i in [int(np.argmin(np.abs(times - t))) for t in snapshot_times]),
    max(np.abs(x_new_recon[i] - x_fom[i]).max()
        for i in [int(np.argmin(np.abs(times - t))) for t in snapshot_times]),
)

for ax, t_s in zip(axes, snapshot_times):
    i = int(np.argmin(np.abs(times - t_s)))
    ax.plot(grid, np.abs(x_bt_recon[i] - x_fom[i]),
            color='tab:orange', linewidth=2, label='|BT - FOM|')
    ax.plot(grid, np.abs(x_new_recon[i] - x_fom[i]),
            color='tab:blue', linewidth=2, label='|new - FOM|')
    ax.set_xlabel('x')
    ax.set_title(f't = {times[i]:.2f}')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, vmax_err * 1.1)
    if ax is axes[0]:
        ax.set_ylabel('|error|')
        ax.legend(fontsize=8, loc='upper right')

fig.suptitle(f"1D conv-diff error profiles: {plot_case['label']}, k={plot_kk}, r={rr}",
              fontsize=12, y=1.02)
plt.tight_layout()
fig.savefig('notebooks/convdiff_1d_errors.png', dpi=110, bbox_inches='tight')
print("  Saved: notebooks/convdiff_1d_errors.png")
plt.close(fig)

print("\nDONE")
