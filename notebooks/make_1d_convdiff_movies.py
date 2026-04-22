"""
Movies for the 1D convection-diffusion benchmark:
  1. Output y(t) vs time (FOM / BT / new ROM)
  2. State profile u(x, t) evolving on [0, 1]

Uses the same setup as experiment_1d_convdiff.py: stronger case
(eps=0.005, c=2), k=10, r=5, delta=2.

Run with: python notebooks/make_1d_convdiff_movies.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve

from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability


def simulate_fom_states(A, B, u_func, times):
    n = A.shape[0]
    dt = times[1] - times[0]
    lu = splu((sp.eye(n, format='csc') - dt * A).tocsc())
    x = np.zeros(n)
    states = np.zeros((len(times), n))
    for i, t in enumerate(times):
        x = lu.solve(x + dt * (B @ u_func(t)))
        states[i] = x
    return states


def simulate_rom_states(A_r, B_r, u_func, times):
    r = A_r.shape[0]
    dt = times[1] - times[0]
    piv = lu_factor(np.eye(r) - dt * A_r)
    x = np.zeros(r)
    states = np.zeros((len(times), r))
    for i, t in enumerate(times):
        x = lu_solve(piv, x + dt * (B_r @ u_func(t)))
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
    return {'A_r': A_r, 'B_r': B_r, 'C_r': C_r, 'V': V_r,
            'margin': float(-max(eig.real))}


def build_new_rom(A, B, C, Z_P, Z_Q, kk, rr, delta):
    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(Z_P, Z_Q, k_P=kk, k_Q=kk, r=rr)
    res = optimize_XY_stability(R0, S0, A, B, C, X0.copy(), Y0.copy(),
                                  mu=1.0, nu=1.0, delta=delta, maxiter=500)
    return {'A_r': res['A_r'], 'B_r': res['B_r'], 'C_r': res['C_r'],
            'V': res['U'], 'margin': res['stability_margin']}


# ---------------------------------------------------------------------------
# Build and simulate
# ---------------------------------------------------------------------------

print("=== 1D conv-diff movies ===")

grid_size = 100
eps = 0.005
c = 2.0
kk = 10
rr = 5
delta = 2.0

A, B, C, grid = build_convdiff_1d_problem(grid_size=grid_size, epsilon=eps, c=c)
n = A.shape[0]

print(f"  n = {n}, eps = {eps}, c = {c}")

print("  LR-ADI...")
adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)

bt = build_bt_rom(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
new = build_new_rom(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta)
print(f"  BT margin = {bt['margin']:.3f}, new margin = {new['margin']:.3f}")

t_pulse, sigma_pulse = 0.3, 0.05
def u_func(t):
    return np.array([np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))])

T_max = 2.0
dt = 0.005
times = np.arange(0, T_max + dt, dt)

print(f"  Simulating ({len(times)} steps)...")
x_fom = simulate_fom_states(A, B, u_func, times)
y_fom = x_fom @ C.T
z_bt = simulate_rom_states(bt['A_r'], bt['B_r'], u_func, times)
y_bt = z_bt @ bt['C_r'].T
x_bt = z_bt @ bt['V'].T
z_new = simulate_rom_states(new['A_r'], new['B_r'], u_func, times)
y_new = z_new @ new['C_r'].T
x_new = z_new @ new['V'].T


# ---------------------------------------------------------------------------
# Movie 1: output vs time
# ---------------------------------------------------------------------------

def animate_output():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6),
                                     gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(times, y_fom[:, 0], 'k-', alpha=0.15, linewidth=1)
    ax1.plot(times, y_bt[:, 0], color='tab:orange', alpha=0.15, linewidth=1)
    ax1.plot(times, y_new[:, 0], color='tab:blue', alpha=0.15, linewidth=1)

    l_fom, = ax1.plot([], [], 'k-', linewidth=2, label='FOM')
    l_bt, = ax1.plot([], [], color='tab:orange', linewidth=2,
                      label=f'BT (margin={bt["margin"]:.2f})')
    l_new, = ax1.plot([], [], color='tab:blue', linewidth=2,
                       label=f'New ROM (margin={new["margin"]:.2f})')

    cursor1, = ax1.plot([], [], 'k:', linewidth=1)
    ax1.set_xlim(times[0], times[-1])
    all_y = np.concatenate([y_fom[:, 0], y_bt[:, 0], y_new[:, 0]])
    pad = 0.1 * (all_y.max() - all_y.min()) + 1e-6
    ax1.set_ylim(all_y.min() - pad, all_y.max() + pad)
    ax1.set_ylabel("Output $y(t)$")
    ax1.set_title(f"1D conv-diff: eps={eps}, c={c}, k={kk}, r={rr}, delta={delta}")
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)

    err_bt = np.linalg.norm(y_bt - y_fom, axis=1)
    err_new = np.linalg.norm(y_new - y_fom, axis=1)
    ax2.semilogy(times, np.maximum(err_bt, 1e-16), color='tab:orange', alpha=0.15)
    ax2.semilogy(times, np.maximum(err_new, 1e-16), color='tab:blue', alpha=0.15)
    l_ebt, = ax2.semilogy([], [], color='tab:orange', linewidth=2, label='|BT - FOM|')
    l_enew, = ax2.semilogy([], [], color='tab:blue', linewidth=2, label='|new - FOM|')
    cursor2, = ax2.plot([], [], 'k:', linewidth=1)
    ax2.set_xlim(times[0], times[-1])
    all_err = np.concatenate([err_bt[err_bt > 0], err_new[err_new > 0]])
    if len(all_err) > 0:
        ax2.set_ylim(all_err.min() * 0.5, all_err.max() * 2)
    ax2.set_xlabel("t")
    ax2.set_ylabel("output error")
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, which='both')

    n_frames = 180
    idx = np.linspace(0, len(times) - 1, n_frames).astype(int)

    def update(fi):
        i = idx[fi]
        l_fom.set_data(times[:i+1], y_fom[:i+1, 0])
        l_bt.set_data(times[:i+1], y_bt[:i+1, 0])
        l_new.set_data(times[:i+1], y_new[:i+1, 0])
        l_ebt.set_data(times[:i+1], np.maximum(err_bt[:i+1], 1e-16))
        l_enew.set_data(times[:i+1], np.maximum(err_new[:i+1], 1e-16))
        cursor1.set_data([times[i], times[i]], ax1.get_ylim())
        cursor2.set_data([times[i], times[i]], ax2.get_ylim())
        return [l_fom, l_bt, l_new, l_ebt, l_enew, cursor1, cursor2]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=50, blit=False)
    path = 'notebooks/movie_1d_convdiff_output.gif'
    anim.save(path, writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Movie 2: state profile u(x, t)
# ---------------------------------------------------------------------------

def animate_profile():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6),
                                     gridspec_kw={'height_ratios': [2, 1]})

    vmax = max(np.abs(x_fom).max(), np.abs(x_bt).max(), np.abs(x_new).max()) * 1.1
    err_vmax = max(np.abs(x_bt - x_fom).max(), np.abs(x_new - x_fom).max()) * 1.1

    l_fom, = ax1.plot([], [], 'k-', linewidth=2.5, label='FOM')
    l_bt, = ax1.plot([], [], '--', color='tab:orange', linewidth=2,
                      label=f'BT reconstructed (margin={bt["margin"]:.2f})')
    l_new, = ax1.plot([], [], '--', color='tab:blue', linewidth=2,
                       label=f'New ROM reconstructed (margin={new["margin"]:.2f})')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(-vmax, vmax)
    ax1.set_ylabel('$u(x, t)$')
    ax1.set_title(f"1D state profile: eps={eps}, c={c}, k={kk}, r={rr}, delta={delta}")
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    time_text = ax1.text(0.02, 0.97, "", transform=ax1.transAxes,
                          fontsize=10, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    l_ebt, = ax2.plot([], [], color='tab:orange', linewidth=2, label='|BT - FOM|')
    l_enew, = ax2.plot([], [], color='tab:blue', linewidth=2, label='|new - FOM|')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, err_vmax)
    ax2.set_xlabel('x')
    ax2.set_ylabel('|error|')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)

    n_frames = 180
    idx = np.linspace(0, len(times) - 1, n_frames).astype(int)

    def update(fi):
        i = idx[fi]
        l_fom.set_data(grid, x_fom[i])
        l_bt.set_data(grid, x_bt[i])
        l_new.set_data(grid, x_new[i])
        l_ebt.set_data(grid, np.abs(x_bt[i] - x_fom[i]))
        l_enew.set_data(grid, np.abs(x_new[i] - x_fom[i]))
        time_text.set_text(f"t = {times[i]:.3f}")
        return [l_fom, l_bt, l_new, l_ebt, l_enew, time_text]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=50, blit=False)
    path = 'notebooks/movie_1d_convdiff_profile.gif'
    anim.save(path, writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"  Saved: {path}")


animate_output()
animate_profile()
print("\nDONE")
