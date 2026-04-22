"""
1D output-vs-time movies using the SAME setup as the 2D field movies.

Ensures the 1D and 2D views are of identical simulations, so they can be
placed side-by-side in the thesis.

Run with: python notebooks/make_1d_movies_matching_2d.py [--benchmark convdiff|fdm1|both]
"""

import sys, os, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve

from src.problems import build_fdm1_problem
from src.lr_adi import run_strategy
from src_small.convdiff_problem import build_convdiff_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability
from src_small.convdiff_problem import build_convdiff_problem as _

# Reuse the same builders from make_2d_movies
from notebooks.make_2d_movies import (
    make_gaussian_columns,
    simulate_fom_states, simulate_rom_states,
    build_bt_rom_with_basis, build_new_rom_with_basis,
)


def animate_outputs_1d(times, ys_dict, ch=0, title="", save_path="out.gif",
                        fps=20, info_lines=None, n_frames_max=180):
    """Two-panel: output trajectory (upper) + instantaneous error (lower)."""
    fom_key = [k for k in ys_dict if 'FOM' in k][0]
    y_fom = ys_dict[fom_key]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6),
                                     gridspec_kw={'height_ratios': [2, 1]})

    colors = {}
    for k in ys_dict:
        if 'FOM' in k:
            colors[k] = 'black'
        elif 'BT' in k:
            colors[k] = 'tab:orange'
        else:
            colors[k] = 'tab:blue'

    for label, ys in ys_dict.items():
        ax1.plot(times, ys[:, ch], color=colors[label], alpha=0.15, linewidth=1)

    lines1 = {}
    for label in ys_dict:
        (line,) = ax1.plot([], [], color=colors[label], linewidth=2, label=label)
        lines1[label] = line

    cursor1, = ax1.plot([], [], 'k:', linewidth=1)
    ax1.set_xlim(times[0], times[-1])
    all_y = np.concatenate([ys[:, ch] for ys in ys_dict.values()])
    ymin, ymax = all_y.min(), all_y.max()
    pad = 0.1 * (ymax - ymin) if ymax > ymin else 1.0
    ax1.set_ylim(ymin - pad, ymax + pad)
    ax1.set_ylabel(f"Output $y_{{{ch+1}}}(t)$")
    ax1.set_title(title)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Error panel
    lines2 = {}
    for label, ys in ys_dict.items():
        if 'FOM' in label:
            continue
        err_trace = np.linalg.norm(ys - y_fom, axis=1)
        ax2.plot(times, err_trace, color=colors[label], alpha=0.15, linewidth=1)
        (line,) = ax2.semilogy([], [], color=colors[label], linewidth=2,
                                label=f"|y - y_FOM| for {label}")
        lines2[label] = line

    cursor2, = ax2.plot([], [], 'k:', linewidth=1)
    ax2.set_xlim(times[0], times[-1])
    all_err = []
    for label, ys in ys_dict.items():
        if 'FOM' in label:
            continue
        all_err.append(np.linalg.norm(ys - y_fom, axis=1))
    all_err = np.concatenate(all_err)
    all_err = all_err[all_err > 0]
    if len(all_err) > 0:
        ax2.set_ylim(all_err.min() * 0.5, all_err.max() * 2)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("$\\|y - y_{FOM}\\|_2$")
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, which='both')

    info_text = ax1.text(0.02, 0.97, "", transform=ax1.transAxes,
                          fontsize=9, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='white',
                                    alpha=0.85, edgecolor='gray'))
    info_base = "\n".join(info_lines) if info_lines else ""

    N = len(times)
    n_frames = min(N, n_frames_max)
    frame_idx = np.linspace(0, N - 1, n_frames).astype(int)

    def update(fi):
        i = frame_idx[fi]
        t_now = times[i]
        for label, ys in ys_dict.items():
            lines1[label].set_data(times[:i+1], ys[:i+1, ch])
            if label in lines2:
                err = np.linalg.norm(ys[:i+1] - y_fom[:i+1], axis=1)
                err_safe = np.maximum(err, 1e-16)
                lines2[label].set_data(times[:i+1], err_safe)

        cursor1.set_data([t_now, t_now], ax1.get_ylim())
        cursor2.set_data([t_now, t_now], ax2.get_ylim())

        peak_str = ""
        for label, ys in ys_dict.items():
            if 'FOM' in label:
                continue
            peak = np.max(np.linalg.norm(ys[:i+1] - y_fom[:i+1], axis=1)) if i > 0 else 0.0
            peak_str += f"\npeak err {label}: {peak:.3e}"
        info_text.set_text(info_base + f"\nt = {t_now:.3f}" + peak_str)
        return list(lines1.values()) + list(lines2.values()) + [cursor1, cursor2, info_text]

    print(f"  Building {n_frames}-frame animation...")
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000/fps, blit=False)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Conv-diff: uses the same A, B, C, input as make_2d_movies.run_convdiff_2d
# ---------------------------------------------------------------------------

def run_convdiff_1d(save_path='notebooks/movie_1d_convdiff.gif'):
    print("\n=== Conv-diff 1D output movie (matching 2D setup) ===")
    grid_size = 30
    A, B, C = build_convdiff_problem(
        grid_size=grid_size, epsilon=0.005, c1=2.0, c2=1.0, m=3, p=3
    )
    kk, rr = 10, 5

    print("  LR-ADI...")
    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=200)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=200)

    bt = build_bt_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
    new = build_new_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta=2.0)
    print(f"  BT margin = {bt['margin']:.3f}, new margin = {new['margin']:.3f}")

    # Same input as 2D version
    t_pulse = 0.3
    sigma_pulse = 0.08
    def u_func(t):
        u = np.zeros(B.shape[1])
        u[0] = np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))
        return u

    T = 2.0
    dt = 0.01
    times = np.arange(0, T + dt, dt)

    # Simulate (output-only)
    D = np.zeros((C.shape[0], B.shape[1]))
    print("  Simulating FOM...")
    x_fom = simulate_fom_states(A, B, u_func, times)
    y_fom = x_fom @ C.T

    z_bt = simulate_rom_states(bt['A_r'], bt['B_r'], u_func, times)
    y_bt = z_bt @ bt['C_r'].T

    z_new = simulate_rom_states(new['A_r'], new['B_r'], u_func, times)
    y_new = z_new @ new['C_r'].T

    ys_dict = {
        'FOM (n=900)': y_fom,
        f'BT (r={rr}, margin={bt["margin"]:.2f})': y_bt,
        f'New ROM (r={rr}, margin={new["margin"]:.2f})': y_new,
    }

    info_lines = [
        "Conv-diff: eps=0.005, c=(2,1)",
        "Random B (m=3), input: Gaussian pulse on ch.1",
        "(same simulation as movie_2d_convdiff.gif)",
    ]

    animate_outputs_1d(
        times, ys_dict, ch=0,
        title="Time-domain output: FOM vs BT vs new ROM (conv-diff)",
        save_path=save_path,
        info_lines=info_lines,
    )


# ---------------------------------------------------------------------------
# FDM1: uses the same localized A, B, C, input as make_2d_movies.run_fdm1_2d
# ---------------------------------------------------------------------------

def run_fdm1_1d(save_path='notebooks/movie_1d_fdm1.gif'):
    print("\n=== FDM1 1D output movie (matching 2D setup) ===")
    grid_size = 30
    A, _, _ = build_fdm1_problem(grid_size=grid_size, m=3, p=3)
    B = make_gaussian_columns(grid_size, [(0.4, 0.4)], width=0.06)
    C = make_gaussian_columns(grid_size, [(0.6, 0.6)], width=0.06).T

    kk, rr = 10, 5

    print("  LR-ADI...")
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
    if adi_P['rank_Z'] < kk or adi_Q['rank_Z'] < kk:
        kk = min(adi_P['rank_Z'], adi_Q['rank_Z'])

    bt = build_bt_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
    new = build_new_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta=2.0)
    print(f"  BT margin = {bt['margin']:.3f}, new margin = {new['margin']:.3f}")

    t_pulse = 0.02
    sigma_pulse = 0.01
    def u_func(t):
        return np.array([np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))])

    T = 0.15
    dt = 0.0005
    times = np.arange(0, T + dt, dt)

    print("  Simulating FOM...")
    x_fom = simulate_fom_states(A, B, u_func, times)
    y_fom = x_fom @ C.T

    z_bt = simulate_rom_states(bt['A_r'], bt['B_r'], u_func, times)
    y_bt = z_bt @ bt['C_r'].T

    z_new = simulate_rom_states(new['A_r'], new['B_r'], u_func, times)
    y_new = z_new @ new['C_r'].T

    ys_dict = {
        'FOM (n=900)': y_fom,
        f'BT (r={rr}, margin={bt["margin"]:.2f})': y_bt,
        f'New ROM (r={rr}, margin={new["margin"]:.2f})': y_new,
    }

    info_lines = [
        "FDM1: symmetric diffusion, n=900",
        "Localized B at (0.4, 0.4), C at (0.6, 0.6)",
        "(same simulation as movie_2d_fdm1.gif)",
    ]

    animate_outputs_1d(
        times, ys_dict, ch=0,
        title="Time-domain output: FOM vs BT vs new ROM (FDM1 sanity)",
        save_path=save_path,
        info_lines=info_lines,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', default='both',
                         choices=['convdiff', 'fdm1', 'both'])
    args = parser.parse_args()

    if args.benchmark in ('convdiff', 'both'):
        run_convdiff_1d()
    if args.benchmark in ('fdm1', 'both'):
        run_fdm1_1d()

    print("\nAll 1D (matching 2D) movies written.")
