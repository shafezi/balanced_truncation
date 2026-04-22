"""
Side-by-side time-domain comparison movies: FOM vs standard BT vs
small-space postprocessed ROM.

Generates GIFs with pillow (no ffmpeg needed).

Run with: python notebooks/make_movies.py [--benchmark convdiff|fdm1|both]
"""

import sys, os, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from src.problems import build_fdm1_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi
from src_small.convdiff_problem import build_convdiff_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability


# ---------------------------------------------------------------------------
# Time integration
# ---------------------------------------------------------------------------

def simulate_fom(A, B, C, D, u_func, times):
    """Implicit Euler on (I - dt*A) x_{n+1} = x_n + dt*B u_{n+1}."""
    n = A.shape[0]
    m = B.shape[1]
    p = C.shape[0]
    dt = times[1] - times[0]

    M = (sp.eye(n, format='csc') - dt * A).tocsc()
    lu = splu(M)

    x = np.zeros(n)
    ys = np.zeros((len(times), p))
    for i, t in enumerate(times):
        u = u_func(t)
        x = lu.solve(x + dt * (B @ u))
        ys[i] = C @ x + D @ u

    return ys


def simulate_rom(A_r, B_r, C_r, D_r, u_func, times):
    """Implicit Euler for dense small ROM."""
    r = A_r.shape[0]
    m = B_r.shape[1]
    p = C_r.shape[0]
    dt = times[1] - times[0]

    M_r = np.eye(r) - dt * A_r
    lu_r = np.linalg.lu_factor(M_r) if False else None
    # use linalg.solve each step for safety
    from scipy.linalg import lu_factor, lu_solve
    piv = lu_factor(M_r)

    x = np.zeros(r)
    ys = np.zeros((len(times), p))
    for i, t in enumerate(times):
        u = u_func(t)
        x = lu_solve(piv, x + dt * (B_r @ u))
        ys[i] = C_r @ x + D_r @ u

    return ys


# ---------------------------------------------------------------------------
# Build ROMs
# ---------------------------------------------------------------------------

def build_bt_rom(A, B, C, D, Z_P, Z_Q, kk, r):
    Z_P_t = truncate_factor(Z_P, k=kk)
    Z_Q_t = truncate_factor(Z_Q, k=kk)
    A_r, B_r, C_r, D_r, hsv = build_rom_from_adi(A, B, C, D, Z_P_t, Z_Q_t, r)
    eig = np.linalg.eigvals(A_r)
    return {
        'A_r': A_r, 'B_r': B_r, 'C_r': C_r, 'D_r': D_r,
        'margin': float(-max(eig.real)),
        'stable': bool(all(eig.real < 0)),
    }


def build_postprocessed_rom(A, B, C, D, Z_P, Z_Q, kk, r, delta, nu=1.0):
    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        Z_P, Z_Q, k_P=kk, k_Q=kk, r=r
    )
    res = optimize_XY_stability(
        R0, S0, A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=nu, delta=delta, maxiter=500,
    )
    return {
        'A_r': res['A_r'], 'B_r': res['B_r'],
        'C_r': res['C_r'], 'D_r': res['D_r'],
        'margin': res['stability_margin'],
        'stable': res['stable'],
    }


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

def animate_outputs(times, ys_dict, ch=0, title="", save_path="output.gif",
                     fps=30, info_lines=None):
    """
    Animate output trajectories with moving cursor and instantaneous error panel.

    ys_dict : dict, label -> (T, p) array of outputs
    ch : int, output channel index to plot
    """
    fom_key = [k for k in ys_dict if 'FOM' in k][0]
    y_fom = ys_dict[fom_key]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6),
                                     gridspec_kw={'height_ratios': [2, 1]})

    colors = {}
    for k in ys_dict:
        if 'FOM' in k:
            colors[k] = 'black'
        elif 'BT' in k and 'new' not in k.lower():
            colors[k] = 'tab:orange'
        else:
            colors[k] = 'tab:blue'

    # Static full trajectories (faded)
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
        emin, emax = all_err.min(), all_err.max()
        ax2.set_ylim(emin * 0.5, emax * 2)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("$\\|y - y_{FOM}\\|_2$")
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, which='both')

    # Info box
    info_text = ax1.text(0.02, 0.97, "", transform=ax1.transAxes,
                          fontsize=9, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='white',
                                    alpha=0.8, edgecolor='gray'))

    info_base = "\n".join(info_lines) if info_lines else ""

    # Subsample frames for smaller GIFs
    N = len(times)
    n_frames = min(N, 200)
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

        # Peak error so far
        peak_str = ""
        for label, ys in ys_dict.items():
            if 'FOM' in label:
                continue
            peak = np.max(np.linalg.norm(ys[:i+1] - y_fom[:i+1], axis=1)) if i > 0 else 0.0
            peak_str += f"\npeak err {label}: {peak:.3e}"

        info_text.set_text(info_base + f"\nt = {t_now:.3f}" + peak_str)
        return list(lines1.values()) + list(lines2.values()) + [cursor1, cursor2, info_text]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000/fps, blit=False)
    writer = PillowWriter(fps=fps)
    print(f"  Saving {save_path} ...")
    anim.save(save_path, writer=writer)
    plt.close(fig)
    print(f"  Done: {save_path}")


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def run_convdiff_movie(save_path='notebooks/movie_convdiff.gif'):
    print("\n=== Convection-diffusion benchmark ===")
    A, B, C = build_convdiff_problem(
        grid_size=30, epsilon=0.005, c1=2.0, c2=1.0, m=3, p=3
    )
    D = np.zeros((C.shape[0], B.shape[1]))
    kk, rr = 10, 5

    print(f"  n = {A.shape[0]}, kk = {kk}, r = {rr}")

    # LR-ADI factors
    print("  LR-ADI...")
    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)

    # Build ROMs
    print("  Building BT ROM...")
    bt = build_bt_rom(A, B, C, D, adi_P['Z'], adi_Q['Z'], kk, rr)
    print(f"    BT margin = {bt['margin']:.3f}")

    print("  Building postprocessed ROM (delta=2)...")
    new = build_postprocessed_rom(A, B, C, D, adi_P['Z'], adi_Q['Z'],
                                    kk, rr, delta=2.0)
    print(f"    New margin = {new['margin']:.3f}")

    # Input: Gaussian pulse on channel 1
    t_pulse = 0.3
    sigma_pulse = 0.08

    def u_func(t):
        u = np.zeros(B.shape[1])
        u[0] = np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))
        return u

    T = 3.0
    dt = 0.01
    times = np.arange(0, T + dt, dt)

    print(f"  Simulating FOM ({len(times)} steps)...")
    y_fom = simulate_fom(A, B, C, D, u_func, times)
    print(f"  Simulating BT ROM...")
    y_bt = simulate_rom(bt['A_r'], bt['B_r'], bt['C_r'], bt['D_r'], u_func, times)
    print(f"  Simulating new ROM...")
    y_new = simulate_rom(new['A_r'], new['B_r'], new['C_r'], new['D_r'], u_func, times)

    ys_dict = {
        'FOM (n=900)': y_fom,
        f'BT (r={rr}, margin={bt["margin"]:.1f})': y_bt,
        f'New ROM (r={rr}, margin={new["margin"]:.1f})': y_new,
    }

    info_lines = [
        "Conv-diff: eps=0.005, c=(2,1)",
        "Input: Gaussian pulse on ch.1, t0=0.3, sigma=0.08",
    ]

    for ch in [0]:
        animate_outputs(times, ys_dict, ch=ch,
                         title=f"Time-domain: FOM vs BT vs new ROM (ch {ch+1})",
                         save_path=save_path,
                         info_lines=info_lines)


def run_fdm1_movie(save_path='notebooks/movie_fdm1.gif'):
    print("\n=== FDM1 symmetric benchmark (sanity) ===")
    A, B, C = build_fdm1_problem(grid_size=30, m=3, p=3)
    D = np.zeros((C.shape[0], B.shape[1]))
    kc, ko, rr = 30, 30, 10

    print(f"  n = {A.shape[0]}, kc = {kc}, r = {rr}")

    print("  LR-ADI...")
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)

    if adi_P['rank_Z'] < kc:
        kc = adi_P['rank_Z']
        ko = adi_Q['rank_Z']
        print(f"  Adjusted: kc={kc}, ko={ko}")

    print("  Building BT ROM...")
    bt = build_bt_rom(A, B, C, D, adi_P['Z'], adi_Q['Z'], kc, rr)
    print(f"    BT margin = {bt['margin']:.3f}")

    print("  Building postprocessed ROM (delta=2)...")
    new = build_postprocessed_rom(A, B, C, D, adi_P['Z'], adi_Q['Z'],
                                    kc, rr, delta=2.0)
    print(f"    New margin = {new['margin']:.3f}  (expected: same as BT)")

    def u_func(t):
        u = np.zeros(B.shape[1])
        u[0] = np.exp(-((t - 0.1) ** 2) / (2 * 0.03 ** 2))
        return u

    T = 0.8
    dt = 0.002
    times = np.arange(0, T + dt, dt)

    print(f"  Simulating FOM ({len(times)} steps)...")
    y_fom = simulate_fom(A, B, C, D, u_func, times)
    print(f"  Simulating BT ROM...")
    y_bt = simulate_rom(bt['A_r'], bt['B_r'], bt['C_r'], bt['D_r'], u_func, times)
    print(f"  Simulating new ROM...")
    y_new = simulate_rom(new['A_r'], new['B_r'], new['C_r'], new['D_r'], u_func, times)

    ys_dict = {
        f'FOM (n={A.shape[0]})': y_fom,
        f'BT (r={rr}, margin={bt["margin"]:.1f})': y_bt,
        f'New ROM (r={rr}, margin={new["margin"]:.1f})': y_new,
    }

    info_lines = [
        "FDM1: symmetric diffusion, n=900",
        "Sanity check: method reduces to BT",
        "Input: Gaussian pulse on ch.1, t0=0.1",
    ]

    animate_outputs(times, ys_dict, ch=0,
                     title="Time-domain: FOM vs BT vs new ROM (FDM1 sanity)",
                     save_path=save_path,
                     info_lines=info_lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', default='convdiff',
                         choices=['convdiff', 'fdm1', 'both'])
    args = parser.parse_args()

    if args.benchmark in ('convdiff', 'both'):
        run_convdiff_movie()
    if args.benchmark in ('fdm1', 'both'):
        run_fdm1_movie()

    print("\nAll movies written.")
