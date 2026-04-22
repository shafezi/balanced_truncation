"""
2D spatial-field movies: FOM vs BT ROM vs new postprocessed ROM.

For each benchmark, reconstructs the ROM state on the full grid and
animates the evolving spatial field side-by-side with error fields.

Uses LOCALIZED Gaussian B and C (instead of the default random ones)
so the spatial dynamics are interpretable as propagating/diffusing pulses.

Run with: python notebooks/make_2d_movies.py [--benchmark convdiff|fdm1|both]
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
from src.utils import truncate_factor
from src_small.convdiff_problem import build_convdiff_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability


# ---------------------------------------------------------------------------
# Localized B / C builders for interpretable spatial visualizations
# ---------------------------------------------------------------------------

def make_gaussian_columns(g, centers, width=0.06):
    """Matrix with each column a Gaussian bump on the grid."""
    x = (np.arange(g) + 1) / (g + 1)
    X, Y = np.meshgrid(x, x, indexing='ij')
    M = np.zeros((g * g, len(centers)))
    for k, (cx, cy) in enumerate(centers):
        field = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * width ** 2))
        M[:, k] = field.ravel()
    return M


# ---------------------------------------------------------------------------
# Time integration (tracks full state)
# ---------------------------------------------------------------------------

def simulate_fom_states(A, B, u_func, times):
    """Implicit Euler, returns full state trajectory (T, n)."""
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
    """Implicit Euler for small dense ROM, returns reduced state (T, r)."""
    r = A_r.shape[0]
    dt = times[1] - times[0]
    M_r = np.eye(r) - dt * A_r
    piv = lu_factor(M_r)
    x = np.zeros(r)
    states = np.zeros((len(times), r))
    for i, t in enumerate(times):
        u = u_func(t)
        x = lu_solve(piv, x + dt * (B_r @ u))
        states[i] = x
    return states


# ---------------------------------------------------------------------------
# Build ROMs with explicit reconstruction bases
# ---------------------------------------------------------------------------

def build_bt_rom_with_basis(A, B, C, Z_P, Z_Q, kk, rr):
    """Standard BT ROM + reconstruction basis V (trial)."""
    Z_P_t = truncate_factor(Z_P, k=kk)
    Z_Q_t = truncate_factor(Z_Q, k=kk)
    H = Z_Q_t.T @ Z_P_t
    U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)
    r_use = min(rr, int(np.sum(sig_H > sig_H[0] * 1e-14)))
    sig_isq = 1.0 / np.sqrt(sig_H[:r_use])

    V_r = Z_P_t @ (VT_H[:r_use, :].T * sig_isq)   # trial basis (reconstruction)
    W_r = Z_Q_t @ (U_H[:, :r_use] * sig_isq)      # test basis

    A_r = W_r.T @ (A @ V_r)
    B_r = W_r.T @ B
    C_r = C @ V_r
    eig = np.linalg.eigvals(A_r)

    return {
        'A_r': A_r, 'B_r': B_r, 'C_r': C_r,
        'U_recon': V_r,  # reconstruction basis
        'margin': float(-max(eig.real)),
        'stable': bool(all(eig.real < 0)),
    }


def build_new_rom_with_basis(A, B, C, Z_P, Z_Q, kk, rr, delta, nu=1.0):
    """Postprocessed ROM + reconstruction basis U (trial)."""
    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        Z_P, Z_Q, k_P=kk, k_Q=kk, r=rr
    )
    res = optimize_XY_stability(
        R0, S0, A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=nu, delta=delta, maxiter=500,
    )
    return {
        'A_r': res['A_r'], 'B_r': res['B_r'], 'C_r': res['C_r'],
        'U_recon': res['U'],   # U = R @ Y (trial basis, reconstruction)
        'margin': res['stability_margin'],
        'stable': res['stable'],
    }


# ---------------------------------------------------------------------------
# 2D animation
# ---------------------------------------------------------------------------

def animate_2d_fields(grid_size, times, x_fom, x_bt, x_new,
                       bt_margin, new_margin, title_prefix,
                       save_path, fps=12, n_frames_max=120,
                       static_frame_times=None, static_frame_dir=None):
    """
    5-panel animation:
      Top row:    FOM,  BT reconstructed,  new reconstructed
      Bottom row: (HSV  legend),  |BT - FOM| error,  |new - FOM| error
    """
    g = grid_size
    F = x_fom.reshape(-1, g, g)
    BF = x_bt.reshape(-1, g, g)
    NF = x_new.reshape(-1, g, g)
    EB = np.abs(BF - F)
    EN = np.abs(NF - F)

    # Shared scales
    vmax_state = max(np.abs(F).max(), np.abs(BF).max(), np.abs(NF).max(), 1e-30)
    vmax_err = max(EB.max(), EN.max(), 1e-30)

    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05],
                            height_ratios=[1, 1], hspace=0.3, wspace=0.15)

    ax_F = fig.add_subplot(gs[0, 0])
    ax_B = fig.add_subplot(gs[0, 1])
    ax_N = fig.add_subplot(gs[0, 2])
    cax_state = fig.add_subplot(gs[0, 3])

    ax_info = fig.add_subplot(gs[1, 0])
    ax_EB = fig.add_subplot(gs[1, 1])
    ax_EN = fig.add_subplot(gs[1, 2])
    cax_err = fig.add_subplot(gs[1, 3])

    imshow_kwargs_state = dict(vmin=-vmax_state, vmax=vmax_state, cmap='RdBu_r',
                                 origin='lower', extent=[0, 1, 0, 1])
    imshow_kwargs_err = dict(vmin=0, vmax=vmax_err, cmap='hot',
                               origin='lower', extent=[0, 1, 0, 1])

    im_F = ax_F.imshow(F[0], **imshow_kwargs_state)
    im_B = ax_B.imshow(BF[0], **imshow_kwargs_state)
    im_N = ax_N.imshow(NF[0], **imshow_kwargs_state)

    ax_F.set_title('FOM', fontsize=12)
    ax_B.set_title(f'BT ROM (margin={bt_margin:.2f})', fontsize=11)
    ax_N.set_title(f'New ROM (margin={new_margin:.2f})', fontsize=11)
    for a in [ax_F, ax_B, ax_N]:
        a.set_xticks([]); a.set_yticks([])

    cb_state = plt.colorbar(im_F, cax=cax_state)
    cb_state.set_label('state', fontsize=10)

    # Info panel
    ax_info.axis('off')
    info_text = ax_info.text(0.5, 0.5, '', ha='center', va='center',
                               fontsize=10, transform=ax_info.transAxes,
                               bbox=dict(boxstyle='round', facecolor='lightyellow',
                                          edgecolor='gray', alpha=0.8))

    im_EB = ax_EB.imshow(EB[0], **imshow_kwargs_err)
    im_EN = ax_EN.imshow(EN[0], **imshow_kwargs_err)
    ax_EB.set_title(r'$|\hat{x}_{\mathrm{BT}} - x_{\mathrm{FOM}}|$', fontsize=11)
    ax_EN.set_title(r'$|\hat{x}_{\mathrm{new}} - x_{\mathrm{FOM}}|$', fontsize=11)
    for a in [ax_EB, ax_EN]:
        a.set_xticks([]); a.set_yticks([])

    cb_err = plt.colorbar(im_EB, cax=cax_err)
    cb_err.set_label('abs error', fontsize=10)

    suptitle = fig.suptitle('', fontsize=13, y=0.98)

    # Frame selection
    N = len(times)
    n_frames = min(N, n_frames_max)
    frame_idx = np.linspace(0, N - 1, n_frames).astype(int)

    def set_frame(i):
        im_F.set_data(F[i])
        im_B.set_data(BF[i])
        im_N.set_data(NF[i])
        im_EB.set_data(EB[i])
        im_EN.set_data(EN[i])
        peak_eb = EB[:i+1].max()
        peak_en = EN[:i+1].max()
        info_text.set_text(
            f"{title_prefix}\n"
            f"t = {times[i]:.3f}\n"
            f"peak err BT:  {peak_eb:.3e}\n"
            f"peak err new: {peak_en:.3e}"
        )
        suptitle.set_text(f"2D state field: FOM vs BT vs new ROM | t = {times[i]:.3f}")

    # Save static frames if requested
    if static_frame_times is not None and static_frame_dir is not None:
        os.makedirs(static_frame_dir, exist_ok=True)
        for t_snap in static_frame_times:
            i = int(np.argmin(np.abs(times - t_snap)))
            set_frame(i)
            fig.canvas.draw()
            frame_path = os.path.join(
                static_frame_dir,
                f"{os.path.splitext(os.path.basename(save_path))[0]}_t{t_snap:.2f}.png"
            )
            fig.savefig(frame_path, dpi=110, bbox_inches='tight')
            print(f"  Saved static frame: {frame_path}")

    def update(fi):
        set_frame(frame_idx[fi])
        return [im_F, im_B, im_N, im_EB, im_EN, info_text, suptitle]

    print(f"  Building {n_frames}-frame animation...")
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000/fps, blit=False)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def run_convdiff_2d(save_path='notebooks/movie_2d_convdiff.gif'):
    print("\n=== Conv-diff 2D field movie ===")
    grid_size = 30
    # Use the ORIGINAL benchmark (random B, C) — this matches the setup where
    # the new ROM showed margin 1.23 -> 5.00 (TF ratio 0.5).
    # Localized B/C gives inherently well-behaved BT, so the comparison is trivial.
    A, B, C = build_convdiff_problem(
        grid_size=grid_size, epsilon=0.005, c1=2.0, c2=1.0, m=3, p=3
    )
    n = A.shape[0]

    print(f"  n = {n}, B shape = {B.shape}, C shape = {C.shape}")

    kk, rr = 10, 5

    print("  LR-ADI...")
    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=200)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=200)
    print(f"  ADI ranks: P={adi_P['rank_Z']}, Q={adi_Q['rank_Z']}")
    if adi_P['rank_Z'] < kk or adi_Q['rank_Z'] < kk:
        kk = min(adi_P['rank_Z'], adi_Q['rank_Z'])
        print(f"  Adjusted kk = {kk}")

    bt = build_bt_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
    print(f"  BT margin = {bt['margin']:.3f}")

    new = build_new_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta=2.0)
    print(f"  New margin = {new['margin']:.3f}")

    # Gaussian-pulse input on channel 1
    t_pulse = 0.3
    sigma_pulse = 0.08
    def u_func(t):
        u = np.zeros(B.shape[1])
        u[0] = np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))
        return u

    T = 2.0
    dt = 0.01
    times = np.arange(0, T + dt, dt)

    print(f"  Simulating FOM ({len(times)} steps)...")
    x_fom = simulate_fom_states(A, B, u_func, times)
    print(f"  Simulating BT ROM...")
    z_bt = simulate_rom_states(bt['A_r'], bt['B_r'], u_func, times)
    x_bt = z_bt @ bt['U_recon'].T   # reconstruct: x_bt(t) = U_recon @ z(t)  (row form)
    print(f"  Simulating new ROM...")
    z_new = simulate_rom_states(new['A_r'], new['B_r'], u_func, times)
    x_new = z_new @ new['U_recon'].T

    animate_2d_fields(
        grid_size, times, x_fom, x_bt, x_new,
        bt['margin'], new['margin'],
        title_prefix='Conv-diff (eps=0.005, c=(2,1))\nr=5, k=10, delta=2',
        save_path=save_path,
        n_frames_max=120,
        static_frame_times=[0.3, 0.7, 1.2, 1.8],
        static_frame_dir='notebooks/frames',
    )


def run_fdm1_2d(save_path='notebooks/movie_2d_fdm1.gif'):
    print("\n=== FDM1 2D field movie (sanity) ===")
    grid_size = 30
    A, _, _ = build_fdm1_problem(grid_size=grid_size, m=3, p=3)
    n = A.shape[0]

    # Localized B at (0.4, 0.4), C at (0.6, 0.6)
    B = make_gaussian_columns(grid_size, [(0.4, 0.4)], width=0.06)
    C = make_gaussian_columns(grid_size, [(0.6, 0.6)], width=0.06).T

    print(f"  n = {n}, B shape = {B.shape}, C shape = {C.shape}")

    kk, rr = 10, 5

    print("  LR-ADI...")
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
    print(f"  ADI ranks: P={adi_P['rank_Z']}, Q={adi_Q['rank_Z']}")
    if adi_P['rank_Z'] < kk or adi_Q['rank_Z'] < kk:
        kk = min(adi_P['rank_Z'], adi_Q['rank_Z'])
        print(f"  Adjusted kk = {kk}")

    bt = build_bt_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
    print(f"  BT margin = {bt['margin']:.3f}")

    new = build_new_rom_with_basis(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta=2.0)
    print(f"  New margin = {new['margin']:.3f}  (expected: same as BT)")

    # Sharp Gaussian pulse
    t_pulse = 0.02
    sigma_pulse = 0.01
    def u_func(t):
        return np.array([np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))])

    T = 0.15
    dt = 0.0005
    times = np.arange(0, T + dt, dt)

    print(f"  Simulating FOM ({len(times)} steps)...")
    x_fom = simulate_fom_states(A, B, u_func, times)
    print(f"  Simulating BT ROM...")
    z_bt = simulate_rom_states(bt['A_r'], bt['B_r'], u_func, times)
    x_bt = z_bt @ bt['U_recon'].T
    print(f"  Simulating new ROM...")
    z_new = simulate_rom_states(new['A_r'], new['B_r'], u_func, times)
    x_new = z_new @ new['U_recon'].T

    animate_2d_fields(
        grid_size, times, x_fom, x_bt, x_new,
        bt['margin'], new['margin'],
        title_prefix='FDM1 symmetric diffusion\nr=5, sanity check',
        save_path=save_path,
        n_frames_max=100,
        static_frame_times=[0.02, 0.05, 0.10],
        static_frame_dir='notebooks/frames',
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', default='both',
                         choices=['convdiff', 'fdm1', 'both'])
    args = parser.parse_args()

    if args.benchmark in ('convdiff', 'both'):
        run_convdiff_2d()
    if args.benchmark in ('fdm1', 'both'):
        run_fdm1_2d()

    print("\nAll 2D movies written.")
