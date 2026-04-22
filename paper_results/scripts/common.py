"""Shared utilities for paper experiment scripts."""
import os
import sys
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from scipy import linalg as la

from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.convdiff_problem import build_convdiff_problem
from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src.problems import build_fdm1_problem
from src_small.stability_experiment import optimize_XY_stability
from src_direct_h2.direct_optimizer import bt_warm_start


# Default frequency grid — wide enough for the 1D and 2D benchmarks studied
FREQS = np.logspace(-1, 3, 200)


# ---------------------------------------------------------------------------
# Benchmark wrappers
# ---------------------------------------------------------------------------

def benchmark_2d_convdiff():
    """R1 benchmark. n=900, nonsymmetric under-saturated at k=10, r=5."""
    A, B, C = build_convdiff_problem(grid_size=30, epsilon=0.005,
                                       c1=2.0, c2=1.0, m=3, p=3)
    return A, B, C


def benchmark_1d_convdiff():
    """R2/R3 benchmark. n=100, nonsymmetric."""
    A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
    return A, B, C


def benchmark_fdm1():
    """R4 benchmark. n=900, symmetric SPD."""
    A, B, C = build_fdm1_problem(grid_size=30, m=3, p=3)
    return A, B, C


# ---------------------------------------------------------------------------
# Factor computation
# ---------------------------------------------------------------------------

def compute_factors(A, B, C, k, adi_tau=1e-8, adi_jmax=150):
    """Compute LR-ADI factors of P, Q and truncate to rank k."""
    adi_P = run_strategy('W-shift', A, B, tau=adi_tau, jmax=adi_jmax)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=adi_tau, jmax=adi_jmax)
    R = truncate_factor(adi_P['Z'], k=k)
    S = truncate_factor(adi_Q['Z'], k=k)
    return R, S


# ---------------------------------------------------------------------------
# Method wrappers
# ---------------------------------------------------------------------------

def bt_rom(A, B, C, R, S, r):
    """Standard BT ROM."""
    D_full = np.zeros((C.shape[0], B.shape[1]))
    A_r, B_r, C_r, _, _ = build_rom_from_adi(A, B, C, D_full, R, S, r)
    return A_r, B_r, C_r


def method_rom(A, B, C, R, S, r, nu=1.0, delta=2.0, maxiter=500):
    """Our small-space postprocessing method starting from BT warm start.

    Uses direct bt_warm_start (no re-truncation) so that X0, Y0 are the
    exact BT warm start within the given factor space.
    """
    X0, Y0 = bt_warm_start(R, S, r)
    res = optimize_XY_stability(
        R, S, A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=nu, delta=delta, maxiter=maxiter,
    )
    return res['A_r'], res['B_r'], res['C_r'], res


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate_rom(A, B, C, A_r, B_r, C_r, freqs=None, G_cache=None):
    """Peak TF error, stability margin, eigenvalues."""
    if freqs is None:
        freqs = FREQS
    D_full = np.zeros((C.shape[0], B.shape[1]))
    err, G_cache_out = transfer_function_error(
        A, B, C, D_full, A_r, B_r, C_r, D_full, freqs,
        G_full_cache=G_cache,
    )
    eig = np.linalg.eigvals(A_r)
    return {
        'tf_curve': err,
        'peak_tf': float(np.max(err)),
        'margin': float(-max(eig.real)),
        'stable': bool(all(eig.real < 0)),
        'eigenvalues': eig,
        'G_cache': G_cache_out,
    }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(PAPER_ROOT, 'data')
FIG_DIR = os.path.join(PAPER_ROOT, 'figures')
TAB_DIR = os.path.join(PAPER_ROOT, 'tables')
MOV_DIR = os.path.join(PAPER_ROOT, 'movies')

for d in [DATA_DIR, FIG_DIR, TAB_DIR, MOV_DIR]:
    os.makedirs(d, exist_ok=True)


def save_json(name, obj):
    """Serialize dict (dropping ndarrays for brevity — they go elsewhere)."""
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer, np.floating, np.bool_)):
            return o.item()
        return str(o)
    path = os.path.join(DATA_DIR, name + '.json')
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=default)
    print(f'  saved {path}')
