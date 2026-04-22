"""
Gradient verification for the direct-H2 objective and stability penalty.

Tests:
  1. FD check on a small random stable system (analytic vs numerical).
  2. Check H2 objective = 0 when A_r, B_r, C_r exactly match FOM at r = n.
  3. Stability penalty vanishes at a clearly-stable baseline.

Run: python notebooks_direct_h2/verify_gradients.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from scipy import linalg as la

from src_direct_h2.h2_objective import (
    compute_fom_tf, trapezoid_weights, eval_h2_sampled,
)
from src_direct_h2.stability_penalty import eval_stability_penalty
from src_direct_h2.direct_optimizer import (
    precompute_small_ops, bt_warm_start, check_gradient_fd,
    eval_direct_h2_objective,
)


np.random.seed(0)


# ---------------------------------------------------------------------------
# Test 1: small random stable system, FD check
# ---------------------------------------------------------------------------

print("=" * 80)
print("TEST 1: FD gradient check on small random stable system")
print("=" * 80)

n = 12
m = 2
p = 2

# Build a stable A
M = np.random.randn(n, n)
A_full = -(M @ M.T + 2 * np.eye(n))   # guaranteed stable
B_full = np.random.randn(n, m)
C_full = np.random.randn(p, n)

# Take R, S random (no Lyapunov required for the gradient check)
kc = 6
ko = 6
R = np.random.randn(n, kc)
S = np.random.randn(n, ko)

r = 3
A_small, B_small, C_small = precompute_small_ops(A_full, B_full, C_full, R, S)

# Initialize X, Y at random (perturbed BT)
X0, Y0 = bt_warm_start(R, S, r)
X_test = X0 + 0.1 * np.random.randn(*X0.shape)
Y_test = Y0 + 0.1 * np.random.randn(*Y0.shape)

freqs = np.logspace(-1, 2, 40)
G_fom = compute_fom_tf(A_full, B_full, C_full, np.zeros((p, m)), freqs)
weights = trapezoid_weights(freqs)

for delta in [0.0, 0.5, 1.0]:
    for kappa in [0.0, 1.0]:
        err_X, err_Y = check_gradient_fd(
            X_test, Y_test, A_small, B_small, C_small,
            freqs, G_fom, weights, kappa, delta, eps=1e-6,
        )
        status = "[PASS]" if max(err_X, err_Y) < 1e-5 else "[FAIL]"
        print(f"  kappa={kappa}, delta={delta}: "
              f"err_X = {err_X:.2e}, err_Y = {err_Y:.2e}  {status}")


# ---------------------------------------------------------------------------
# Test 2: H2 = 0 at exact reproduction (r = n case)
# ---------------------------------------------------------------------------

print("\n" + "=" * 80)
print("TEST 2: H2 error vanishes when ROM exactly reproduces FOM")
print("=" * 80)

# Set R = S = I (identity factor space), r = n
R_full = np.eye(n)
S_full = np.eye(n)
A_small_id, B_small_id, C_small_id = precompute_small_ops(
    A_full, B_full, C_full, R_full, S_full,
)
X_id = np.eye(n)
Y_id = np.eye(n)

f_h2, _, _ = eval_h2_sampled(
    A_small_id, B_small_id, C_small_id, X_id, Y_id,
    freqs, G_fom, weights,
)
print(f"  At X = Y = I_n (exact reproduction): f_h2 = {f_h2:.3e}")
print(f"  Expected: ~ 0 (machine precision)  "
      f"{'[PASS]' if f_h2 < 1e-18 else '[CHECK]'}")


# ---------------------------------------------------------------------------
# Test 3: stability penalty vanishes on clearly stable A_r
# ---------------------------------------------------------------------------

print("\n" + "=" * 80)
print("TEST 3: stability penalty on known-stable matrices")
print("=" * 80)

A_r_stable = -np.diag([1.0, 2.0, 3.0])
for delta in [0.0, 0.5, 0.99]:
    f_stab, _, diag = eval_stability_penalty(A_r_stable, delta, return_diag=True)
    print(f"  diag(-1,-2,-3), delta={delta}: f_stab={f_stab:.3e}, "
          f"alpha={diag['alpha']:.3f}")

# Unstable case
A_r_unstable = np.diag([0.5, -1.0, -2.0])   # one positive eigenvalue
f_stab, _, diag = eval_stability_penalty(A_r_unstable, 0.0, return_diag=True)
print(f"  diag(0.5,-1,-2), delta=0: f_stab={f_stab:.3e}, "
      f"alpha={diag['alpha']:.3f} (expect ~0.25)")


# ---------------------------------------------------------------------------
# Test 4: convergence sanity — can the optimizer reduce J?
# ---------------------------------------------------------------------------

print("\n" + "=" * 80)
print("TEST 4: small-problem optimization run")
print("=" * 80)

from src_direct_h2.direct_optimizer import optimize_direct_h2

# Use LR-ADI-like factors: not needed — use random R, S as factor spaces
# and verify the optimizer reduces J relative to BT warm start.
res = optimize_direct_h2(
    A_full, B_full, C_full, R, S, r, freqs,
    kappa=1.0, delta=0.2, maxiter=200,
)

# Compare to BT warm start
X_bt, Y_bt = bt_warm_start(R, S, r)
J_bt, _, _, diag_bt = eval_direct_h2_objective(
    X_bt, Y_bt, res['A_small'], res['B_small'], res['C_small'],
    freqs, res['G_fom_cache'], res['weights'], 1.0, 0.2,
)
print(f"  J at BT warm start:      {J_bt:.4e}  (alpha={diag_bt['alpha']:.3f})")
print(f"  J after optimization:    {res['J_final']:.4e}  "
      f"(alpha={res['alpha']:.3f})")
print(f"  Stable: {res['stable']}, margin = {res['margin']:.3f}, "
      f"nfev = {res['nfev']}")
improve = (J_bt - res['J_final']) / J_bt * 100
print(f"  Relative J reduction: {improve:.1f}%")

print("\nAll tests complete.")
