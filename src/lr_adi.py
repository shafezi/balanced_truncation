"""
Low-Rank ADI solver (Algorithm 2.1 from Benner, Kuerschner & Saak 2014)
with multiple shift strategies.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy import linalg as la
from scipy import optimize
from scipy import sparse
from scipy.sparse import linalg as spla

from .utils import (
    spectral_norm_gram,
    matrix_2norm,
    orth_basis,
    sanitize_shift_list,
    ensure_nonempty_shift_set,
    estimate_real_spectral_interval,
)


# ---------------------------------------------------------------------------
# Shifted solve cache
# ---------------------------------------------------------------------------

class ShiftedSolveCache:
    def __init__(self, A):
        self.A = A.tocsc()
        self.n = A.shape[0]
        self.I = sparse.eye(self.n, format="csc")
        self.lu = {}

    @staticmethod
    def _key(alpha):
        return (round(float(np.real(alpha)), 14), round(float(np.imag(alpha)), 14))

    def solve(self, alpha, RHS):
        alpha = complex(alpha)
        key = self._key(alpha)
        if key not in self.lu:
            M = (self.A + alpha * self.I).tocsc()
            self.lu[key] = spla.splu(M)

        if np.iscomplexobj(RHS) or abs(np.imag(alpha)) > 1e-14:
            rhs = np.asarray(RHS, dtype=np.complex128)
        else:
            rhs = np.asarray(RHS, dtype=np.float64)

        X = self.lu[key].solve(rhs)
        return X


# ---------------------------------------------------------------------------
# Arnoldi / spectral helpers
# ---------------------------------------------------------------------------

def arnoldi_ritz(matvec, n, k, v0, breakdown_tol=1e-13):
    v0 = np.asarray(v0).reshape(-1)
    beta = np.linalg.norm(v0)
    if beta == 0:
        raise ValueError("Arnoldi start vector must be nonzero.")

    V = np.zeros((n, k + 1), dtype=np.complex128)
    H = np.zeros((k + 1, k), dtype=np.complex128)
    V[:, 0] = v0 / beta

    m = 0
    for j in range(k):
        w = np.asarray(matvec(V[:, j]), dtype=np.complex128)
        for i in range(j + 1):
            hij = np.vdot(V[:, i], w)
            H[i, j] = hij
            w -= hij * V[:, i]

        hn = np.linalg.norm(w)
        H[j + 1, j] = hn
        m = j + 1
        if hn < breakdown_tol:
            break

    Hm = H[:m, :m]
    if Hm.size == 0:
        return np.array([], dtype=np.complex128)
    return la.eigvals(Hm)


def estimate_candidate_eigs(A, B, k_plus, k_minus):
    """Build Ritz/inverse-Ritz candidates for shift selection."""
    n, m = B.shape
    v0 = B @ np.ones(m)

    ritz_plus = arnoldi_ritz(lambda x: A @ x, n=n, k=k_plus, v0=v0)

    luA = spla.splu(A.tocsc())
    ritz_inv = arnoldi_ritz(lambda x: luA.solve(np.asarray(x).real), n=n, k=k_minus, v0=v0)

    inv_back = []
    for z in ritz_inv:
        if abs(z) > 1e-14:
            inv_back.append(1.0 / z)

    candidates = np.concatenate([ritz_plus, np.asarray(inv_back, dtype=np.complex128)])
    candidates = sanitize_shift_list(candidates)
    return candidates


# ---------------------------------------------------------------------------
# Shift strategies
# ---------------------------------------------------------------------------

def penzl_heuristic_shifts(A, B, J=10, k_plus=20, k_minus=20,
                           lam_min_est=None, lam_max_est=None):
    """Approximate Penzl heuristic: greedy rational-minimax from Ritz candidates."""
    if lam_min_est is None or lam_max_est is None:
        lam_min_est, lam_max_est = estimate_real_spectral_interval(A)

    t0 = time.perf_counter()
    candidates = estimate_candidate_eigs(A, B, k_plus=k_plus, k_minus=k_minus)
    candidates = ensure_nonempty_shift_set(candidates, lam_min_est, lam_max_est, count=max(J, 8))

    grid = np.asarray(candidates, dtype=np.complex128)
    selected = []
    rvals = np.ones(grid.shape[0], dtype=np.complex128)
    available = list(candidates)

    for _ in range(J):
        best_alpha = None
        best_metric = np.inf
        best_r = None

        for alpha in available:
            denom = alpha + grid
            if np.min(np.abs(denom)) < 1e-14:
                continue
            new_r = rvals * ((alpha - grid) / denom)
            metric = float(np.max(np.abs(new_r)))
            if metric < best_metric:
                best_metric = metric
                best_alpha = alpha
                best_r = new_r

        if best_alpha is None:
            break

        selected.append(best_alpha)
        rvals = best_r

        idx = int(np.argmin(np.abs(np.asarray(available) - best_alpha)))
        available.pop(idx)
        if len(available) == 0:
            available = list(candidates)

    if len(selected) < J:
        lo = max(abs(lam_max_est), 1e-6)
        hi = max(abs(lam_min_est), lo * 10)
        extra = -np.exp(np.linspace(np.log(lo), np.log(hi), J - len(selected)))
        selected.extend([complex(x, 0.0) for x in extra])

    elapsed = time.perf_counter() - t0
    meta = {"candidate_count": len(candidates), "J": J, "k_plus": k_plus, "k_minus": k_minus}
    return selected[:J], elapsed, meta


def approximate_wachspress_shifts(A, B, eps=1e-10, k_plus=10, k_minus=10, J=13,
                                  lam_min_est=None, lam_max_est=None):
    """Approximate Wachspress strategy (real-spectrum surrogate)."""
    if lam_min_est is None or lam_max_est is None:
        lam_min_est, lam_max_est = estimate_real_spectral_interval(A)

    t0 = time.perf_counter()
    candidates = estimate_candidate_eigs(A, B, k_plus=k_plus, k_minus=k_minus)
    candidates = ensure_nonempty_shift_set(candidates, lam_min_est, lam_max_est, count=max(J, 8))

    c = np.asarray(candidates, dtype=np.complex128)
    a = float(np.min(np.real(c)))
    b = float(np.max(np.real(c)))
    phi = float(np.max(np.arctan2(np.abs(np.imag(c)), np.maximum(np.abs(np.real(c)), 1e-15))))

    abs_small = max(abs(b), 1e-8)
    abs_large = max(abs(a), abs_small * 1.01)
    t = (np.arange(1, J + 1) - 0.5) / J
    s = 0.5 * (1.0 - np.cos(np.pi * t))
    mags = abs_small * (abs_large / abs_small) ** s
    shifts = [complex(-x, 0.0) for x in mags]

    elapsed = time.perf_counter() - t0
    meta = {"a_est": a, "b_est": b, "phi_est": phi, "eps": eps, "J": J, "k_plus": k_plus, "k_minus": k_minus}
    return shifts, elapsed, meta


def irka_shifts(A, B, J=30, tol=1e-3, max_outer=20, seed=0,
                lam_min_est=None, lam_max_est=None):
    """Practical IRKA-like shift generation (for E=I, C=B^T)."""
    if lam_min_est is None or lam_max_est is None:
        lam_min_est, lam_max_est = estimate_real_spectral_interval(A)

    t0 = time.perf_counter()
    n, m = B.shape
    bvec = B @ np.ones(m)

    lo = max(abs(lam_max_est), 1e-6)
    hi = max(abs(lam_min_est), lo * 10)
    rng = np.random.default_rng(seed)
    logs = rng.uniform(np.log(lo), np.log(hi), size=J)
    shifts = -np.exp(logs)
    shifts = np.sort(shifts)

    cache = ShiftedSolveCache(A)
    rel_hist = []

    for _ in range(max_outer):
        V = np.zeros((n, J), dtype=np.float64)
        for i, alpha in enumerate(shifts):
            vi = cache.solve(alpha, bvec[:, None]).real.reshape(-1)
            V[:, i] = vi

        Q, _ = np.linalg.qr(V, mode="reduced")
        Ar = Q.T @ (A @ Q)
        poles = np.linalg.eigvals(Ar)

        new_shifts = np.sort(np.real(poles))
        new_shifts = np.where(new_shifts < -1e-10, new_shifts, -np.abs(new_shifts) - 1e-8)

        rel = np.linalg.norm(new_shifts - shifts) / max(np.linalg.norm(shifts), 1e-12)
        rel_hist.append(float(rel))
        shifts = new_shifts
        if rel < tol:
            break

    elapsed = time.perf_counter() - t0
    meta = {
        "outer_iterations": len(rel_hist),
        "final_relative_shift_change": rel_hist[-1] if rel_hist else np.nan,
        "J": J, "tol": tol,
    }
    return [complex(x, 0.0) for x in shifts], elapsed, meta


# ---------------------------------------------------------------------------
# Shift generators (stateful, used by lr_adi)
# ---------------------------------------------------------------------------

@dataclass
class ShiftGeneratorBase:
    tshift: float = 0.0

    def next_shift(self, W, last_V, last_alpha, jiter):
        raise NotImplementedError


class CyclicShiftGenerator(ShiftGeneratorBase):
    def __init__(self, shifts, initial_tshift=0.0):
        super().__init__(tshift=float(initial_tshift))
        self.shifts = [complex(z) for z in shifts]
        self.idx = 0

    def next_shift(self, W, last_V, last_alpha, jiter):
        alpha = self.shifts[self.idx % len(self.shifts)]
        self.idx += 1
        return alpha


class ResidualMinShiftGenerator(ShiftGeneratorBase):
    def __init__(self, A, initial_shift=None, use_complex=True, nm_maxiter=45):
        super().__init__(tshift=0.0)
        self.A = A
        self.solve_cache = ShiftedSolveCache(A)
        self.use_complex = bool(use_complex)
        self.nm_maxiter = int(nm_maxiter)

        lam_min, lam_max = estimate_real_spectral_interval(A)
        self.nu_lo = 1.2 * lam_min
        self.nu_hi = 0.8 * lam_max
        if self.nu_hi >= -1e-10:
            self.nu_hi = -1e-10

        if initial_shift is None:
            initial_shift = -np.sqrt(max(abs(lam_min * lam_max), 1e-8))
        self.prev_shift = complex(initial_shift, 0.0)

    def _objective_real(self, nu, W):
        if nu >= -1e-12:
            return 1e30 + (nu + 1.0) ** 2
        V = self.solve_cache.solve(complex(nu, 0.0), W)
        W_new = W - 2.0 * nu * np.real(V)
        return float(la.norm(W_new, ord="fro"))

    def _objective_complex(self, x, W):
        nu, mu = float(x[0]), float(x[1])
        if nu >= -1e-12:
            return 1e30 + (nu + 1.0) ** 2 + mu * mu
        alpha = complex(nu, mu)
        V = self.solve_cache.solve(alpha, W)
        W_new = W - 2.0 * nu * V
        return float(la.norm(W_new, ord="fro"))

    def _real_fallback(self, W):
        res = optimize.minimize_scalar(
            lambda nu: self._objective_real(nu, W),
            bounds=(self.nu_lo, self.nu_hi),
            method="bounded",
            options={"maxiter": 60, "xatol": 1e-5},
        )
        nu = float(res.x)
        if nu >= -1e-12:
            nu = -abs(nu) - 1e-8
        return complex(nu, 0.0)

    def next_shift(self, W, last_V, last_alpha, jiter):
        t0 = time.perf_counter()

        if self.use_complex:
            x0 = np.array([np.real(self.prev_shift), np.imag(self.prev_shift)], dtype=float)
            res = optimize.minimize(
                fun=lambda x: self._objective_complex(x, W),
                x0=x0,
                method="Nelder-Mead",
                options={"maxiter": self.nm_maxiter, "xatol": 1e-4, "fatol": 1e-6},
            )

            if res.success and np.isfinite(res.fun):
                nu, mu = float(res.x[0]), float(res.x[1])
                if nu >= -1e-12:
                    alpha = self._real_fallback(W)
                else:
                    if abs(mu) < 1e-10:
                        mu = 0.0
                    alpha = complex(nu, mu)
            else:
                alpha = self._real_fallback(W)
        else:
            alpha = self._real_fallback(W)

        self.prev_shift = alpha
        self.tshift += time.perf_counter() - t0
        return alpha


class VShiftGenerator(ShiftGeneratorBase):
    def __init__(self, A, B, lam_min_est=None, lam_max_est=None):
        super().__init__(tshift=0.0)
        self.A = A
        self.current_set = []
        self.prev_set = []
        self.idx = 0

        if lam_min_est is None or lam_max_est is None:
            lam_min_est, lam_max_est = estimate_real_spectral_interval(A)
        self.lam_min_est = lam_min_est
        self.lam_max_est = lam_max_est

        t0 = time.perf_counter()
        Bhat = orth_basis(B)
        shifts = self._projected_shifts(Bhat)
        shifts = ensure_nonempty_shift_set(shifts, self.lam_min_est, self.lam_max_est,
                                           count=max(B.shape[1], 4))
        self.current_set = [complex(z) for z in shifts]
        self.prev_set = list(self.current_set)
        self.tshift += time.perf_counter() - t0

    def _projected_shifts(self, Q):
        if Q.shape[1] == 0:
            return []
        Ap = Q.conj().T @ (self.A @ Q)
        evals = la.eigvals(Ap)
        return sanitize_shift_list(evals)

    def _refresh_if_needed(self, W, last_V, last_alpha):
        if self.idx < len(self.current_set):
            return

        t0 = time.perf_counter()
        if last_V is None:
            new_set = list(self.prev_set)
        else:
            if last_alpha is not None and abs(np.imag(last_alpha)) > 1e-12:
                M = np.hstack([np.real(last_V), np.imag(last_V)])
            else:
                M = np.real(last_V)
            Vhat = orth_basis(M)
            new_set = self._projected_shifts(Vhat)
            if len(new_set) == 0:
                new_set = list(self.prev_set)

        new_set = ensure_nonempty_shift_set(new_set, self.lam_min_est, self.lam_max_est, count=4)
        self.current_set = [complex(z) for z in new_set]
        self.prev_set = list(self.current_set)
        self.idx = 0
        self.tshift += time.perf_counter() - t0

    def next_shift(self, W, last_V, last_alpha, jiter):
        self._refresh_if_needed(W, last_V, last_alpha)
        alpha = self.current_set[self.idx]
        self.idx += 1
        return alpha


class WShiftGenerator(ShiftGeneratorBase):
    def __init__(self, A, B, lam_min_est=None, lam_max_est=None):
        super().__init__(tshift=0.0)
        self.A = A
        self.current_set = []
        self.prev_set = []
        self.idx = 0

        if lam_min_est is None or lam_max_est is None:
            lam_min_est, lam_max_est = estimate_real_spectral_interval(A)
        self.lam_min_est = lam_min_est
        self.lam_max_est = lam_max_est

        t0 = time.perf_counter()
        Bhat = orth_basis(B)
        shifts = self._projected_shifts(Bhat)
        shifts = ensure_nonempty_shift_set(shifts, self.lam_min_est, self.lam_max_est,
                                           count=max(B.shape[1], 4))
        self.current_set = [complex(z) for z in shifts]
        self.prev_set = list(self.current_set)
        self.tshift += time.perf_counter() - t0

    def _projected_shifts(self, Q):
        if Q.shape[1] == 0:
            return []
        Ap = Q.conj().T @ (self.A @ Q)
        evals = la.eigvals(Ap)
        return sanitize_shift_list(evals)

    def _refresh_if_needed(self, W):
        if self.idx < len(self.current_set):
            return

        t0 = time.perf_counter()
        What = orth_basis(np.real(W))
        new_set = self._projected_shifts(What)
        if len(new_set) == 0:
            new_set = list(self.prev_set)

        new_set = ensure_nonempty_shift_set(new_set, self.lam_min_est, self.lam_max_est, count=4)
        self.current_set = [complex(z) for z in new_set]
        self.prev_set = list(self.current_set)
        self.idx = 0
        self.tshift += time.perf_counter() - t0

    def next_shift(self, W, last_V, last_alpha, jiter):
        self._refresh_if_needed(W)
        alpha = self.current_set[self.idx]
        self.idx += 1
        return alpha


# ---------------------------------------------------------------------------
# Core LR-ADI solver
# ---------------------------------------------------------------------------

def lr_adi(A, B, shift_generator, tau=1e-10, jmax=250):
    """
    Reformulated Real LR-ADI (Algorithm 2.1) for E=I.

    Returns
    -------
    Z : ndarray
        Low-rank factor such that X ~ Z Z^T.
    history : dict
        Iteration, residual, and cumulative time traces.
    stats : dict
        Timing and final metrics.
    """
    n, m = B.shape
    W = B.astype(np.float64, copy=True)
    Z_blocks = []

    B_gram_norm = spectral_norm_gram(B)
    B_norm = matrix_2norm(B)

    res_scaled = spectral_norm_gram(W) / B_gram_norm
    jiter = 0
    tADI = 0.0

    last_V = None
    last_alpha = None

    solve_cache = ShiftedSolveCache(A)

    history = {
        "iter": [0],
        "res_scaled": [res_scaled],
        "res_W_over_B": [matrix_2norm(W) / B_norm],
        "time_total": [float(shift_generator.tshift)],
        "time_adi_only": [0.0],
        "shift_used": [np.nan],
    }

    while res_scaled > tau and jiter < jmax:
        alpha = shift_generator.next_shift(W=W, last_V=last_V, last_alpha=last_alpha, jiter=jiter)

        if abs(np.imag(alpha)) > 1e-14 and (jiter + 2 > jmax):
            break
        if abs(np.imag(alpha)) <= 1e-14 and (jiter + 1 > jmax):
            break

        t0 = time.perf_counter()
        V = solve_cache.solve(alpha, W)

        if abs(np.imag(alpha)) < 1e-14:
            nu = float(np.real(alpha))
            if nu >= 0:
                nu = -abs(nu) - 1e-12

            W = np.real(W - 2.0 * nu * V)
            Z_blocks.append(np.sqrt(-2.0 * nu) * np.real(V))
            jiter += 1
        else:
            nu = float(np.real(alpha))
            mu = float(np.imag(alpha))
            if nu >= 0:
                nu = -abs(nu) - 1e-12
            if abs(mu) < 1e-14:
                mu = np.sign(mu) * 1e-14 if mu != 0 else 1e-14

            gamma = 2.0 * np.sqrt(-nu)
            delta = nu / mu
            Vr = np.real(V)
            Vi = np.imag(V)

            W = np.real(W + (gamma ** 2) * (Vr + delta * Vi))
            Z_blocks.append(gamma * (Vr + delta * Vi))
            Z_blocks.append(gamma * np.sqrt(delta * delta + 1.0) * Vi)
            jiter += 2

        tADI += time.perf_counter() - t0

        res_scaled = spectral_norm_gram(W) / B_gram_norm
        res_w = matrix_2norm(W) / B_norm

        history["iter"].append(jiter)
        history["res_scaled"].append(res_scaled)
        history["res_W_over_B"].append(res_w)
        history["time_total"].append(float(shift_generator.tshift + tADI))
        history["time_adi_only"].append(float(tADI))
        history["shift_used"].append(alpha)

        last_V = V
        last_alpha = alpha

    Z = np.hstack(Z_blocks) if len(Z_blocks) > 0 else np.zeros((n, 0))

    stats = {
        "tshift": float(shift_generator.tshift),
        "tADI": float(tADI),
        "ttotal": float(shift_generator.tshift + tADI),
        "jiter": int(jiter),
        "residual_scaled": float(res_scaled),
        "residual_W_over_B": float(history["res_W_over_B"][-1]),
        "converged": bool(res_scaled <= tau),
    }
    return Z, history, stats


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

STRATEGY_ORDER = [
    "heur(10,20,20)",
    "wachs(1e-10,10,10), J=13",
    "IRKA(30)",
    "res.min",
    "V-shifts",
    "W-shift",
]


def run_strategy(strategy_name, A, B, tau=1e-10, jmax=250):
    """Run LR-ADI with a named shift strategy. Returns a result dict with Z."""
    lam_min_est, lam_max_est = estimate_real_spectral_interval(A)

    if strategy_name == "heur(10,20,20)":
        shifts, tshift0, shift_meta = penzl_heuristic_shifts(
            A, B, J=10, k_plus=20, k_minus=20,
            lam_min_est=lam_min_est, lam_max_est=lam_max_est)
        generator = CyclicShiftGenerator(shifts, initial_tshift=tshift0)

    elif strategy_name == "wachs(1e-10,10,10), J=13":
        shifts, tshift0, shift_meta = approximate_wachspress_shifts(
            A, B, eps=1e-10, k_plus=10, k_minus=10, J=13,
            lam_min_est=lam_min_est, lam_max_est=lam_max_est)
        generator = CyclicShiftGenerator(shifts, initial_tshift=tshift0)

    elif strategy_name == "IRKA(30)":
        shifts, tshift0, shift_meta = irka_shifts(
            A, B, J=30, tol=1e-3, max_outer=20, seed=0,
            lam_min_est=lam_min_est, lam_max_est=lam_max_est)
        generator = CyclicShiftGenerator(shifts, initial_tshift=tshift0)

    elif strategy_name == "res.min":
        initial_guess = -np.sqrt(max(abs(lam_min_est * lam_max_est), 1e-8))
        generator = ResidualMinShiftGenerator(A, initial_shift=initial_guess, use_complex=True, nm_maxiter=40)
        shift_meta = {}

    elif strategy_name == "V-shifts":
        generator = VShiftGenerator(A, B, lam_min_est=lam_min_est, lam_max_est=lam_max_est)
        shift_meta = {}

    elif strategy_name == "W-shift":
        generator = WShiftGenerator(A, B, lam_min_est=lam_min_est, lam_max_est=lam_max_est)
        shift_meta = {}

    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    Z, history, stats = lr_adi(A, B, generator, tau=tau, jmax=jmax)

    result = {
        "strategy": strategy_name,
        "tshift": stats["tshift"],
        "tADI": stats["tADI"],
        "ttotal": stats["ttotal"],
        "jiter": stats["jiter"],
        "residual_scaled": stats["residual_scaled"],
        "residual_W_over_B": stats["residual_W_over_B"],
        "converged": stats["converged"],
        "rank_Z": Z.shape[1],
        "Z": Z,
        "history": history,
        "shift_meta": shift_meta,
    }
    return result
