# Current Stage Summary — State at the Start of the Direct-H2 Project

This memo records the status of the research line at the point when the
direct-objective project was started, so the earlier work can be recovered
for paper/thesis writing later.

## The original method (what "src_small" does)

Small-space postprocessing for first-order balanced truncation. Given a
system $(A, B, C)$ and low-rank factors $R, S$ from LR-ADI
($P \approx RR^\top$, $Q \approx SS^\top$), restrict the ROM bases to
$U = RY$, $W = SX$ and optimize only the small coordinates
$Y \in \mathbb{R}^{k_c \times r}$, $X \in \mathbb{R}^{k_o \times r}$.

The optimization objective was
$$J_{\text{old}}(X, Y) = \mu \, f_{\text{small}}(X, Y) + \nu \, f_{\text{stab}}(X, Y; \delta)$$

where
- $f_{\text{small}}$ measures distance from BT structural conditions
  (biorthogonality $X^\top H Y = I$, diagonal projected Gramians,
  Gramian matching).
- $f_{\text{stab}}$ is a soft penalty on stability margin. In the V1
  version it used $\sum_i \max(0, \lambda_i(\text{sym}(A_r)) + \delta)^2$;
  in V2a it was corrected to the direct spectral abscissa
  $\sum_i \max(0, \text{Re}\,\lambda_i(A_r) + \delta)^2$.

Core files:
- `src_small/penalty_small.py`
- `src_small/stability_experiment.py`
- `src_small/so_v2a_experiment.py`
- `src_small/balance_diagnostics.py`

## What worked

**Regime A — 2D nonsymmetric convection-diffusion, under-saturated BT.**
Benchmark: `build_convdiff_problem(grid_size=30, eps=0.005, c=(2,1))`, $k=10$, $r=5$.
- BT baseline: margin 1.23, peak TF 0.99.
- Old proxy method at $\nu = 10^{-6}$: margin ~5.03, **peak TF ratio 0.51**
  (better than BT in BOTH stability and TF error, apparently).
- Mechanism: stability penalty's misaligned gradient accidentally pushed
  the optimizer to a different balanced subspace with better TF error.
  The "favorable" outcome was structural (different subspace) but came
  via an incorrectly-aligned objective.

**Regime B — small $r$ on 1D nonsymmetric.**
$r = 2, 3$ on `build_convdiff_1d_problem(grid_size=100, eps=0.005, c=2.0)`.
- At $r=2$: margin +12% to +96%, TF ratio 0.92 to 1.01 depending on $k$.
  Genuine improvement.
- Same mechanism: BT under-saturated at small $r$, optimizer finds better
  subspaces than BT's default top-$r$ SVD.

## What didn't work / saturation

**Regime C — 1D nonsymmetric at $r = 5$.**
BT already near-optimal (peak TF ~0.026). Old proxy method activates its
penalty and **degrades TF by 15–100× for modest margin gains**. Boundary
failure mode.

**Regime D — symmetric FDM1 diffusion.**
BT's $\text{sym}(A_r)$ is negative definite at $r = 10$, so penalty is
inactive. Method reduces to BT identically. No harm, no benefit.

**Regime E — parametric ROM via warm-started chain.**
Chained small-space optimization across $\epsilon$ freezes in the first
local minimum and does not track the parameter. Forward/backward sweeps
end at different basins (hysteresis ~25%). TF quality 10–500× worse than
point-wise BT. Cheap parametric extension does not work.

## Second-order extension (V1, V2a)

**V1 (Galerkin, position-Gramian only):** infrastructure correct,
FO-BT destroys structure, PGG preserves it at machine precision. But
PGG is near-optimal for symmetric-SPD systems — V1 cannot improve it.

**V2a (direct spectral-abscissa penalty, gyroscopic benchmark):**
improves margin up to 25× on gyroscopic systems, but at TF cost
2.4–5×. Clean Pareto tradeoff, no domination.

## Key mechanism finding

Subset enumeration on the 2D k=8 benchmark and exact-balance projection
of the optimizer's output confirmed that:

1. The optimizer does NOT relax BT conditions. Its output projects
   back to exact balance without changing $A_r$.
2. The optimizer finds DIFFERENT balanced subspaces than BT's default.
3. These alternative subspaces are sometimes better in TF error —
   showing that BT's top-$r$ SVD choice is optimal for the H∞ error
   BOUND but not necessarily for the actual TF error.

## Why we are starting the direct-H2 project

The old objective ($f_{\text{small}} + \kappa f_{\text{stab}}$) is a
PROXY for what we actually care about (ROM fidelity + stability). The
results we got were a mix of:
- Genuine gains (under-saturated BT), found by accident when the
  misaligned gradient happened to point toward better TF.
- Spurious losses (saturated BT), when the penalty activated and the
  gradient pointed anywhere other than "stay at the near-optimal BT".

The direct-H2 project replaces the proxy with the real objective:
$$\min_{X, Y} \|G - G_r(X, Y)\|_{H_2}^2 + \kappa \, f_{\text{stab}}(A_r; \delta)$$

Expected outcomes (before implementation):

| Regime | Old method | Direct-H2 (predicted) |
|---|---|---|
| 2D under-saturated | TF ratio 0.51 (lucky) | TF ratio < 0.51 (by design) |
| 1D saturated | TF ratio 15–100× (degrades) | TF ratio ~1.0 (reduces to BT) |
| FDM1 symmetric | no-op | no-op |
| 1D small-r | TF ratio 0.9–1.0 | TF ratio < 1.0 (by design) |

The project is in `src_direct_h2/` and `notebooks_direct_h2/`.

## Important files for context

- `src_small/penalty_small.py` — old proxy-method `optimize_XY_stability`
- `src_small/stability_experiment.py` — old stability penalty
- `src_small/so_v2a_experiment.py` — corrected direct-abscissa penalty
- `notebooks/experiment_*.py` — many per-regime experiments
- `.claude/plans/binary-spinning-beaver.md` — plan file with the most
  recent research state before the direct-H2 project began.
