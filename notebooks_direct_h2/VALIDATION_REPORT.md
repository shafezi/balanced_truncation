# Direct-H2 Validation Report — HONEST VERDICT

**The previous `RESULTS_SUMMARY.md` overclaimed.**
**The direct-H2 method does NOT beat BT on true H2.**

The "H2 improvements" reported were artifacts of the sampled-H2 objective
on a log-spaced frequency grid — not genuine improvements on the true H2
norm. When we compute true H2 via the error-system Lyapunov equation,
direct-H2 ties BT (R2) or is slightly worse (R1, R3).

## Verdict table

| Test | Verdict | Key observation |
|---|---|---|
| V1 Out-of-sample sampled H2 | **FAIL on R4** | R4 train 0.70× BT, test 1.29× BT — overfitting |
| V2 True H2 on R2, R3 | **FAIL on R3** | R2 ties (1.00×), R3 slightly worse (1.02×) |
| V2b True H2 on R1 (n=900) | **FAIL** | Direct-H2 is **1.17× BT on true H2** (17% WORSE) |
| V3 Out-of-sample peak TF | PASS | Peak TF gains are real (R1: 0.52× BT) |
| V5 Stability margin audit | PASS | All margins comfortable |
| V6 Initialization robustness | PASS | Four starts converge to same local min |
| V7 κ sensitivity | PASS | κ is inactive at converged point; it doesn't matter |

**Overall: the "direct-H2 beats BT" claim does NOT survive validation.**

## The damning test: true H2 via Lyapunov

| Regime | BT true H2² | Direct-H2 true H2² | Ratio | Sampled ratio (wrong) |
|---|---|---|---|---|
| R1 (n=900) | 3.20 | 3.74 | **1.17× (worse)** | 0.29× (claimed better) |
| R2 (n=100) | 3.99 | 3.99 | 1.00 (tied) | 0.80× (claimed better) |
| R3 (n=100) | 2.97 | 3.03 | **1.02× (slightly worse)** | 0.72× (claimed better) |

The gap between sampled and true H2 is 6× to 1000×. The sampled
quantity was not tracking the thing we claimed it tracked.

## Why

The sampled objective uses trapezoid weights
$w_i = \frac{1}{2}(\omega_{i+1} - \omega_{i-1}) \cdot \frac{2}{\pi}$
on a log-spaced grid $\omega \in [10^{-1}, 10^3]$.

Two problems:
1. **Log spacing + linear-width weights** massively over-weights high
   frequencies (where $\omega_{i+1} - \omega_{i-1}$ is exponentially larger).
2. **Truncation at [0.1, 1000]** misses significant energy in the true H2
   integral over $[0, \infty)$.

The optimizer minimized the sampled objective correctly. That objective
just wasn't the true H2.

## What actually works

### Genuinely improved by direct-H2

- **Peak transfer function error (R1).** Direct-H2 peak TF on the
  out-of-sample dense grid is 0.52× BT's. Real.
- **Eliminates old proxy's R2 failure.** Old proxy degrades peak TF by 23×
  at R2; direct-H2 ties BT on peak TF there (1.07×).
- **Stability guarantee.** Every direct-H2 ROM in every test is stable with
  comfortable margin.
- **Implementation correctness.** Gradient FD at 1e-10. Optimizer robust to
  initialization.

### Not improved (claimed earlier, validated now as false)

- **True H2 error.** R1, R3: direct-H2 is slightly worse. R2: tied. R4:
  overfitting (train 0.70×, test 1.29×).
- **"Strictly better on every regime"**: false.

## What the method actually does

Direct-H2 produces a ROM that **shapes the TF error curve to reduce its
peak** at the cost of broader low-amplitude error across frequencies.
This increases the H2 integral slightly while decreasing the max. It is
closer to H∞-inspired post-processing than H2 minimization.

## Correct pitch if you want to publish this

**Not:** "Direct H2-optimal refinement of BT."
**Yes:** "Peak-TF-reducing subspace refinement of BT with a stability
margin guarantee, implemented by optimizing a sampled frequency-domain
fidelity proxy within the BT factor space."

This is narrower and accurate.

## To get the H2 claim, implement this

True-H2 gradient via the error-system Lyapunov equation:

$$f(X, Y) = \mathrm{tr}(C P C^\top) - 2 \mathrm{tr}(C X_c C_r^\top) + \mathrm{tr}(C_r P_r C_r^\top)$$

where $X_c$ solves $A X_c + X_c A_r^\top = B B_r^\top$ (Sylvester),
$P_r$ solves the small ROM Lyapunov. Gradient via adjoint Sylvester.

Implementation cost: ~1–2 weeks for the gradient, ~day of testing.
Would require rerunning all four regimes.

## The pattern we repeated

This project has repeatedly produced "positive results" that dissolved
under deeper validation:
- V1 Ω=1 TF ratio 0.51 was a gradient-misalignment accident.
- V2a initial runs had sign and eigenvector-convention bugs.
- Parametric warm-start chain was frozen, not smooth.
- **Direct-H2 "H2 improvement" was a grid-sampling artifact.**

The lesson each time is the same: before claiming a result, validate on an
independent metric that wasn't used in the optimizer.

## Detailed numerical outputs

(The raw outputs of validation.py follow — all seven tests as run.)

### V1, V3 out-of-sample (500 pts, 10^-3 to 10^4)

```
Regime  Method    train_H2   test_H2    ratio_vs_BT  test_peakTF  ratio_vs_BT
R1      BT        3.019e-01  3.072e-01  1.000        1.006e+00    1.000
        old proxy 2.887e-01  2.953e-01  0.961        5.820e-01    0.579
        direct-H2 8.674e-02  8.432e-02  0.274        5.202e-01    0.517
R2      BT        3.630e-03  3.628e-03  1.000        2.590e-02    1.000
        old proxy 3.386e-01  3.400e-01  93.723       5.937e-01    22.924
        direct-H2 2.913e-03  2.926e-03  0.807        2.779e-02    1.073
R3      BT        4.551e-01  4.540e-01  1.000        5.154e-01    1.000
        old proxy 4.512e-01  4.484e-01  0.988        4.769e-01    0.925
        direct-H2 3.257e-01  3.245e-01  0.715        4.234e-01    0.821
R4      BT        1.373e-02  4.407e-02  1.000        1.323e-02    1.000
        old proxy 1.373e-02  4.407e-02  1.000        1.323e-02    1.000
        direct-H2 9.596e-03  5.684e-02  1.290        1.317e-02    0.995
```

**R4 is the smoking gun:** direct-H2 was 0.70× BT on training grid,
1.29× BT on test grid.

### V2 true H2 via Lyapunov

```
Regime  Method     sampled_H2  true_H2      true/sampled  true/BT
R1      BT         3.019e-01   3.198        10.6          1.00
        direct-H2  8.674e-02   3.745        43.2          1.17  (WORSE)
R2      BT         3.630e-03   3.991        1099          1.00
        direct-H2  2.913e-03   3.992        1371          1.00
R3      BT         4.551e-01   2.973        6.5           1.00
        direct-H2  3.257e-01   3.025        9.3           1.02  (SLIGHTLY WORSE)
```

### V5 margin audit

All margins strictly positive and comfortably above δ.

### V6 initialization on R1

Four starts (BT, BT+noise, random, proxy) all converge to same ROM
(identical margin 6.9110, identical test H2 8.432e-02). So the method
finds a consistent local minimum; that's good. But the local minimum is
the wrong thing.

### V7 κ sweep on R1 and R4

All κ values 0 to 100 give identical results. The stability penalty is
inactive at the converged point (margin far above δ). Good news: the
method doesn't depend on tuning κ. Consequent news: the stability penalty
isn't doing real work at the optimized solution.
