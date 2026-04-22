# Table 4: All regimes — BT vs method

| Regime | $n$ | $k$ | $r$ | BT peak TF | Method peak TF | Peak TF ratio | BT margin | Method margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1: 2D conv-diff (under-saturated) | 900 | 10 | 5 | 9.7775e-01 | 5.0804e-01 | 0.520 | 1.232 | 4.658 |
| R2: 1D conv-diff (small $r$, $r=2$, $k=3$) | 100 | 3 | 2 | 5.1551e-01 | 4.1820e-01 | 0.811 | 1.548 | 1.775 |
| R2: 1D conv-diff (small $r$, $r=3$, $k=3$) | 100 | 3 | 3 | 2.6091e-01 | 2.3573e-01 | 0.903 | 7.087 | 7.788 |
| R3: 1D conv-diff (saturated, $r=5$) | 100 | 10 | 5 | 2.5916e-02 | 2.5916e-02 | 1.000 | 6.091 | 6.091 |
| R4: FDM1 symmetric (no-op) | 900 | 20 | 5 | 1.3234e-02 | 1.3234e-02 | 1.000 | 17.933 | 17.933 |

**Regimes where method helps**: R1 (2D under-saturated) and R2 (1D small-$r$) — ratio below 1.
**Boundary cases**: R3 (saturated, method near-identity) and R4 (symmetric, method exactly identity).
