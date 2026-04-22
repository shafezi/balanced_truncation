# Table 2: Projection diagnostics — optimizer output is subspace-equivalent to exact balance

For the 2D conv-diff benchmark, $k=10$, $r=5$. Optimizer's $(X, Y)$ projected back to exact BT balance via SVD of $X^\top H Y$.

| Point | Peak TF | Margin | $\|W^\top U - I\|_F$ | diag($W^\top P W$) rel | match rel |
|---|---:|---:|---:|---:|---:|
| BT | 9.7775e-01 | 1.2325 | 3.48e-15 | 0.0000 | 0.0000 |
| Optimizer | 5.8204e-01 | 4.9982 | 6.03e-09 | 0.0000 | 0.0000 |
| Projected to exact balance | 5.8204e-01 | 4.9982 | 7.92e-15 | 0.4510 | 0.0000 |

The optimizer and projected points produce essentially the same ROM (identical peak TF and margin), with the projected point satisfying BT balance **exactly**. The improvement is therefore from the chosen **subspace**, not from relaxation of BT conditions.
