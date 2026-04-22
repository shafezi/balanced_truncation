# Paper Results Bundle

All figures, tables, movies, and data needed for the paper. Reproducible via `python paper_results/scripts/run_all.py` (13 seconds wall-clock on the full run).

## Paper thesis

> *BT's top-r singular-subspace selection is optimal for the H∞ error bound $2\sum_{i>r}\sigma_i$, but not always for actual ROM quality. In specific regimes, alternative (near-)balanced subspaces within the same factor space col(R) × col(S) produce measurably better ROMs. A small-space optimization framework over $(X, Y)$ where $U = RY$, $W = SX$ makes these subspaces computable, with stability margin as a safety mechanism.*

## Mapping to paper sections

| Paper element | File(s) |
|---|---|
| **§1 Teaser figure** | `figures/fig01_teaser_2d_tf.png` |
| **§4 Gradient correctness** | `tables/tab05_gradient_fd_check.md` |
| **§5 Mechanism — subset enumeration** | `figures/fig02_subset_enumeration.png`, `tables/tab01_subset_ranking.md` |
| **§5 Mechanism — exact-balance projection** | `figures/fig03_projection_comparison.png`, `tables/tab02_projection_diagnostics.md` |
| **§6 R1 — main positive 2D case** | `figures/fig04_main_regime_tf.png`, `figures/fig05_main_regime_pareto.png`, `figures/fig06_main_regime_eigs.png`, `tables/tab03_main_regime_summary.md` |
| **§6 R2 — 1D small-r favorable** | `figures/fig07_small_r_tf.png`, entries in `tables/tab04_all_regimes_summary.md` |
| **§6 R3 — 1D saturated boundary** | `figures/fig08_saturated_tf.png`, entries in `tables/tab04_all_regimes_summary.md` |
| **§6 R4 — FDM1 symmetric no-op** | `figures/fig09_fdm1_tf.png`, entries in `tables/tab04_all_regimes_summary.md` |
| **§6 rank-gap summary** | `figures/fig10_rank_gap_summary.png`, `tables/tab06_rank_gap_data.md` |
| **§6 four-regime comparison** | `tables/tab04_all_regimes_summary.md` |
| **Supplementary movies** | `movies/movie_1d_output.gif`, `movies/movie_2d_field.gif` |

## Main headline numbers

| Regime | BT peak TF | Method peak TF | Ratio | BT margin | Method margin | Verdict |
|---|---|---|---|---|---|---|
| **R1** — 2D conv-diff, k=10, r=5 | 0.978 | **0.508** | **0.52** | 1.23 | **4.66** | method wins |
| **R2** — 1D r=2, k=3 | 0.515 | 0.418 | 0.81 | — | — | method wins |
| **R2** — 1D r=3, k=3 | 0.261 | 0.236 | 0.90 | — | — | method wins |
| **R3** — 1D saturated, r=5, k=10 | 0.0259 | 0.0259 | 1.00 | 6.09 | 6.09 | no-op |
| **R4** — FDM1, r=5, k=20 | 0.0132 | 0.0132 | 1.00 | 17.9 | 17.9 | no-op |

## Mechanism evidence (key for §5 of the paper)

1. **Subset enumeration (k=8, r=5, 56 subsets):** BT's top-r subset ranks 1/8 among stable discrete balanced subsets. **BT IS the best discrete subset.**
2. **Projection experiment (R1):** optimizer's output $(X^*, Y^*)$, when projected back to exact BT balance within its own subspace, produces an A_r **identical** to the optimizer's (peak TF 0.58 = 0.58). **The improvement is from the subspace, not from relaxing balance conditions.**

Together: the method finds a **continuous family** of near-balanced subspaces that extends beyond BT's discrete top-r choice. That's the mechanism.

## Folder layout

```
paper_results/
├── README.md                           # this file
├── figures/                            # 10 PNG + PDF pairs
├── tables/                             # 6 Markdown tables, ready for LaTeX paste
├── movies/                             # 2 supplementary GIFs
├── data/                               # 7 JSON dumps of raw results
└── scripts/
    ├── plot_style.py                   # shared styling
    ├── common.py                       # shared utilities
    ├── run_main_regime.py              # R1 experiment
    ├── run_subset_enum.py              # §5 mechanism
    ├── run_projection.py               # §5 mechanism
    ├── run_small_r.py                  # R2 experiment
    ├── run_saturated.py                # R3 experiment
    ├── run_fdm1.py                     # R4 experiment
    ├── run_rank_gap.py                 # rank-gap summary
    ├── make_tables.py                  # compile summary tables
    └── run_all.py                      # master runner
```

## Reproducibility

```bash
python paper_results/scripts/run_all.py
```

Expected wall time: ~15 seconds on modern hardware. All results regenerated from scratch using the code in `src/`, `src_small/`, and `src_direct_h2/`.

## Notes for the writing phase

- Headline metric: **peak TF error**, not H2. H2 turned out to be a dangerous metric (direct H2 optimization produces pathological ROMs — see validation work in `notebooks_direct_h2/` for background).
- Stability control ($\nu f_{\text{stab}}$ term) is a safety mechanism; the main point is the subspace selection.
- Frame the method as "BT refinement" not "new BT replacement" — the method starts from BT and only helps in specific regimes.
- The 2D case (R1) is the main positive example; the 1D small-r (R2) is the supporting evidence that the effect persists across geometries; R3 and R4 are the boundary cases that define the scope.
