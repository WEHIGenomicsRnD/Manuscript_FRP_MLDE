# baselines benchmark data (190 landscapes)

Self-contained inputs for `notebooks/benchmark/bo_baselines_pg.ipynb`: the active-learning
baselines benchmark (GP-based BO vs ensemble/non-GP methods vs random search) across the
shared set of 190 ProteinGym DMS landscapes.

`bo/` is written by `notebooks/benchmark/src/filter_baselines_190.py` (run 2026-12-21).
Unlike the other two simulation figures, this benchmark publishes already-stacked parquet
files, so the script copies them keeping only the shared landscape set
(`frp_mlde.data.vendor.selected_assays`) and writes one row group per assay. No value is
altered; the only change against the earlier 191-assay copy is that the rows of
`PIN1_HUMAN_Tsuboyama_2023_1I6C` are gone (verified row-for-row equal on the 190 kept
assays). That assay is excluded because the revised batch-size sweep cannot run it — see
`frp_mlde.data.vendor.SHARED_EXCLUSIONS` — so all three figures report on one set.

## Source

`<src>` = `/vast/projects/G000448_Protein_Design/Repos/mlde_prot/notebooks/features/baselines/results/bo`.
Digests of the two source files are in `bo/SOURCE_SHA256SUMS`; check them with
`sha256sum -c SOURCE_SHA256SUMS` run inside `<src>`.

| Copy | Source | Rows |
|---|---|---|
| `bo/results_all_seeds.parquet` | `<src>/results_all_seeds.parquet` | 26,600 |
| `bo/convergence_all_seeds.parquet` | `<src>/convergence_all_seeds.parquet` | 3,830,400 |

`oracle/` and `reference/` are the ProteinGym oracle and the `DMS_substitutions.csv`
reference table, shared by all three simulation figures so they normalise identically;
their provenance is in `../README.md`. They still carry the 191-assay superset: each
notebook selects the assays it reports on from its own results table, so the extra
directory is never read.

## Design

190 assays x 7 conditions x 20 seeds (42-61) = 26,600 campaigns, each 144 evaluations
(`batch_size = 24`, `n_iterations = 5`, `n_init = 24`), 3,830,400 evaluation rows.

Conditions: `alde_dnn_greedy`, `alde_dnn_ucb`, `alde_xgbens_greedy`, `alde_xgbens_ucb`,
`evolvepro_rf`, `plm_pca_rbf`, `random_baseline`.

Columns are as published by the pipeline: `results_all_seeds.parquet` has `dataset,
combo_label, encoder_name, kernel_name, batch_size, n_iterations, n_init, seed,
final_best, n_evaluations, alpha_trajectory`; `convergence_all_seeds.parquet` has
`dataset, combo_label, seed, eval_idx, iteration, fitness_at_eval, best_so_far`.
