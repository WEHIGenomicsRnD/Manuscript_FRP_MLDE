# benchmark data

Self-contained inputs for `notebooks/benchmark/simple_convergence_analysis.ipynb`
(active-learning baselines benchmark: GP-based Bayesian Optimisation vs
ensemble/non-GP methods vs random search, across 10 ProteinGym fitness
landscapes).

Copied from the `mlde_prot` repo:

- `bo/{ds}/` — from `notebooks/features/baselines/results/bo/{ds}/`, produced by
  its `nextflow_bo` pipeline. Files unchanged.
- `oracle/{ds}/` — from ProteinGym `oracle.csv` files under
  `data/example/raw/proteingym/{FULL_NAME}/oracle.csv` (see `DATASET_ORACLE_INFO`
  in the source marimo notebook for the `{ds}` → `{FULL_NAME}` mapping). Trimmed
  to the `mutant, DMS_score` columns only (dropped `mutated_sequence` and
  `DMS_score_bin`, neither used by the notebook) and gzipped — shrinks the raw
  ~160MB down to ~5MB with no loss of information the notebook depends on.

## Layout

- `bo/{ds}/convergence_all_seeds.csv.gz` — per-evaluation trace, columns:
  `dataset, combo_label, seed, eval_idx, iteration, fitness_at_eval, best_so_far`.
- `bo/{ds}/results_all_seeds.csv` — per-run summary, columns: `dataset,
  combo_label, encoder_name, kernel_name, batch_size, n_iterations, n_init,
  seed, final_best, n_evaluations, alpha_trajectory`. 20 seeds (42-61) per
  condition; fixed `batch_size=24, n_iterations=5, n_init=24` (holdout budget
  144 evaluations).
- `oracle/{ds}/oracle.csv.gz` — full ProteinGym DMS landscape for that dataset,
  columns `mutant, DMS_score`. Used only for the true oracle min/max (fitness
  normalisation) and the landscape ridge plot (§0) — not joined against the BO
  results.

## Conditions (9 raw, 4 headline)

All 9 raw `combo_label` values are present in `bo/{ds}/results_all_seeds.csv`:
`random_baseline`, `plm_pca_rbf`, `plm_pca_beebo`, `evolvepro_rf`,
`evolvepro_ridge`, `alde_xgb_ucb`, `alde_xgb_greedy`, `alde_dnn_ucb`,
`prospero`.

The notebook's headline comparison (convergence curves, cumulative-mean
curves, and the pooled boxplots) filters this down to 4 conditions:
`random_baseline`, `plm_pca_rbf` (focal GP method), `evolvepro_rf`,
`alde_xgb_ucb`. The remaining 5 are still shown in the per-dataset bar chart
and the heatmaps (§4-7), which intentionally use the full condition set.

## Datasets (10)

`spg1` (SPG1_STRSG), `a4d664` (A4D664_9INFA), `f7ybw8` (F7YBW8_MESOW), `cbs`
(CBS_HUMAN), `ccr5` (CCR5_HUMAN), `msh2` (MSH2_HUMAN), `grb2` (GRB2_HUMAN),
`phot` (PHOT_CHLRE / CreiLOV), `ncap` (NCAP_I34A1), `rask` (RASK_HUMAN).
