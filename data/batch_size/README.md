# batch_size data

Self-contained inputs for `notebooks/batch_size/convergence_analysis.ipynb`
(batch-size / BO-convergence benchmark — the batch-schedule companion to
`priors_mean`).

Copied from the `mlde_prot` repo at
`notebooks/batch_size/results/bo/{ds}/`, produced by its `nextflow_bo` pipeline.
Only the nine datasets shared with `data/priors_mean/` are kept (SPG1, MTHR, OXDA
from the source are omitted).

## Layout

- `bo/{ds}/convergence_all_seeds.csv.gz` — per-evaluation trace,
  columns: `dataset, combo_label, seed, eval_idx, iteration, fitness_at_eval, best_so_far`.
- `bo/{ds}/results_all_seeds.csv` — per-run summary incl. `final_best`,
  `batch_size`, `n_iterations`, `n_init`, `alpha_trajectory`.

`combo_label` = `{method}_{batch_combo}` (15 conditions = 3 methods × 5 schedules),
25 seeds (42–66) each.

## Conditions

Methods: `alde_xgb_ucb` (one-hot + XGBoost + UCB), `blosum_eigen` (BLOSUM62 eigen +
Tanimoto GP + UCB), `plm_pca` (ESM-2 PCA + RBF GP + UCB).

Batch schedules (`n_init` + `n_iterations` × `batch_size` → total evals):

| schedule | layout | total |
|---|---|---|
| `iter3_batch24`  | 24 + 3×24  | 96  |
| `iter15_batch24` | 24 + 15×24 | 384 |
| `iter3_batch48`  | 48 + 3×48  | 192 |
| `iter3_batch96`  | 96 + 3×96  | 384 |
| `iter0_batch384` | random 384 (no BO) | 384 |

Note: `iter0_batch384` has a single BO iteration (0), so it has no best-so-far
convergence curve and is excluded from the AUC metric.

## Datasets (9)

`a4d664` (A4D664_9INFA), `f7ybw8` (F7YBW8_MESOW), `cbs` (CBS_HUMAN),
`ccr5` (CCR5_HUMAN), `msh2` (MSH2_HUMAN), `grb2` (GRB2_HUMAN),
`ncap` (NCAP_I34A1), `rask` (RASK_HUMAN), `phot` (PHOT_CHLRE / CreiLOV).

Fitness is min–max normalised per dataset using the observed `best_so_far` range
(no external ProteinGym oracle files are shipped).
