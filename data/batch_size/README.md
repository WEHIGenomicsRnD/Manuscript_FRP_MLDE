# batch_size data

Two copies of the same fine batch-size sweep, at two scales:

- `bo/{ds}/` — the nine shared landscapes, 25 seeds, read by
  `notebooks/batch_size/convergence_analysis.ipynb`. Documented below.
- `finebatch_191/` — the full 191-landscape set, 10 seeds, read by
  `notebooks/batch_size/bo_batchsize_pg.ipynb`. Provenance in its own
  `README.md`; that notebook also reads the oracle from
  `../benchmark/baselines_191/`.

The rest of this file describes `bo/{ds}/` only.

Self-contained inputs for `notebooks/batch_size/convergence_analysis.ipynb`
(batch-size / BO-convergence benchmark — the batch-schedule companion to
`priors_mean`).

Copied from the `mlde_prot` repo at
`notebooks/batch_size/nextflow_bo_finebatch/results/bo/{ds}/`, produced by its
`nextflow_bo_finebatch` pipeline (a fork of the original `nextflow_bo`, isolated
scratch/output dirs — see `mlde_prot/notebooks/batch_size/HANDOVER_fine_batch_sweep.md`).
Only the nine datasets shared with `data/priors_mean/` are kept (SPG1, MTHR, OXDA
from the source are omitted).

**2026-07-05 update:** replaced with the `plm_pca`-only fine batch-size sweep
(11 schedules at a fixed 384-eval budget). This **drops** the earlier
`alde_xgb_ucb` / `blosum_eigen` method-comparison conditions and the two
non-matched-budget `plm_pca` points (`iter3_batch24` @ 96 evals,
`iter3_batch48` @ 192 evals) that are not part of the fixed-budget sweep. The
prior 15-condition data is recoverable from git history
(`git log -- data/batch_size/bo/`) if the method-comparison analysis is needed
again.

## Layout

- `bo/{ds}/convergence_all_seeds.csv.gz` — per-evaluation trace,
  columns: `dataset, combo_label, seed, eval_idx, iteration, fitness_at_eval, best_so_far`.
- `bo/{ds}/results_all_seeds.csv` — per-run summary incl. `final_best`,
  `batch_size`, `n_iterations`, `n_init`, `alpha_trajectory`.

`combo_label` = `plm_pca_iter{n_iterations}_batch{batch_size}` (11 conditions, all
`plm_pca` / ESM-2 PCA + RBF GP + UCB, fixed 384-eval budget), 25 seeds (42–66) each.

## Conditions

Method: `plm_pca` (ESM-2 PCA + RBF GP + UCB) only.

Batch-size sweep at fixed 384-eval budget (`n_init = batch_size`,
`n_iterations = 384/batch_size - 1`):

| schedule | batch_size | n_iterations | total |
|---|---|---|---|
| `iter47_batch8`   | 8   | 47 | 384 |
| `iter31_batch12`  | 12  | 31 | 384 |
| `iter23_batch16`  | 16  | 23 | 384 |
| `iter15_batch24`  | 24  | 15 | 384 |
| `iter11_batch32`  | 32  | 11 | 384 |
| `iter7_batch48`   | 48  | 7  | 384 |
| `iter5_batch64`   | 64  | 5  | 384 |
| `iter3_batch96`   | 96  | 3  | 384 |
| `iter2_batch128`  | 128 | 2  | 384 |
| `iter1_batch192`  | 192 | 1  | 384 |
| `iter0_batch384`  | 384 | 0  | 384 (random, no BO) |

Note: `iter0_batch384` has 0 BO iterations, so it has no best-so-far
convergence curve and is excluded from the AUC metric.

## Datasets (9)

`a4d664` (A4D664_9INFA), `f7ybw8` (F7YBW8_MESOW), `cbs` (CBS_HUMAN),
`ccr5` (CCR5_HUMAN), `msh2` (MSH2_HUMAN), `grb2` (GRB2_HUMAN),
`ncap` (NCAP_I34A1), `rask` (RASK_HUMAN), `phot` (PHOT_CHLRE / CreiLOV).

Fitness is min–max normalised per dataset using the observed `best_so_far` range
(no external ProteinGym oracle files are shipped).
