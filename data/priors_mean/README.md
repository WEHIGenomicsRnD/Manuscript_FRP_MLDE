# priors_mean data

Self-contained inputs for `notebooks/priors_mean/zero_shot_prior_analysis.ipynb`
(zero-shot GP prior-mean Bayesian-optimization benchmark).

Built by `notebooks/priors_mean/src/build_priors_data.py` from the
`mlde_prot` repo at `/home/users/allstaff/brown.d/vast_project_Protein/Repos/mlde_prot`.
Origin: the `nextflow_bo/` and `nextflow_precompute/` pipelines.

## Layout

- `bo/{ds}/convergence_all_seeds.csv.gz` — per-eval best-so-far / fitness,
  columns: `dataset, condition, seed, eval_idx, iteration, fitness_at_eval, best_so_far`.
- `bo/{ds}/results_all_seeds.csv` — per-run summary incl. `alpha_trajectory` (JSON list).
- `scores/{ds}_scores_dms.csv` — zero-shot scores merged with oracle DMS on `mutant`
  (full `sequence` column dropped). Columns:
  `mutant, n_mutations, pmms_score, pmms_corrected, esmif_llr, pmms_corrected_scrambled, esmif_llr_scrambled, DMS_score`.

## Datasets (rows in slim score table)

- `grb2` (GRB2_HUMAN_Faure_2021): 63,366 variants
- `mthr` (MTHR_HUMAN_Weile_2021): 12,464 variants
- `oxda` (OXDA_RHOTO_Vanella_2023): 6,387 variants
- `phot` (PHOT_CHLRE_Chen_2023): 167,529 variants
- `rask` (RASK_HUMAN_Weng_2022_abundance): 26,012 variants
