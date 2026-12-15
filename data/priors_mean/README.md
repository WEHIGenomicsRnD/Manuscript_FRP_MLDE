# priors_mean data

Two copies of the zero-shot GP prior-mean benchmark, at two scales:

- `bo/{ds}/` + `scores/{ds}_scores_dms.csv` — the nine shared landscapes, read by
  `notebooks/priors_mean/zero_shot_prior_analysis.ipynb`. Documented below.
- `priors_191/` — the full 191-landscape set, 10 seeds, read by
  `notebooks/priors_mean/bo_priors_pg.ipynb`. Provenance in its own `README.md`;
  that notebook also reads the oracle from `../benchmark/baselines_191/`.

The two are **not** interchangeable: `priors_191/` scores ESM-IF1 from ProteinGym's
AF2 models over the structure's covered span, while the nine-landscape copy used each
dataset's own structure file. For CreiLOV that is rho = 0.472 against DMS here and
0.596 there; the pMMS scores are identical between them.

The rest of this file describes the nine-landscape copy only.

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

- `a4d664` (A4D664_9INFA_Soh_2019): 14,421 variants
- `f7ybw8` (F7YBW8_MESOW_Aakre_2015): 9,192 variants
- `cbs` (CBS_HUMAN_Sun_2020): 7,217 variants
- `ccr5` (CCR5_HUMAN_Gill_2023): 6,137 variants
- `msh2` (MSH2_HUMAN_Jia_2020): 16,749 variants
- `grb2` (GRB2_HUMAN_Faure_2021): 63,366 variants
- `ncap` (NCAP_I34A1_Doud_2015): 9,462 variants
- `rask` (RASK_HUMAN_Weng_2022_abundance): 26,012 variants
- `phot` (PHOT_CHLRE_Chen_2023): 167,529 variants
