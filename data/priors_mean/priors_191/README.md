# priors_191 data

Self-contained inputs for `notebooks/priors_mean/bo_priors_pg.ipynb` (zero-shot GP
prior-mean benchmark across 191 ProteinGym DMS landscapes). It supersedes the 9-landscape
`notebooks/priors_mean/zero_shot_prior_analysis.ipynb`, which is retired: its `../scores/`
copy still carries the corrected-pMMS scramble `pmms_corrected_scrambled`, which the shared
`frp_mlde.priors_mean.config` maps no longer list.

Written by `notebooks/priors_mean/src/stack_priors_191.py` (run 2026-12-08), which also
writes a `SOURCE_SHA256SUMS` beside each table: the sha256 of every source file it read.
No value was altered — the stacker validates each file's column names and `dataset`
column, writes a fixed schema one row group per assay, and fails unless the vendored copy
is the complete 191 x 7 x 10 design. Re-running it reproduces the files.

## Source

| Copy | Source | Rows |
|---|---|---|
| `bo/results_all_seeds.parquet` | 191 x `<bo>/<DMS_id>/results_all_seeds.csv` | 13,370 |
| `bo/convergence_all_seeds.parquet` | 191 x `<bo>/<DMS_id>/convergence_all_seeds.csv.gz` | 5,134,080 |
| `scores/zero_shot_scores.parquet` | `<pre>/zero_shot_scores.parquet` + the vendored oracle | 1,908,296 |

`<bo>` = `/vast/projects/G000448_Protein_Design/Repos/mlde_prot/notebooks/priors_mean/results/bo`,
`<pre>` = the same repo's `notebooks/priors_mean/results/precompute`. Check the digests with
`sha256sum -c SOURCE_SHA256SUMS` run inside the matching source directory.

The notebook also reads the **oracle** and the ProteinGym reference from
`../../benchmark/baselines_191/{oracle,reference}/` rather than keeping a third copy, so
all three simulation figures normalize identically. Provenance for those files is in
`data/benchmark/README.md`.

**mlde_prot git state.** The sweep's outputs are not version-controlled in mlde_prot
(`notebooks/priors_mean/results/` is untracked). HEAD at launch was `334bff3`
(2026-12-08 09:29, "chnaged scrambled pMMS from corrected to raw"); Nextflow recorded the
script as revision `eaa97732db`.

**Producing pipelines.** Both in mlde_prot `notebooks/priors_mean/`, run as
`nextflow run main.nf -profile slurm -resume`, Nextflow 25.10.0.

| Pipeline | Run name | Started | Outcome |
|---|---|---|---|
| `nextflow_precompute` | `loquacious_angela` | 2026-11-26 13:27 | **OK** 2026-11-27 23:44. 961 succeeded, 37 cached, 1 failed + 1 ignored — both `COMPUTE_ESMIF (SPG1_STRSG_Olson_2014)`, the timeout behind that assay's exclusion. Produced every score column except `pmms_score_scrambled` |
| precompute scramble step | (local, no Nextflow run) | 2026-12-08 | the pipeline's own `SCRAMBLE_PMMS`/`CONSOLIDATE`/`COMBINE` code run on `loquacious_angela`'s scores to add `pmms_score_scrambled` (seed-42 permutation of raw `pmms_score`); promoted into `<pre>` on 2026-12-08, all other columns byte-identical to the 2026-11-28 build |
| `nextflow_bo` | `compassionate_aryabhata` (SLURM job 31553393) | 2026-12-08 09:29 | **OK** 11:28. 14,131 tasks succeeded, nothing cached, so this run produced every campaign vendored here. Its `CONSOLIDATE` tasks wrote the files copied here |

Params: the `nextflow_bo/nextflow.config` defaults, no overrides.
`assay_manifest = data/example/raw/proteingym/benchmark_manifest.csv` (`in_prior`, 199
assays), `min_variants = 384`, `n_seeds = 10`, `n_init = batch_size = 24`,
`n_iterations = 15`, embeddings `embeddings_esm2_650M` (ESM2-650M, PCA-10), RBF-kernel GP
with UCB (`beta = 2.0`), and the seven `conditions` below.

## Layout

```
priors_191/
├── README.md
├── bo/
│   ├── results_all_seeds.parquet       # 1 row per campaign
│   ├── convergence_all_seeds.parquet   # 1 row per evaluation
│   └── SOURCE_SHA256SUMS               # sha256 of the 382 source files
└── scores/
    ├── zero_shot_scores.parquet        # 1 row per scored variant
    └── SOURCE_SHA256SUMS
```

## Design

One encoder, kernel and acquisition throughout — `plm_pca` (RBF GP on PCA-10 of ESM2-650M
embeddings, UCB), the method used in the manuscript's miRFP670nano3 campaign — so the only
thing that varies is the **GP prior mean**. Every campaign spends 384 evaluations: 24
random initial variants, then 15 BO rounds of 24.

| `condition` | Prior mean | Role |
|---|---|---|
| `no_prior` | zero (standard GP) | reference every other condition is compared against |
| `uncorrected_pmms` | ESM2-650M masked-marginal score (pMMS), raw | real prior; "pMMS" in the main figure |
| `corrected_pmms` | pMMS with the length/mutation-count correction | real prior; supplement only |
| `esmif` | ESM-IF1 inverse-folding log-likelihood ratio | real prior |
| `scrambled_pmms` | raw pMMS with the score-to-variant mapping shuffled | negative control (rho ~ 0) |
| `scrambled_esmif` | ESM-IF1 LLR, shuffled the same way | negative control (rho ~ 0) |
| `oracle_dms` | the true DMS score | positive control / upper bound (rho = 1 by construction) |

191 assays x 7 conditions x 10 seeds (42-51) = 13,370 campaigns, and
13,370 x 384 = 5,134,080 evaluation rows.

`bo/results_all_seeds.parquet`:

- `dataset`: ProteinGym `DMS_id`; `condition`: one of the seven; `seed`: 42-51.
- `final_best`: best raw `DMS_score` found in the 384 evaluations.
- `n_evaluations`: 384.
- `alpha_trajectory`: JSON list of the learned prior weight alpha, one value per BO round
  (15 for the six prior conditions, empty for `no_prior`, which has no prior to weight).

`bo/convergence_all_seeds.parquet`:

- `dataset`, `condition`, `seed`: campaign key.
- `eval_idx`: 0-383 within the campaign.
- `iteration`: 0 = the 24-variant random draw, 1-15 = BO rounds.
- `fitness_at_eval`: raw `DMS_score` of the variant evaluated at that step.
- `best_so_far`: running maximum of `fitness_at_eval`.

`scores/zero_shot_scores.parquet` — one row per scored variant, used for the prior
*informativeness* axis (Spearman rho of each prior against the oracle) and the
score-vs-DMS panels:

- `DMS_id`, `mutant`, `n_mutations`.
- `pmms_score`, `pmms_corrected`, `esmif_llr`, `pmms_score_scrambled`,
  `esmif_llr_scrambled`: the five zero-shot scores feeding the six prior conditions.
  `pmms_score_scrambled` is a seed-42 permutation of `pmms_score` within each assay; the BO
  `scrambled_pmms` arm shuffles `pmms_score` itself at run time rather than reading this
  column.
- `DMS_score`: merged from `../../benchmark/baselines_191/oracle/<DMS_id>/oracle.csv.gz`
  on `mutant`. The stacker requires that join to be one-to-one and complete, so no
  variant is dropped or duplicated.

Two differences from the source table: the `sequence` column is dropped (it was most of
the source file's 974 MB), and the five score columns are stored as **float32**. They
enter the analysis only through rank correlations, and the stacker checks the cast: across
all 191 assays and five priors the largest shift in a per-assay Spearman rho is
**5.3e-06**, against figures that report rho to two decimals.

## Assay selection and exclusions

The sweep ran the 199 assays flagged `in_prior` in mlde_prot's ProteinGym manifest
(`data/example/raw/proteingym/benchmark_manifest.{csv,md}`). Vendored here are the **191**
that are also `in_sweep`, the set the baselines benchmark and the batch-size sweep report
on; the parquets hold exactly these 191 and nothing to filter later.

The eight assays dropped are all `in_sweep = False` with `exclusion_reason = budget`:
their variant pools (562-747) are smaller than the 778 those two sweeps need (384 budget +
384 holdout + 10), while this sweep needs only 384. They ran here successfully and are
left out solely so the three figures share one landscape set:

`NPC1_HUMAN_Erwood_2022_HEK293T`, `OTU7A_HUMAN_Tsuboyama_2023_2L2D`,
`Q837P4_ENTFA_Meier_2023`, `Q837P5_ENTFA_Meier_2023`, `SQSTM_MOUSE_Tsuboyama_2023_2RRU`,
`TPOR_HUMAN_Bridgford_2020`, `VG08_BPP22_Tsuboyama_2023_2GP8`,
`VKOR1_HUMAN_Chiasson_2020_activity`.

Going the other way, **`SPG1_STRSG_Olson_2014`** is `in_sweep` but not `in_prior`: its
ESM-IF precompute timed out (`exclusion_reason = esmif-timeout`), so this sweep never ran
it. That is a compute timeout, **not** a quality problem with the landscape — it is the
single largest pool in ProteinGym. It is the one assay the batch-size and baselines sweeps
ran and dropped to match this set.

## Known caveats

From `.nextflow.log` of `compassionate_aryabhata`: 135 failed attempts of `PRIOR_BO_RUN`,
134 with exit status 137 (out of memory) — 98 on `HIS7_YEAST_Pokusaeva_2019`, 35 on
`SPG1_STRSG_Wu_2016`, 1 on `PHOT_CHLRE_Chen_2023` — and one more on `SPG1_STRSG_Wu_2016`
with no exit status, each retried with escalating memory until it succeeded. No task is
missing and every campaign has 384 rows.

The six arms other than `scrambled_pmms` are seeded but not bit-reproducible against the
previous run (`kickass_faraday`, 2026-11-29): `final_best` differs in 15 of 11,460
campaigns (12 `no_prior`, 3 `corrected_pmms`, over 6 assays), and `alpha_trajectory`
differs in 135 more (median largest per-round difference 8.6e-07, maximum 0.012). The largest per-assay seed-mean shift in
`final_best` outside `scrambled_pmms` is 1.38 raw DMS units (`no_prior`).

10 seeds, not the 25 of the 9-landscape predecessor: the pipeline was launched at 10 with
the intention of topping up later by `-resume`, and the top-up has not been run. The
notebook's unit of replication is the assay, with the seed mean taken within each assay,
so the 191 landscapes carry the precision.
