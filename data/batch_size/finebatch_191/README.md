# finebatch_191 data

Self-contained inputs for `notebooks/batch_size/bo_batchsize_pg.ipynb` (acquisition batch-size
sweep at a fixed 384-evaluation budget, across 191 ProteinGym DMS landscapes). The 9-landscape
predecessor, `notebooks/batch_size/convergence_analysis.ipynb`, still reads `../bo/` and is
unchanged.

The sweep publishes one directory per assay; those 382 files were stacked into two parquets by
`notebooks/batch_size/src/stack_finebatch_191.py` (run 2026-12-06), which also wrote
`bo/SOURCE_SHA256SUMS`: the sha256 of every source file it read. No value was altered — the
stacker validates the column names and the `dataset` column of each file and writes a fixed schema,
one row group per assay. Re-running it reproduces both parquets.

## Source

| Copy | Source (absolute path) | Bytes | sha256 |
|---|---|---|---|
| `bo/results_all_seeds.parquet` | 191 x `<src>/<DMS_id>/results_all_seeds.csv` | 751,508 | `aebd13987b6f36258d00a28c51e2b04945ba91c9d44af27535feb4502c6552a5` |
| `bo/convergence_all_seeds.parquet` | 191 x `<src>/<DMS_id>/convergence_all_seeds.csv.gz` | 16,007,596 | `5e9fb92a9c67ec1cf216906da7816440359e63653ea7d8028b8fb3509bbbec59` |

`<src>` = `/vast/projects/G000448_Protein_Design/Repos/mlde_prot/notebooks/batch_size/nextflow_bo_finebatch/results/bo`.
Per-source digests are in `bo/SOURCE_SHA256SUMS`; check them with
`sha256sum -c SOURCE_SHA256SUMS` run inside `<src>`.

The notebook also reads the **oracle** and the ProteinGym reference from
`../../benchmark/baselines_191/{oracle,reference}/` rather than keeping a second copy: that
vendored oracle covers exactly these 191 assays, so the batch-size and baselines figures normalize
identically. Provenance for those files (ProteinGym v1.3, checksums) is in
`data/benchmark/baselines_191/README.md`.

**mlde_prot git state.** The sweep's outputs are not version-controlled in mlde_prot
(`notebooks/batch_size/nextflow_bo_finebatch/results/` is untracked). At launch time HEAD was
`fc0c2da` ("Never replace a published PLM-PCA cache file", 2026-11-29 15:19, four minutes before
the run started). `main.nf` has changed once since, in `09ca91e` (2026-12-04), and that diff is one
line of help text — no pipeline logic. Nextflow script revision `60942c98e2`.

**Producing pipeline.** mlde_prot `notebooks/batch_size/nextflow_bo_finebatch/` (a fork of
`nextflow_bo` with its own scratch, work and output dirs), launched as
`nextflow run main.nf -profile slurm -resume`, Nextflow 25.10.0. Session UUID
`2eed3e29-1524-417f-a350-7a643f83f837` (from `nextflow_bo_finebatch/.nextflow.log`):

| Run name | Started | Outcome |
|---|---|---|
| `clever_boltzmann` | 2026-11-28 21:31 | ERR after 11 m 59 s |
| `jolly_avogadro` | 2026-11-28 21:55 | ERR after 3 h 8 m; its finished tasks are the next run's cache |
| `awesome_bassi` | 2026-11-29 15:23 | **OK**, completed 17:21:57 after 1 h 58 m. 15,703 succeeded, 28,650 cached, 424 retried after an OOM kill (see caveats). Its `CONSOLIDATE` tasks wrote the files copied here |

Params: the `nextflow.config` defaults, no overrides.
`assay_manifest = data/example/raw/proteingym/benchmark_manifest.csv` (`in_sweep`, 192 assays),
`min_variants = 778` (384 budget + 384 holdout + 10 pool), `n_seeds = 10`, `holdout_size = 384`,
`n_components = 10`, embeddings `embeddings_esm2_650M` (ESM2-650M, PCA-10), and the 11
`condition_labels` below. Traces and reports:
`mlde_prot/data/intermediate/nextflow/batch_size_finebatch_bo/pipeline_info/`.

## Layout

```
finebatch_191/
├── README.md
└── bo/
    ├── results_all_seeds.parquet       # 1 row per campaign
    ├── convergence_all_seeds.parquet   # 1 row per evaluation
    └── SOURCE_SHA256SUMS               # sha256 of the 382 source files
```

## Design

One method throughout — `plm_pca` (RBF GP on PCA-10 of ESM2-650M embeddings, UCB acquisition), the
method used in the manuscript's miRFP670nano3 campaign — so the only thing that varies is the
acquisition batch size. Every campaign spends exactly 384 evaluations, with `n_init = batch_size`
and `n_iterations = 384/batch_size - 1`:

| `combo_label` | batch_size | n_iterations | evaluations |
|---|---|---|---|
| `plm_pca_iter47_batch8` | 8 | 47 | 384 |
| `plm_pca_iter31_batch12` | 12 | 31 | 384 |
| `plm_pca_iter23_batch16` | 16 | 23 | 384 |
| `plm_pca_iter15_batch24` | 24 | 15 | 384 |
| `plm_pca_iter11_batch32` | 32 | 11 | 384 |
| `plm_pca_iter7_batch48` | 48 | 7 | 384 |
| `plm_pca_iter5_batch64` | 64 | 5 | 384 |
| `plm_pca_iter3_batch96` | 96 | 3 | 384 |
| `plm_pca_iter2_batch128` | 128 | 2 | 384 |
| `plm_pca_iter1_batch192` | 192 | 1 | 384 |
| `plm_pca_iter0_batch384` | 384 | 0 | 384 |

`plm_pca_iter0_batch384` has no BO round at all: it is 384 random draws, and the notebook uses it
as the random reference arm.

191 assays x 11 schedules x 10 seeds (42-51) = 21,010 campaigns, and 21,010 x 384 = 8,067,840
evaluation rows.

`bo/results_all_seeds.parquet` has 21,010 rows:

- `dataset`: ProteinGym `DMS_id`.
- `combo_label`: schedule (one of the 11 above).
- `encoder_name`, `kernel_name`: `plm_pca` and `rbf` in every row.
- `batch_size`, `n_iterations`, `n_init`: the schedule; `n_init == batch_size` throughout.
- `seed`: 42-51.
- `final_best`: best raw `DMS_score` found in the 384 evaluations.
- `n_evaluations`: 384.
- `alpha_trajectory`: string column, `"[]"` in every row of this run.

`bo/convergence_all_seeds.parquet` has 8,067,840 rows:

- `dataset`, `combo_label`, `seed`: campaign key (as above).
- `eval_idx`: evaluation index within the campaign, 0-383.
- `iteration`: 0 = the initial random draw (of `batch_size` variants), 1..`n_iterations` = BO rounds.
- `fitness_at_eval`: raw `DMS_score` of the variant evaluated at that step.
- `best_so_far`: running maximum of `fitness_at_eval`.

## Assay selection and exclusions

The sweep ran on the 192 assays flagged `in_sweep` in mlde_prot's ProteinGym manifest
(`data/example/raw/proteingym/benchmark_manifest.{csv,md}`). Vendored here are the **191** that are
also `in_prior`, which is the set the baselines benchmark and the prior-informativeness figure
report on; the parquets hold exactly these 191 and nothing to filter later.

The one assay dropped is **`SPG1_STRSG_Olson_2014`**, which the sweep ran successfully. It is
excluded only because its ESM-IF zero-shot precompute for the prior-ranking pipeline timed out
(`exclusion_reason = esmif-timeout`), which dropped it from that figure on 2026-11-29; it is left
out here so all three simulation figures in the resubmission share the same 191 landscapes. This
was a compute timeout in a pipeline the batch-size sweep does not use, **not** a quality problem
with the landscape. The full exclusion table for the other 26 assays, with the manifest's reasons,
is in `data/benchmark/baselines_191/README.md` and is not repeated here.

## Known caveats

From `.nextflow.log` of `awesome_bassi`. Nextflow counts 424 failed attempts, all exit status 137
(out of memory), each retried with escalating memory until it succeeded. No task is missing and
every campaign has 384 rows. The failures were concentrated on the three largest landscapes
(counts are failed attempts): `SPG1_STRSG_Olson_2014` (221 — excluded here anyway),
`HIS7_YEAST_Pokusaeva_2019` (166) and `PHOT_CHLRE_Chen_2023` (36).

10 seeds, not the 25 of the 9-landscape predecessor: the sweep was launched at 10 seeds
(192 assays x 11 schedules x 10 seeds = 21,120 runs) with the intention of topping up later by
`-resume`. The top-up has not been run. The notebook's unit of replication is the assay, with the
seed mean taken within each assay, so the 191 landscapes carry the precision.
