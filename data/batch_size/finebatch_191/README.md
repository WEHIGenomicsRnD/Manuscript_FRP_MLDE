# batch-size sweep data (fixed initial design, 190 landscapes)

The sweep inputs for `notebooks/batch_size/bo_batchsize_pg.ipynb`: the acquisition
batch-size sweep with a **fixed initial design** and a fixed guided budget of 384
evaluations, across 190 ProteinGym DMS landscapes. These are the campaign outputs only;
the notebook also needs the oracle and the ProteinGym reference, which are **not** in
version control (see "Oracle and reference" below).

This replaces the earlier fixed-total-budget sweep in which `n_init == batch_size`. In
that design a large batch spent a large share of its 384 evaluations on the random
initial draw, so cumulative-mean fitness penalised large `b` for a reason unrelated to
batch size — the objection raised in review. Here the initial design is held constant
within a slice and identical across batch sizes for a given (assay, seed), so the arms
are paired and the guided budget is equal. The old sweep is superseded, not a comparator:
no old-vs-new contrast is computed anywhere.

The 190 directories the sweep publishes were stacked into two parquets by
`notebooks/batch_size/src/stack_initsweep_190.py` (run 2026-12-21), which also wrote
`bo/SOURCE_SHA256SUMS`: the sha256 of every source file it read. No value was altered —
the stacker validates each file's column names and `dataset` column, writes a fixed
schema one row group per assay, and fails unless the vendored copy is the complete
190 x 24 x 20 design. Re-running it reproduces both parquets.

## Source

| Copy | Source | Rows |
|---|---|---|
| `bo/results_all_seeds.parquet` | 190 x `<src>/<DMS_id>/results_all_seeds.csv` | 91,200 |
| `bo/convergence_all_seeds.parquet` | 190 x `<src>/<DMS_id>/convergence_all_seeds.csv.gz` | 40,492,800 |

`<src>` = `/vast/projects/G000448_Protein_Design/Repos/mlde_prot/notebooks/batch_size/nextflow_bo_initsweep/results/bo`.
Per-source digests are in `bo/SOURCE_SHA256SUMS`; check them with
`sha256sum -c SOURCE_SHA256SUMS` run inside `<src>`.

## Oracle and reference

The notebook also reads the **oracle** (`oracle/<DMS_id>/oracle.csv.gz`, the full-landscape
DMS scores) and the ProteinGym reference (`reference/DMS_substitutions.csv`) from
`../../benchmark/baselines_191/`, rather than keeping a second copy, so all three
simulation figures normalise identically.

**Those two directories are not tracked by git** and are not gitignored either: only
`README.md`, `bo/SOURCE_SHA256SUMS` and the two `bo/*.parquet` under
`data/benchmark/baselines_191/` are in version control. A fresh clone therefore cannot
execute the notebook until they are restored, and they carry no checksum record here,
although they set every min-max and q1-q99 normalisation, the 99th-percentile top-1%
threshold, `n_variants`, and through it the pool fraction that defines the primary
108-assay stratum. They come from the ProteinGym substitution benchmark; restore them
before re-running any of the three simulation notebooks.

**Producing pipeline.** mlde_prot `notebooks/batch_size/nextflow_bo_initsweep/` (a fork of
`nextflow_bo_finebatch` with its own scratch, work and output dirs), launched as
`nextflow run main.nf -profile slurm -resume`, Nextflow 25.10.0, SLURM job **31783858**,
run name `special_aryabhata`, script revision `4a4b8f9e49`. It started 2026-12-18 and
completed **2026-12-19 23:02:32** after 1 d 8 h 58 m: 98,991 tasks succeeded, 500 failed
attempts (0.8%), each retried to success. mlde_prot HEAD at launch was `12472a1`
(2026-12-18 14:01).

Params: the `nextflow.config` defaults, no overrides. `assay_manifest =
data/example/raw/proteingym/benchmark_manifest.csv` (`in_sweep && in_prior`),
`min_variants = 874` (384 holdout + 480 largest total budget + 10 pool), `n_seeds = 20`,
`holdout_size = 384`, `n_components = 10`, embeddings `embeddings_esm2_650M`
(ESM2-650M, PCA-10), RBF-kernel GP with UCB (`beta = 2.0`) and greedy top-`b` selection.

## Layout

```
finebatch_191/
├── README.md
└── bo/
    ├── results_all_seeds.parquet       # 1 row per campaign
    ├── convergence_all_seeds.parquet   # 1 row per evaluation
    └── SOURCE_SHA256SUMS               # sha256 of the 380 source files
```

## Design

One method throughout — `plm_pca` (RBF GP on PCA-10 of ESM2-650M embeddings, UCB,
greedy top-`b`), the method used in the manuscript's miRFP670nano3 campaign — so the only
things that vary are the initial-design size and the acquisition batch size.

Two slices, `n_init` 24 and 96. In both, the **guided** budget is exactly 384
evaluations, so a campaign's total is 408 or 480 and the number of guided rounds is
`384 / b`. Each slice has one budget-matched pure-random control: 408 or 480 uniformly
drawn variants, no surrogate, no acquisition.

| Arm | `n_init` | `batch_size` | `n_iterations` | `n_evaluations` |
|---|---|---|---|---|
| `plm_pca_init24_iter48_batch8` … `plm_pca_init24_iter1_batch384` | 24 | 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 384 | 384/b | 408 |
| `plm_pca_init96_iter48_batch8` … `plm_pca_init96_iter1_batch384` | 96 | as above | 384/b | 480 |
| `plm_pca_random408` | 408 | 408 | 0 | 408 |
| `plm_pca_random480` | 480 | 480 | 0 | 480 |

Identify an arm by **`(n_init, batch_size)`**, never by the label string: the labels
differ from the superseded sweep's. A random control is the row with `n_iterations == 0`,
where the whole budget is the initial draw (`n_init == n_evaluations`, and `batch_size`
repeats that budget).

190 assays x 24 arms x 20 seeds (42-61) = 91,200 campaigns and 40,492,800 evaluation rows
(45,600 campaigns x 408 + 45,600 x 480).

`bo/results_all_seeds.parquet`:

- `dataset`: ProteinGym `DMS_id`; `combo_label`, `batch_size`, `n_iterations`, `n_init`:
  the arm; `seed`: 42-61.
- `encoder_name`, `kernel_name`: `plm_pca` and `rbf` in every row.
- `final_best`: best raw `DMS_score` found in the campaign.
- `n_evaluations`: 408 or 480.
- `alpha_trajectory`: string column, `"[]"` in every row of this run.

`bo/convergence_all_seeds.parquet`:

- `dataset`, `combo_label`, `seed`: campaign key.
- `eval_idx`: evaluation index within the campaign.
- `iteration`: **0 = the initial random draw** of `n_init` variants, 1..`n_iterations` =
  guided rounds of `batch_size`. The random controls have `iteration == 0` throughout.
- `fitness_at_eval`: raw `DMS_score` of the variant evaluated at that step.
- `best_so_far`: running maximum of `fitness_at_eval`.

Per seed, 384 variants are removed as a holdout before BO, shared by every arm at that
seed, so the candidate pool is `n_variants - 384`.

## Assay selection and exclusions

The sweep ran the assays flagged `in_sweep && in_prior` in mlde_prot's ProteinGym
manifest that also have at least `min_variants = 874` variants. That is **190** — the
shared landscape set, defined in `frp_mlde.data.vendor.selected_assays`, which the
baselines benchmark and the prior-mean sweep now report on as well.

Two assays are absent relative to the earlier 192-assay `in_sweep` set:

- **`SPG1_STRSG_Olson_2014`** — `in_sweep` but not `in_prior`: its ESM-IF zero-shot
  precompute timed out (`exclusion_reason = esmif-timeout`). A compute timeout, not a
  quality problem with the landscape.
- **`PIN1_HUMAN_Tsuboyama_2023_1I6C`** — 802 variants, below the 874 this sweep needs.
  The sweep dropped it (logged at launch), and it is excluded from the other two figures
  as well so all three share one landscape set. Recorded in
  `frp_mlde.data.vendor.SHARED_EXCLUSIONS`.

The full exclusion table for the remaining assays, with the manifest's reasons, is in
`data/benchmark/README.md` and not repeated here.

## Known caveats

- 500 failed task attempts (0.8%), all retried to success with escalating memory. No task
  is missing: the stacker checks every campaign's trace length against its
  `n_evaluations`.
- **Pool exhaustion.** The smallest landscapes in the set have a candidate pool of only a
  few hundred variants after the 384-variant holdout, so a 408- or 480-evaluation
  campaign consumes most of it and `final_best` saturates. The notebook computes the
  pool fraction consumed per assay and reports the primary endpoints on the
  non-saturating stratum, with the full set as a sensitivity analysis.
- **Holdout ceiling.** With 384 variants held out per seed, the global optimum may not be
  reachable, so endpoints are normalised to the per-(assay, seed) pool range, with
  full-landscape normalisation as a sensitivity.
- **Rounds/batch confound.** At a fixed guided budget, `b` and the number of rounds are
  perfectly inversely coupled (`rounds = 384/b`); the experiment cannot attribute an
  effect to batch size alone.
- **Greedy batches.** Acquisition is greedy top-`b` UCB with no diversity penalty, so a
  large batch is `b` near-duplicate points by construction.
- **Control pairing.** The random control shares its first `n_init` variants with the BO
  arms at the same seed (the draw is a permutation prefix of one seeded RNG). It is a
  uniform random draw, and the pairing reduces variance, but the arms are not independent.
