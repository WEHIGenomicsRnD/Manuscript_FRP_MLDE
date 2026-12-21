"""Vendor the mlde_prot fixed-initial-design batch-size sweep into this repo.

The sweep (``mlde_prot/notebooks/batch_size/nextflow_bo_initsweep``) publishes one
directory per assay holding ``results_all_seeds.csv`` and
``convergence_all_seeds.csv.gz``. This script stacks them into

    data/batch_size/finebatch_191/bo/results_all_seeds.parquet
    data/batch_size/finebatch_191/bo/convergence_all_seeds.parquet
    data/batch_size/finebatch_191/bo/SOURCE_SHA256SUMS

replacing the superseded fixed-budget sweep that used ``n_init == batch_size``.

It keeps the shared landscape set (:func:`frp_mlde.data.vendor.selected_assays`): the
190 assays flagged ``in_sweep & in_prior`` in the ProteinGym manifest less the assays in
``SHARED_EXCLUSIONS``, so this figure reports on the same landscapes as the baselines
benchmark (``data/benchmark/baselines_191``) and the prior-mean sweep
(``data/priors_mean/priors_191``).

The design is 2 initial-design slices (``n_init`` 24 and 96) x 11 batch sizes, each with
a fixed guided budget of 384 evaluations, plus one budget-matched pure-random control per
slice (408 and 480 evaluations, no surrogate). Arms are identified by
``(n_init, batch_size)``; ``combo_label`` differs from the superseded sweep's.

Both parquets are written with a fixed schema and one row group per assay, so column
types never depend on the values of a single assay and memory stays at the largest
single assay. ``SOURCE_SHA256SUMS`` records the digest of every source file read.

Usage
-----
    source scripts/activate_env.sh
    python notebooks/batch_size/src/stack_initsweep_190.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa

REPO_ROOT = Path("/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from frp_mlde.data.vendor import selected_assays, stack_assays, write_checksums  # noqa: E402

MLDE_PROT_ROOT = Path("/vast/projects/G000448_Protein_Design/Repos/mlde_prot")
SOURCE_BO_DIR = MLDE_PROT_ROOT / "notebooks/batch_size/nextflow_bo_initsweep/results/bo"
MANIFEST_CSV = MLDE_PROT_ROOT / "data/example/raw/proteingym/benchmark_manifest.csv"

DEST_DIR = REPO_ROOT / "data/batch_size/finebatch_191/bo"
RESULTS_PARQUET = DEST_DIR / "results_all_seeds.parquet"
CONVERGENCE_PARQUET = DEST_DIR / "convergence_all_seeds.parquet"
CHECKSUMS = DEST_DIR / "SOURCE_SHA256SUMS"

N_ASSAYS = 190
N_SEEDS = 20
#: Guided evaluations every BO arm spends, in both slices.
GUIDED_BUDGET = 384
#: ``n_init`` of each slice, and the budget of that slice's random control.
INIT_SIZES = (24, 96)
BATCH_SIZES = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 384)
#: 2 slices x 11 batch sizes + 1 random control per slice.
N_CONDITIONS = len(INIT_SIZES) * len(BATCH_SIZES) + len(INIT_SIZES)

RESULTS_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("combo_label", pa.string()),
        ("encoder_name", pa.string()),
        ("kernel_name", pa.string()),
        ("batch_size", pa.int64()),
        ("n_iterations", pa.int64()),
        ("n_init", pa.int64()),
        ("seed", pa.int64()),
        ("final_best", pa.float64()),
        ("n_evaluations", pa.int64()),
        ("alpha_trajectory", pa.string()),
    ]
)

CONVERGENCE_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("combo_label", pa.string()),
        ("seed", pa.int64()),
        ("eval_idx", pa.int64()),
        ("iteration", pa.int64()),
        ("fitness_at_eval", pa.float64()),
        ("best_so_far", pa.float64()),
    ]
)


def check_design(results: pd.DataFrame, convergence: pd.DataFrame) -> None:
    """Fail unless the vendored copy is the complete 190 x 24 x 20 design.

    A random control is the row where ``n_iterations == 0``: its whole budget is the
    initial draw, so ``n_init == n_evaluations`` and ``batch_size`` repeats that budget.
    Every other arm spends ``n_init`` on the draw and exactly ``GUIDED_BUDGET`` on
    ``n_iterations`` guided rounds of ``batch_size``.
    """
    campaigns = N_ASSAYS * N_CONDITIONS * N_SEEDS
    if len(results) != campaigns:
        raise ValueError(f"results: {len(results)} rows, expected {campaigns}")
    if results["seed"].nunique() != N_SEEDS:
        raise ValueError(f"results: {results['seed'].nunique()} seeds, expected {N_SEEDS}")

    arms = results.groupby("dataset")["combo_label"].nunique()
    if not (arms == N_CONDITIONS).all():
        raise ValueError(f"assays missing arms:\n{arms[arms != N_CONDITIONS]}")

    random_arm = results["n_iterations"] == 0
    bad_random = results.loc[
        random_arm & ~(results["n_init"] == results["n_evaluations"])
    ]
    if len(bad_random):
        raise ValueError(f"random controls with n_init != n_evaluations:\n{bad_random.head()}")
    if sorted(results.loc[random_arm, "n_init"].unique()) != [
        i + GUIDED_BUDGET for i in INIT_SIZES
    ]:
        raise ValueError(
            f"random control budgets {sorted(results.loc[random_arm, 'n_init'].unique())} "
            f"are not budget-matched to {INIT_SIZES} + {GUIDED_BUDGET}"
        )

    guided = results.loc[~random_arm]
    if sorted(guided["n_init"].unique()) != list(INIT_SIZES):
        raise ValueError(f"n_init values {sorted(guided['n_init'].unique())} != {INIT_SIZES}")
    if sorted(guided["batch_size"].unique()) != list(BATCH_SIZES):
        raise ValueError(
            f"batch sizes {sorted(guided['batch_size'].unique())} != {BATCH_SIZES}"
        )
    if not (guided["batch_size"] * guided["n_iterations"] == GUIDED_BUDGET).all():
        raise ValueError("guided arms: batch_size x n_iterations is not 384 in every row")
    if not (guided["n_evaluations"] == guided["n_init"] + GUIDED_BUDGET).all():
        raise ValueError("guided arms: n_evaluations is not n_init + 384 in every row")

    expected = results.set_index(["dataset", "combo_label", "seed"])["n_evaluations"]
    sizes = convergence.groupby(["dataset", "combo_label", "seed"]).size()
    mismatched = sizes[sizes != expected.reindex(sizes.index)]
    if len(mismatched):
        raise ValueError(f"campaigns whose trace length != n_evaluations:\n{mismatched.head()}")
    if len(convergence) != int(results["n_evaluations"].sum()):
        raise ValueError(
            f"convergence: {len(convergence)} rows, expected "
            f"{int(results['n_evaluations'].sum())}"
        )
    if not (convergence["iteration"] >= 0).all():
        raise ValueError("convergence: negative iteration")


def main() -> None:
    """Stack both tables, verify the design, and write the source checksums."""
    assays = selected_assays(MANIFEST_CSV)
    if len(assays) != N_ASSAYS:
        raise ValueError(f"manifest selected {len(assays)} assays, expected {N_ASSAYS}")
    missing = [a for a in assays if not (SOURCE_BO_DIR / a).is_dir()]
    if missing:
        raise FileNotFoundError(f"no sweep output for {len(missing)} assays: {missing[:5]}")

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    n_results, results_digests = stack_assays(
        assays, SOURCE_BO_DIR, "results_all_seeds.csv", RESULTS_SCHEMA, RESULTS_PARQUET
    )
    n_convergence, convergence_digests = stack_assays(
        assays,
        SOURCE_BO_DIR,
        "convergence_all_seeds.csv.gz",
        CONVERGENCE_SCHEMA,
        CONVERGENCE_PARQUET,
    )
    check_design(pd.read_parquet(RESULTS_PARQUET), pd.read_parquet(CONVERGENCE_PARQUET))

    n_sources = write_checksums(
        {**results_digests, **convergence_digests}, SOURCE_BO_DIR, CHECKSUMS
    )

    print(f"{len(assays)} assays")
    print(f"{RESULTS_PARQUET.relative_to(REPO_ROOT)}: {n_results:,} rows")
    print(f"{CONVERGENCE_PARQUET.relative_to(REPO_ROOT)}: {n_convergence:,} rows")
    print(f"{CHECKSUMS.relative_to(REPO_ROOT)}: {n_sources} source files")


if __name__ == "__main__":
    main()
