"""Vendor the mlde_prot fine batch-size sweep into this repo as two parquet files.

The sweep (``mlde_prot/notebooks/batch_size/nextflow_bo_finebatch``) publishes one
directory per assay holding ``results_all_seeds.csv`` and
``convergence_all_seeds.csv.gz``. This script stacks those 192 directories into

    data/batch_size/finebatch_191/bo/results_all_seeds.parquet
    data/batch_size/finebatch_191/bo/convergence_all_seeds.parquet
    data/batch_size/finebatch_191/bo/SOURCE_SHA256SUMS

keeping only the 191 assays flagged ``in_sweep & in_prior`` in the ProteinGym
benchmark manifest, so that this figure reports on the same landscapes as the
baselines benchmark (``data/benchmark/baselines_191``) and the prior ranking.
``SPG1_STRSG_Olson_2014`` is the one assay the sweep ran that is dropped here.

Both parquets are written with a fixed schema and one row group per assay, so column
types never depend on the values of a single assay and memory stays at the largest
single assay. ``SOURCE_SHA256SUMS`` records the digest of every source file read, so a
later copy can be checked against the files this run consumed.

Usage
-----
    source scripts/activate_env.sh
    python notebooks/batch_size/src/stack_finebatch_191.py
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
SOURCE_BO_DIR = MLDE_PROT_ROOT / "notebooks/batch_size/nextflow_bo_finebatch/results/bo"
MANIFEST_CSV = MLDE_PROT_ROOT / "data/example/raw/proteingym/benchmark_manifest.csv"

DEST_DIR = REPO_ROOT / "data/batch_size/finebatch_191/bo"
RESULTS_PARQUET = DEST_DIR / "results_all_seeds.parquet"
CONVERGENCE_PARQUET = DEST_DIR / "convergence_all_seeds.parquet"
CHECKSUMS = DEST_DIR / "SOURCE_SHA256SUMS"

N_ASSAYS = 191
N_CONDITIONS = 11
N_SEEDS = 10
N_EVALUATIONS = 384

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
    """Fail unless the vendored copy is the complete 191 x 11 x 10 design."""
    campaigns = N_ASSAYS * N_CONDITIONS * N_SEEDS
    if len(results) != campaigns:
        raise ValueError(f"results: {len(results)} rows, expected {campaigns}")
    if len(convergence) != campaigns * N_EVALUATIONS:
        raise ValueError(
            f"convergence: {len(convergence)} rows, expected {campaigns * N_EVALUATIONS}"
        )
    sizes = convergence.groupby(["dataset", "combo_label", "seed"]).size()
    if not (sizes == N_EVALUATIONS).all():
        raise ValueError(f"incomplete campaigns:\n{sizes[sizes != N_EVALUATIONS]}")
    if not (results["n_evaluations"] == N_EVALUATIONS).all():
        raise ValueError("results: n_evaluations is not 384 in every row")
    budget = results["batch_size"] * (results["n_iterations"] + 1)
    if not (budget == N_EVALUATIONS).all():
        raise ValueError("results: batch_size x (n_iterations + 1) is not 384 in every row")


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
