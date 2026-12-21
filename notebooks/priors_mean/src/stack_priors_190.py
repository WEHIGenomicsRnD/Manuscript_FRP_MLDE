"""Vendor the mlde_prot zero-shot prior-mean sweep into this repo, at 190 landscapes.

The sweep (``mlde_prot/notebooks/priors_mean/nextflow_bo``) publishes one directory per
assay holding ``results_all_seeds.csv`` and ``convergence_all_seeds.csv.gz``, and its
precompute pipeline publishes one ``zero_shot_scores.parquet`` for every assay at once.
This script writes

    data/priors_mean/priors_191/bo/results_all_seeds.parquet
    data/priors_mean/priors_191/bo/convergence_all_seeds.parquet
    data/priors_mean/priors_191/bo/SOURCE_SHA256SUMS
    data/priors_mean/priors_191/scores/zero_shot_scores.parquet
    data/priors_mean/priors_191/scores/SOURCE_SHA256SUMS

keeping only the shared landscape set (:func:`frp_mlde.data.vendor.selected_assays`:
the assays flagged ``in_sweep & in_prior`` in the ProteinGym benchmark manifest, less
``SHARED_EXCLUSIONS``), so this figure reports on the same landscapes as the baselines benchmark
(``data/benchmark/baselines_191``) and the batch-size sweep
(``data/batch_size/finebatch_191``). The sweep ran 199 assays; the nine outside that
set are dropped here.

The score table is slimmed on the way in: the ``sequence`` column (most of the source
file's 974 MB) is dropped, and each variant's oracle ``DMS_score`` is merged on ``mutant``
from the vendored ProteinGym oracle, so the notebook can compute prior informativeness
without a second copy of the landscapes.

Usage
-----
    source scripts/activate_env.sh
    python notebooks/priors_mean/src/stack_priors_191.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

REPO_ROOT = Path("/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from frp_mlde.data.vendor import (  # noqa: E402
    sha256,
    selected_assays,
    stack_assays,
    write_checksums,
)

MLDE_PROT_ROOT = Path("/vast/projects/G000448_Protein_Design/Repos/mlde_prot")
SOURCE_BO_DIR = MLDE_PROT_ROOT / "notebooks/priors_mean/results/bo"
SOURCE_SCORES = MLDE_PROT_ROOT / "notebooks/priors_mean/results/precompute/zero_shot_scores.parquet"
MANIFEST_CSV = MLDE_PROT_ROOT / "data/example/raw/proteingym/benchmark_manifest.csv"

# The oracle is shared with the baselines benchmark: the same landscapes, same files.
ORACLE_DIR = REPO_ROOT / "data/benchmark/baselines_191/oracle"

DEST_DIR = REPO_ROOT / "data/priors_mean/priors_191"
BO_DIR = DEST_DIR / "bo"
SCORES_DIR = DEST_DIR / "scores"
RESULTS_PARQUET = BO_DIR / "results_all_seeds.parquet"
CONVERGENCE_PARQUET = BO_DIR / "convergence_all_seeds.parquet"
SCORES_PARQUET = SCORES_DIR / "zero_shot_scores.parquet"

N_ASSAYS = 190
N_CONDITIONS = 7
N_SEEDS = 20
N_EVALUATIONS = 384

RESULTS_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("condition", pa.string()),
        ("seed", pa.int64()),
        ("final_best", pa.float64()),
        ("n_evaluations", pa.int64()),
        ("alpha_trajectory", pa.string()),
    ]
)

CONVERGENCE_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("condition", pa.string()),
        ("seed", pa.int64()),
        ("eval_idx", pa.int64()),
        ("iteration", pa.int64()),
        ("fitness_at_eval", pa.float64()),
        ("best_so_far", pa.float64()),
    ]
)

# Slim score table: the source `sequence` column is dropped and `DMS_score` is merged in.
#
# The five zero-shot scores are stored as float32. They enter the analysis only through
# rank correlations and hexbin panels, and float64 would push this file past GitHub's
# 100 MB limit. `check_scores` verifies that the per-assay Spearman rho against the
# oracle is unchanged by the cast. `DMS_score` stays float64, byte-faithful to the
# vendored oracle the other two figures normalise against.
SCORES_SCHEMA = pa.schema(
    [
        ("DMS_id", pa.string()),
        ("mutant", pa.string()),
        ("n_mutations", pa.int64()),
        ("pmms_score", pa.float32()),
        ("pmms_corrected", pa.float32()),
        ("esmif_llr", pa.float32()),
        ("pmms_score_scrambled", pa.float32()),
        ("esmif_llr_scrambled", pa.float32()),
        ("DMS_score", pa.float64()),
    ]
)
#: The zero-shot score columns, in schema order.
PRIOR_SCORE_COLUMNS = [
    "pmms_score",
    "pmms_corrected",
    "esmif_llr",
    "pmms_score_scrambled",
    "esmif_llr_scrambled",
]
#: Largest per-assay Spearman rho shift the float32 cast may introduce. Ties broken
#: differently at single precision move rho by a few 1e-6; the figures and tables report
#: rho to two decimals, so 1e-4 is still three orders below anything that is read off.
RHO_TOLERANCE = 1e-4
SOURCE_SCORE_COLUMNS = [n for n in SCORES_SCHEMA.names if n != "DMS_score"]


def assay_scores(scores: pd.DataFrame, assay: str, oracle_dir: Path) -> pd.DataFrame:
    """One assay's zero-shot scores with the oracle ``DMS_score`` merged on ``mutant``.

    Raises if the merge is not one-to-one and complete: every scored variant must match
    exactly one oracle row, so no row is dropped or duplicated by the join.
    """
    oracle = pd.read_csv(oracle_dir / assay / "oracle.csv.gz", usecols=["mutant", "DMS_score"])
    if oracle["mutant"].duplicated().any():
        raise ValueError(f"{assay}: oracle has duplicate mutants")
    if scores["mutant"].duplicated().any():
        raise ValueError(f"{assay}: zero-shot scores have duplicate mutants")

    merged = scores.merge(oracle, on="mutant", how="left", validate="one_to_one")
    missing = int(merged["DMS_score"].isna().sum())
    if missing:
        raise ValueError(
            f"{assay}: {missing} of {len(merged)} scored variants have no oracle DMS_score "
            f"(oracle rows: {len(oracle)})"
        )
    return merged


def rho_shift(frame: pd.DataFrame) -> float:
    """Largest change in a prior's Spearman rho against the oracle under the float32 cast.

    The stored file keeps the zero-shot scores at single precision; this is what that
    costs the one statistic the notebook derives from them.
    """
    oracle = frame["DMS_score"].to_numpy()
    shifts = [
        abs(
            spearmanr(frame[column].to_numpy(), oracle).statistic
            - spearmanr(frame[column].to_numpy(dtype="float32"), oracle).statistic
        )
        for column in PRIOR_SCORE_COLUMNS
    ]
    return float(max(shifts))


def stack_scores(assays: list[str], destination: Path) -> tuple[int, float]:
    """Write the slim score parquet, one row group per assay.

    Returns the row count and the largest per-assay Spearman rho shift caused by storing
    the zero-shot scores at single precision.
    """
    scores = pd.read_parquet(SOURCE_SCORES, columns=SOURCE_SCORE_COLUMNS)
    by_assay = dict(tuple(scores.groupby("DMS_id", sort=False)))
    missing = [a for a in assays if a not in by_assay]
    if missing:
        raise KeyError(f"no zero-shot scores for {len(missing)} assays: {missing[:5]}")

    n_rows = 0
    worst_shift = 0.0
    with pq.ParquetWriter(destination, SCORES_SCHEMA, compression="zstd") as writer:
        for assay in assays:
            frame = assay_scores(by_assay[assay].reset_index(drop=True), assay, ORACLE_DIR)
            shift = rho_shift(frame)
            if shift > RHO_TOLERANCE:
                raise ValueError(
                    f"{assay}: float32 cast shifts a prior's Spearman rho by {shift:.3g}, "
                    f"above the {RHO_TOLERANCE:.0e} tolerance"
                )
            worst_shift = max(worst_shift, shift)
            writer.write_table(
                pa.Table.from_pandas(frame, schema=SCORES_SCHEMA, preserve_index=False)
            )
            n_rows += len(frame)
    return n_rows, worst_shift


def check_design(results: pd.DataFrame, convergence: pd.DataFrame) -> None:
    """Fail unless the vendored copy is the complete 190 x 7 x 20 design."""
    campaigns = N_ASSAYS * N_CONDITIONS * N_SEEDS
    if len(results) != campaigns:
        raise ValueError(f"results: {len(results)} rows, expected {campaigns}")
    if len(convergence) != campaigns * N_EVALUATIONS:
        raise ValueError(
            f"convergence: {len(convergence)} rows, expected {campaigns * N_EVALUATIONS}"
        )
    sizes = convergence.groupby(["dataset", "condition", "seed"]).size()
    if not (sizes == N_EVALUATIONS).all():
        raise ValueError(f"incomplete campaigns:\n{sizes[sizes != N_EVALUATIONS]}")
    if not (results["n_evaluations"] == N_EVALUATIONS).all():
        raise ValueError("results: n_evaluations is not 384 in every row")
    per_assay = results.groupby("dataset")["condition"].nunique()
    if not (per_assay == N_CONDITIONS).all():
        raise ValueError(f"assays missing conditions:\n{per_assay[per_assay != N_CONDITIONS]}")


def main() -> None:
    """Stack the three tables, verify the design, and write the source checksums."""
    assays = selected_assays(MANIFEST_CSV)
    if len(assays) != N_ASSAYS:
        raise ValueError(f"manifest selected {len(assays)} assays, expected {N_ASSAYS}")
    missing = [a for a in assays if not (SOURCE_BO_DIR / a).is_dir()]
    if missing:
        raise FileNotFoundError(f"no sweep output for {len(missing)} assays: {missing[:5]}")

    BO_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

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

    n_bo_sources = write_checksums(
        {**results_digests, **convergence_digests}, SOURCE_BO_DIR, BO_DIR / "SOURCE_SHA256SUMS"
    )

    n_scores, worst_shift = stack_scores(assays, SCORES_PARQUET)
    write_checksums(
        {SOURCE_SCORES: sha256(SOURCE_SCORES)},
        SOURCE_SCORES.parent,
        SCORES_DIR / "SOURCE_SHA256SUMS",
    )

    print(f"{len(assays)} assays")
    print(f"{RESULTS_PARQUET.relative_to(REPO_ROOT)}: {n_results:,} rows")
    print(f"{CONVERGENCE_PARQUET.relative_to(REPO_ROOT)}: {n_convergence:,} rows")
    print(f"{SCORES_PARQUET.relative_to(REPO_ROOT)}: {n_scores:,} rows "
          f"(largest float32 Spearman rho shift: {worst_shift:.2e})")
    print(f"{(BO_DIR / 'SOURCE_SHA256SUMS').relative_to(REPO_ROOT)}: {n_bo_sources} source files")


if __name__ == "__main__":
    main()
