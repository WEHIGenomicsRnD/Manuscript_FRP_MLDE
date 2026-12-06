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

import hashlib
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path("/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE")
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


def selected_assays(manifest_csv: Path) -> list[str]:
    """DMS_ids flagged ``in_sweep & in_prior`` in the ProteinGym benchmark manifest."""
    manifest = pd.read_csv(manifest_csv, usecols=["DMS_id", "in_sweep", "in_prior"])
    selected = manifest.loc[manifest["in_sweep"] & manifest["in_prior"], "DMS_id"]
    return sorted(selected)


def sha256(path: Path) -> str:
    """Hex sha256 digest of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_assay(path: Path, assay: str, schema: pa.Schema) -> pd.DataFrame:
    """One assay's table, with its columns and `dataset` column validated."""
    frame = pd.read_csv(path)
    if list(frame.columns) != schema.names:
        raise ValueError(f"{path}: columns {list(frame.columns)} != {schema.names}")
    if set(frame["dataset"]) != {assay}:
        raise ValueError(
            f"{path}: dataset column {sorted(set(frame['dataset']))} != folder {assay}"
        )
    return frame


def stack(
    assays: list[str], filename: str, schema: pa.Schema, destination: Path
) -> tuple[int, dict[Path, str]]:
    """Write one parquet file, one row group per assay; return rows and source digests."""
    n_rows = 0
    digests: dict[Path, str] = {}
    with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
        for assay in assays:
            path = SOURCE_BO_DIR / assay / filename
            digests[path] = sha256(path)
            frame = read_assay(path, assay, schema)
            writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))
            n_rows += len(frame)
    return n_rows, digests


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
    n_results, results_digests = stack(
        assays, "results_all_seeds.csv", RESULTS_SCHEMA, RESULTS_PARQUET
    )
    n_convergence, convergence_digests = stack(
        assays, "convergence_all_seeds.csv.gz", CONVERGENCE_SCHEMA, CONVERGENCE_PARQUET
    )
    check_design(pd.read_parquet(RESULTS_PARQUET), pd.read_parquet(CONVERGENCE_PARQUET))

    lines = [
        f"{digest}  {path.relative_to(SOURCE_BO_DIR)}"
        for path, digest in sorted({**results_digests, **convergence_digests}.items())
    ]
    CHECKSUMS.write_text(
        f"# sha256 of the source files under {SOURCE_BO_DIR}\n" + "\n".join(lines) + "\n"
    )

    print(f"{len(assays)} assays")
    print(f"{RESULTS_PARQUET.relative_to(REPO_ROOT)}: {n_results:,} rows")
    print(f"{CONVERGENCE_PARQUET.relative_to(REPO_ROOT)}: {n_convergence:,} rows")
    print(f"{CHECKSUMS.relative_to(REPO_ROOT)}: {len(lines)} source files")


if __name__ == "__main__":
    main()
