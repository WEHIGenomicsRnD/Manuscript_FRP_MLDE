"""Restrict the vendored active-learning baselines benchmark to the shared landscape set.

Unlike the other two simulation figures, the baselines benchmark is published by
``mlde_prot/notebooks/features/baselines`` as two already-stacked parquet files rather
than one directory per assay. This script copies them into

    data/benchmark/baselines_191/bo/results_all_seeds.parquet
    data/benchmark/baselines_191/bo/convergence_all_seeds.parquet
    data/benchmark/baselines_191/bo/SOURCE_SHA256SUMS

keeping only the shared landscape set (:func:`frp_mlde.data.vendor.selected_assays`), so
this figure reports on the same landscapes as the batch-size sweep
(``data/batch_size/finebatch_191``) and the prior-mean sweep
(``data/priors_mean/priors_191``). No value is altered: rows of the assays in
``SHARED_EXCLUSIONS`` are dropped and nothing else changes, one row group per assay.

Usage
-----
    source scripts/activate_env.sh
    python notebooks/benchmark/src/filter_baselines_190.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path("/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from frp_mlde.data.vendor import selected_assays, sha256, write_checksums  # noqa: E402

MLDE_PROT_ROOT = Path("/vast/projects/G000448_Protein_Design/Repos/mlde_prot")
SOURCE_DIR = MLDE_PROT_ROOT / "notebooks/features/baselines/results/bo"
MANIFEST_CSV = MLDE_PROT_ROOT / "data/example/raw/proteingym/benchmark_manifest.csv"

DEST_DIR = REPO_ROOT / "data/benchmark/baselines_191/bo"
CHECKSUMS = DEST_DIR / "SOURCE_SHA256SUMS"
TABLES = ("results_all_seeds", "convergence_all_seeds")

N_ASSAYS = 190
N_SEEDS = 20
N_EVALUATIONS = 144
CONDITIONS = (
    "alde_dnn_greedy",
    "alde_dnn_ucb",
    "alde_xgbens_greedy",
    "alde_xgbens_ucb",
    "evolvepro_rf",
    "plm_pca_rbf",
    "random_baseline",
)


def filter_table(source: Path, assays: list[str], destination: Path) -> int:
    """Copy ``source`` to ``destination`` keeping ``assays``, one row group per assay.

    The source schema is preserved exactly, so the copy differs from the source only in
    which assays it holds.
    """
    frame = pd.read_parquet(source)
    schema = pq.ParquetFile(source).schema_arrow
    by_assay = dict(tuple(frame.groupby("dataset", sort=False)))
    missing = [a for a in assays if a not in by_assay]
    if missing:
        raise KeyError(f"{source.name}: no rows for {len(missing)} assays: {missing[:5]}")

    n_rows = 0
    with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
        for assay in assays:
            table = pa.Table.from_pandas(
                by_assay[assay].reset_index(drop=True), schema=schema, preserve_index=False
            )
            writer.write_table(table)
            n_rows += table.num_rows
    return n_rows


def check_design(results: pd.DataFrame, convergence: pd.DataFrame) -> None:
    """Fail unless the filtered copy is the complete 190 x 7 x 20 design."""
    campaigns = N_ASSAYS * len(CONDITIONS) * N_SEEDS
    if len(results) != campaigns:
        raise ValueError(f"results: {len(results)} rows, expected {campaigns}")
    if sorted(results["combo_label"].unique()) != sorted(CONDITIONS):
        raise ValueError(f"conditions {sorted(results['combo_label'].unique())} != {CONDITIONS}")
    if results["seed"].nunique() != N_SEEDS:
        raise ValueError(f"results: {results['seed'].nunique()} seeds, expected {N_SEEDS}")
    if not (results["n_evaluations"] == N_EVALUATIONS).all():
        raise ValueError(f"results: n_evaluations is not {N_EVALUATIONS} in every row")
    if len(convergence) != campaigns * N_EVALUATIONS:
        raise ValueError(
            f"convergence: {len(convergence)} rows, expected {campaigns * N_EVALUATIONS}"
        )
    sizes = convergence.groupby(["dataset", "combo_label", "seed"]).size()
    if not (sizes == N_EVALUATIONS).all():
        raise ValueError(f"incomplete campaigns:\n{sizes[sizes != N_EVALUATIONS]}")


def main() -> None:
    """Filter both tables, verify the design, and write the source checksums."""
    assays = selected_assays(MANIFEST_CSV)
    if len(assays) != N_ASSAYS:
        raise ValueError(f"manifest selected {len(assays)} assays, expected {N_ASSAYS}")

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    counts = {
        name: filter_table(SOURCE_DIR / f"{name}.parquet", assays, DEST_DIR / f"{name}.parquet")
        for name in TABLES
    }
    check_design(*(pd.read_parquet(DEST_DIR / f"{name}.parquet") for name in TABLES))

    write_checksums(
        {SOURCE_DIR / f"{name}.parquet": sha256(SOURCE_DIR / f"{name}.parquet") for name in TABLES},
        SOURCE_DIR,
        CHECKSUMS,
    )

    print(f"{len(assays)} assays")
    for name, n_rows in counts.items():
        print(f"{(DEST_DIR / f'{name}.parquet').relative_to(REPO_ROOT)}: {n_rows:,} rows")


if __name__ == "__main__":
    main()
