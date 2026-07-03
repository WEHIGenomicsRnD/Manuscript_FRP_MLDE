#!/usr/bin/env python
"""Build the self-contained ``data/priors_mean`` dataset for the manuscript.

This is a one-off ingestion script. It copies the (small) Bayesian-optimization
result files from the source ``mlde_prot`` repository and builds *slim* merged
zero-shot-score / oracle-DMS tables, dropping the large full-sequence column so
the whole analysis becomes reproducible from within this repository at a small
footprint.

Source repo (read-only):
    ``mlde_prot/notebooks/priors_mean/results/bo/{ds}/``          BO results
    ``mlde_prot/notebooks/priors_mean/results/precompute/{ds}/``  zero-shot scores
    ``mlde_prot/data/example/raw/proteingym/{DATASET}/oracle.csv.gz``  ground-truth DMS

Destination (this repo):
    ``data/priors_mean/bo/{ds}/``            BO results (copied verbatim)
    ``data/priors_mean/scores/{ds}_scores_dms.csv``  slim merged scores + DMS
    ``data/priors_mean/README.md``           provenance

Run once during setup::

    source scripts/activate_env.sh
    python notebooks/priors_mean/src/build_priors_data.py
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Source repo location; override with the PRIORS_SOURCE_REPO env var if it differs.
SOURCE_REPO = Path(
    os.environ.get(
        "PRIORS_SOURCE_REPO",
        "/home/users/allstaff/brown.d/vast_project_Protein/Repos/mlde_prot",
    )
)

# Destination repo root = three levels up from this file
# (notebooks/priors_mean/src/build_priors_data.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[3]
DEST_DATA_DIR = REPO_ROOT / "data" / "priors_mean"

#: The nine ProteinGym datasets used in the analysis.
DATASETS: list[str] = [
    "a4d664",
    "f7ybw8",
    "cbs",
    "ccr5",
    "msh2",
    "grb2",
    "ncap",
    "rask",
    "phot",
]

#: Short dataset key -> ProteinGym directory name (holds ``oracle.csv.gz``).
DATASET_PATH_MAP: dict[str, str] = {
    "a4d664": "A4D664_9INFA_Soh_2019",
    "f7ybw8": "F7YBW8_MESOW_Aakre_2015",
    "cbs": "CBS_HUMAN_Sun_2020",
    "ccr5": "CCR5_HUMAN_Gill_2023",
    "msh2": "MSH2_HUMAN_Jia_2020",
    "grb2": "GRB2_HUMAN_Faure_2021",
    "ncap": "NCAP_I34A1_Doud_2015",
    "rask": "RASK_HUMAN_Weng_2022_abundance",
    "phot": "PHOT_CHLRE_Chen_2023",
}

#: BO result files copied verbatim (drive convergence / alpha / AUCC figures).
BO_FILES: list[str] = ["convergence_all_seeds.csv.gz", "results_all_seeds.csv"]

#: Score columns to keep from ``zero_shot_scores.csv`` (the ``sequence`` column
#: is deliberately excluded — it is large and unused downstream).
SCORE_COLUMNS: list[str] = [
    "mutant",
    "n_mutations",
    "pmms_score",
    "pmms_corrected",
    "esmif_llr",
    "pmms_corrected_scrambled",
    "esmif_llr_scrambled",
]


def _source_paths(dataset: str) -> tuple[Path, Path, Path]:
    """Return (bo_dir, scores_csv, oracle_csv_gz) for ``dataset`` in the source repo."""
    priors = SOURCE_REPO / "notebooks" / "priors_mean"
    bo_dir = priors / "results" / "bo" / dataset
    scores_csv = priors / "results" / "precompute" / dataset / "zero_shot_scores.csv"
    oracle_csv = (
        SOURCE_REPO
        / "data"
        / "example"
        / "raw"
        / "proteingym"
        / DATASET_PATH_MAP[dataset]
        / "oracle.csv.gz"
    )
    return bo_dir, scores_csv, oracle_csv


def copy_bo_results(dataset: str) -> None:
    """Copy the small BO result files for ``dataset`` verbatim."""
    bo_dir, _, _ = _source_paths(dataset)
    dest_dir = DEST_DATA_DIR / "bo" / dataset
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in BO_FILES:
        src = bo_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing BO result: {src}")
        shutil.copy2(src, dest_dir / name)
    print(f"  [bo]     copied {len(BO_FILES)} files -> {dest_dir}")


def build_slim_scores(dataset: str) -> int:
    """Merge zero-shot scores with oracle DMS on ``mutant`` and write a slim CSV.

    Returns the number of rows written. The join is an inner merge (mirroring the
    source notebook) and the full-sequence column is never loaded.
    """
    _, scores_csv, oracle_csv = _source_paths(dataset)
    if not scores_csv.exists():
        raise FileNotFoundError(f"Missing scores: {scores_csv}")
    if not oracle_csv.exists():
        raise FileNotFoundError(f"Missing oracle: {oracle_csv}")

    scores = pd.read_csv(scores_csv, usecols=lambda c: c in SCORE_COLUMNS)
    oracle = pd.read_csv(oracle_csv, usecols=["mutant", "DMS_score"])

    merged = scores.merge(oracle, on="mutant", how="inner")

    # Round float columns: full precision is unnecessary for hexbin / correlation
    # plots and roughly halves the on-disk size of the largest tables.
    float_cols = merged.select_dtypes(include="float").columns
    merged[float_cols] = merged[float_cols].round(6)

    dest_dir = DEST_DATA_DIR / "scores"
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{dataset}_scores_dms.csv"
    merged.to_csv(out_path, index=False)
    print(f"  [scores] {len(merged):>7,} rows -> {out_path.name}")
    return len(merged)


def write_readme(row_counts: dict[str, int]) -> None:
    """Write a provenance README next to the copied data."""
    lines = [
        "# priors_mean data",
        "",
        "Self-contained inputs for `notebooks/priors_mean/zero_shot_prior_analysis.ipynb`",
        "(zero-shot GP prior-mean Bayesian-optimization benchmark).",
        "",
        "Built by `notebooks/priors_mean/src/build_priors_data.py` from the",
        f"`mlde_prot` repo at `{SOURCE_REPO}`.",
        "Origin: the `nextflow_bo/` and `nextflow_precompute/` pipelines.",
        "",
        "## Layout",
        "",
        "- `bo/{ds}/convergence_all_seeds.csv.gz` — per-eval best-so-far / fitness,",
        "  columns: `dataset, condition, seed, eval_idx, iteration, fitness_at_eval, best_so_far`.",
        "- `bo/{ds}/results_all_seeds.csv` — per-run summary incl. `alpha_trajectory` (JSON list).",
        "- `scores/{ds}_scores_dms.csv` — zero-shot scores merged with oracle DMS on `mutant`",
        "  (full `sequence` column dropped). Columns:",
        f"  `{', '.join(SCORE_COLUMNS)}, DMS_score`.",
        "",
        "## Datasets (rows in slim score table)",
        "",
    ]
    for ds in DATASETS:
        lines.append(f"- `{ds}` ({DATASET_PATH_MAP[ds]}): {row_counts.get(ds, 0):,} variants")
    lines.append("")
    (DEST_DATA_DIR / "README.md").write_text("\n".join(lines))
    print(f"  [readme] wrote {DEST_DATA_DIR / 'README.md'}")


def main() -> None:
    """Copy BO results and build slim score tables for all datasets."""
    print(f"Building priors_mean data -> {DEST_DATA_DIR}")
    DEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, int] = {}
    for dataset in DATASETS:
        print(f"[{dataset}]")
        copy_bo_results(dataset)
        row_counts[dataset] = build_slim_scores(dataset)
    write_readme(row_counts)
    print("Done.")


if __name__ == "__main__":
    main()
