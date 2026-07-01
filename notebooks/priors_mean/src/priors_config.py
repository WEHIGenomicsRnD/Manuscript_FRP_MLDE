"""Shared configuration for the zero-shot prior-mean BO analysis.

Datasets, prior conditions, plotting labels/colours, and the paths to the
self-contained data built by ``build_priors_data.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

#: Repo root = three levels up from this file (notebooks/priors_mean/src/).
REPO_ROOT = Path(__file__).resolve().parents[3]

# Make the installed-style package importable so the shared frp_mlde utilities
# (e.g. statistics) can be reused regardless of how these modules are launched.
_SRC_ROOT = REPO_ROOT / "src"
if _SRC_ROOT.exists() and str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

DATA_DIR = REPO_ROOT / "data" / "priors_mean"
BO_DIR = DATA_DIR / "bo"
SCORES_DIR = DATA_DIR / "scores"

NOTEBOOK_DIR = REPO_ROOT / "notebooks" / "priors_mean"
ARTIFACTS_DIR = NOTEBOOK_DIR / "artifacts"
OUTPUT_DIR = NOTEBOOK_DIR / "output"

# --------------------------------------------------------------------------- #
# Datasets and conditions
# --------------------------------------------------------------------------- #

#: The five ProteinGym datasets used in the analysis.
DATASETS: list[str] = ["grb2", "mthr", "oxda", "phot", "rask"]

#: Representative dataset highlighted in single-protein (main-figure) panels.
EXAMPLE_DATASET: str = "phot"

#: Top-n sequences used for the pooled top-n activity figure (one BO batch).
TOP_N: int = 24

#: All prior conditions, in plotting order.
CONDITION_ORDER: list[str] = [
    "no_prior",
    "corrected_pmms",
    "uncorrected_pmms",
    "esmif",
    "scrambled_pmms",
    "scrambled_esmif",
    "oracle_dms",
]

#: Head-to-head conditions emphasised in the main-figure candidate panels.
MAIN_CONDITIONS: list[str] = ["no_prior", "uncorrected_pmms", "esmif"]

CONDITION_LABELS: dict[str, str] = {
    "no_prior": "No prior",
    "corrected_pmms": "pMMS (corrected)",
    "uncorrected_pmms": "pMMS (raw)",
    "esmif": "ESM-IF1",
    "scrambled_pmms": "Scrambled pMMS",
    "scrambled_esmif": "Scrambled ESM-IF1",
    "oracle_dms": "Oracle DMS",
}

_DARK2 = plt.get_cmap("Dark2")
CONDITION_COLORS: dict[str, tuple] = {
    cond: _DARK2(idx) for idx, cond in enumerate(CONDITION_ORDER)
}

#: Score column -> axis label for the zero-shot score / DMS correlation plots.
SCORE_LABELS: dict[str, str] = {
    "pmms_score": "pMMS (raw)",
    "pmms_corrected": "pMMS (corrected)",
    "esmif_llr": "ESM-IF1 LLR",
    "pmms_corrected_scrambled": "Scrambled pMMS",
    "esmif_llr_scrambled": "Scrambled ESM-IF1",
}


def active_conditions(present: set[str], order: list[str] | None = None) -> list[str]:
    """Return ``order`` filtered to the conditions actually ``present`` in the data."""
    return [c for c in (order or CONDITION_ORDER) if c in present]
