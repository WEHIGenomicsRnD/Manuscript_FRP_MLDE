"""Shared configuration for the zero-shot prior-mean BO analysis.

Datasets, prior conditions, plotting labels/colours, and the paths to the
self-contained data built by ``build_priors_data.py``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

#: Repo root = three levels up from this file (src/frp_mlde/priors_mean/).
REPO_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = REPO_ROOT / "data" / "priors_mean"
BO_DIR = DATA_DIR / "bo"
SCORES_DIR = DATA_DIR / "scores"

NOTEBOOK_DIR = REPO_ROOT / "notebooks" / "priors_mean"
ARTIFACTS_DIR = NOTEBOOK_DIR / "artifacts"
OUTPUT_DIR = NOTEBOOK_DIR / "output"

# --------------------------------------------------------------------------- #
# Datasets and conditions
# --------------------------------------------------------------------------- #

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

#: Representative dataset highlighted in single-protein (main-figure) panels.
EXAMPLE_DATASET: str = "phot"

#: Top-n sequences used for the pooled top-n activity figure (one BO batch).
TOP_N: int = 24

#: Dataset -> display name for plot titles, overriding the default upper-cased
#: dataset key (e.g. "phot" is the ProteinGym LOV-domain assay commonly known by
#: its construct name, CreiLOV).
DATASET_DISPLAY_NAMES: dict[str, str] = {
    "phot": "CreiLOV",
}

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

#: Condition labels for the main-figure single-protein panels, where only one
#: pMMS variant (raw) is shown alongside ESM-IF1, so the "(raw)" qualifier used
#: to disambiguate it from "pMMS (corrected)" in the full-condition supplement
#: plots is unnecessary.
MAIN_CONDITION_LABELS: dict[str, str] = {**CONDITION_LABELS, "uncorrected_pmms": "pMMS"}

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

#: Score column -> BO condition key, so score/DMS correlation plots reuse the
#: same ``CONDITION_COLORS`` / ``CONDITION_LABELS`` as the BO-convergence plots.
SCORE_CONDITION_MAP: dict[str, str] = {
    "pmms_score": "uncorrected_pmms",
    "pmms_corrected": "corrected_pmms",
    "esmif_llr": "esmif",
    "pmms_corrected_scrambled": "scrambled_pmms",
    "esmif_llr_scrambled": "scrambled_esmif",
}


def active_conditions(present: set[str], order: list[str] | None = None) -> list[str]:
    """Return ``order`` filtered to the conditions actually ``present`` in the data."""
    return [c for c in (order or CONDITION_ORDER) if c in present]


def dataset_label(dataset: str) -> str:
    """Display name for ``dataset`` in plot titles (``DATASET_DISPLAY_NAMES`` override, else upper-cased)."""
    return DATASET_DISPLAY_NAMES.get(dataset, dataset.upper())
