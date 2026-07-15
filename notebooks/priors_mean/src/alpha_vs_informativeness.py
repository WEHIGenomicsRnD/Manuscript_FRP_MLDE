#!/usr/bin/env python
"""Correlate the GP's learned prior weight (alpha) with prior informativeness.

Supports the manuscript claim that "the GP's learned per-dataset prior weight
(alpha) tracked this same informativeness" (Fig S5e / ``sup:prior`` e). It mirrors
the benefit-vs-informativeness trend (:func:`frp_mlde.priors_mean.stats.informativeness_benefit_trend`,
Fig 3f) so the two results are directly comparable: for each (dataset x condition)
cell it pairs the final learned ``alpha`` (mean over seeds of the last-iteration
value) with the prior's rank informativeness (Spearman rho of the zero-shot score
with the oracle DMS fitness), then reports the cross-cell correlation over the same
nested condition sets (real priors -> + scrambled -> + oracle = full range).

Unlike the benefit trend, the correlation here is already significant for the
real-priors-only band -- the GP up-weights informative priors even where that does
not translate into large regret reduction.

Outputs:
    ``notebooks/priors_mean/output/alpha_informativeness_cells.csv``  per-cell table
    ``notebooks/priors_mean/output/alpha_informativeness_trend.csv``  nested-group trend

Run::

    source scripts/activate_env.sh
    python notebooks/priors_mean/src/alpha_vs_informativeness.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats

from frp_mlde.priors_mean import config as cfg
from frp_mlde.priors_mean import data as pdata
from frp_mlde.priors_mean.stats import REAL_PRIOR_CONDITIONS

#: Nested condition sets, identical to the benefit-vs-informativeness trend so the
#: alpha and benefit correlations are read on the same footing.
CONDITION_GROUPS: dict[str, list[str]] = {
    "real priors": REAL_PRIOR_CONDITIONS,
    "+ scrambled": REAL_PRIOR_CONDITIONS + ["scrambled_pmms", "scrambled_esmif"],
    "+ oracle (full range)": REAL_PRIOR_CONDITIONS
    + ["scrambled_pmms", "scrambled_esmif", "oracle_dms"],
}

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"


def final_alpha_by_cell(alpha_df: pd.DataFrame) -> pd.DataFrame:
    """Final learned alpha per (dataset, condition): last iteration, mean over seeds."""
    last = alpha_df.groupby(["dataset", "condition", "seed"])["iteration"].transform("max")
    final = alpha_df[alpha_df["iteration"] == last]
    return (
        final.groupby(["dataset", "condition"])["alpha"]
        .mean()
        .reset_index(name="alpha_final")
    )


def alpha_informativeness_cells(
    alpha_df: pd.DataFrame, info_df: pd.DataFrame
) -> pd.DataFrame:
    """Pair final alpha with informativeness (Spearman rho with oracle DMS) per cell."""
    cells = final_alpha_by_cell(alpha_df).merge(
        info_df[["dataset", "condition", "spearman"]],
        on=["dataset", "condition"],
        how="inner",
    )
    return cells.rename(columns={"spearman": "informativeness"})


def alpha_informativeness_trend(cells: pd.DataFrame) -> pd.DataFrame:
    """Cross-cell correlation of alpha with informativeness over nested condition sets."""
    rows: list[dict] = []
    for name, conds in CONDITION_GROUPS.items():
        sub = cells[cells["condition"].isin(conds)].dropna(
            subset=["informativeness", "alpha_final"]
        )
        if len(sub) < 3:
            rows.append({"group": name, "n_cells": len(sub)})
            continue
        sr, sp = stats.spearmanr(sub["informativeness"], sub["alpha_final"])
        pr, pp = stats.pearsonr(sub["informativeness"], sub["alpha_final"])
        rows.append(
            {
                "group": name,
                "n_cells": len(sub),
                "spearman": sr,
                "spearman_p": sp,
                "pearson": pr,
                "pearson_p": pp,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Compute and persist the alpha-vs-informativeness cell table and trend."""
    alpha_df = pdata.load_alpha_trajectories()
    scores_df = pdata.load_scores()
    info_df = pdata.informativeness_by_dataset(scores_df, include_oracle=True)

    cells = alpha_informativeness_cells(alpha_df, info_df)
    trend = alpha_informativeness_trend(cells)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cells.to_csv(OUTPUT_DIR / "alpha_informativeness_cells.csv", index=False)
    trend.to_csv(OUTPUT_DIR / "alpha_informativeness_trend.csv", index=False)

    print(
        f"cells: {len(cells)} "
        f"({cells['dataset'].nunique()} datasets x {cells['condition'].nunique()} conditions)"
    )
    print("\n=== alpha_final vs informativeness ===")
    print(trend.round(4).to_string(index=False))
    print(
        "\nsaved output/alpha_informativeness_cells.csv, "
        "output/alpha_informativeness_trend.csv"
    )


if __name__ == "__main__":
    main()
