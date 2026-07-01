"""Statistical summary tables for the zero-shot prior-mean BO analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from priors_config import CONDITION_LABELS, CONDITION_ORDER, DATASETS, active_conditions


def final_best_summary(run_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Condition x dataset table of ``mean ± std`` of normalised final-best fitness."""
    if run_metrics_df.empty:
        return pd.DataFrame()
    present = set(run_metrics_df["condition"])
    rows: list[dict] = []
    for cond in active_conditions(present):
        row = {"Condition": CONDITION_LABELS.get(cond, cond)}
        for ds in DATASETS:
            vals = run_metrics_df[
                (run_metrics_df["condition"] == cond) & (run_metrics_df["dataset"] == ds)
            ]["final_best_norm"].to_numpy()
            row[ds.upper()] = f"{vals.mean():.3f} ± {vals.std():.3f}" if vals.size else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def wilcoxon_vs_no_prior(
    run_metrics_df: pd.DataFrame, min_seeds: int = 5
) -> pd.DataFrame:
    """One-sided Wilcoxon (condition > ``no_prior``) per dataset, BH-FDR corrected.

    Tests whether each prior condition achieves higher normalised final-best than
    ``no_prior`` across seeds. Returns a tidy table with raw and BH q-values.
    """
    if run_metrics_df.empty or "no_prior" not in set(run_metrics_df["condition"]):
        return pd.DataFrame()

    present = set(run_metrics_df["condition"])
    test_conds = [c for c in active_conditions(present) if c != "no_prior"]
    rows: list[dict] = []
    for ds in DATASETS:
        ref = (
            run_metrics_df[(run_metrics_df["condition"] == "no_prior") & (run_metrics_df["dataset"] == ds)]
            .sort_values("seed")["final_best_norm"].to_numpy()
        )
        for cond in test_conds:
            alt = (
                run_metrics_df[(run_metrics_df["condition"] == cond) & (run_metrics_df["dataset"] == ds)]
                .sort_values("seed")["final_best_norm"].to_numpy()
            )
            n = min(len(ref), len(alt))
            if n < min_seeds:
                continue
            try:
                _, p_raw = stats.wilcoxon(ref[:n], alt[:n], alternative="less")
            except ValueError:
                p_raw = float("nan")
            rows.append({
                "Dataset": ds.upper(),
                "Condition": CONDITION_LABELS.get(cond, cond),
                "Mean (no_prior)": round(float(ref[:n].mean()), 3),
                "Mean (condition)": round(float(alt[:n].mean()), 3),
                "p_raw": p_raw,
                "n_seeds": n,
            })
    if not rows:
        return pd.DataFrame()

    p_raw = np.array([r["p_raw"] for r in rows])
    valid = ~np.isnan(p_raw)
    q = np.full(p_raw.shape, np.nan)
    if valid.any():
        q[valid] = multipletests(p_raw[valid], alpha=0.05, method="fdr_bh")[1]
    for i, r in enumerate(rows):
        r["p_value (raw)"] = round(float(p_raw[i]), 3) if valid[i] else np.nan
        r["q_value (BH)"] = round(float(q[i]), 3) if valid[i] else np.nan
        r["q < 0.05"] = "✓" if (valid[i] and q[i] < 0.05) else ""
        del r["p_raw"]
    return pd.DataFrame(rows)
