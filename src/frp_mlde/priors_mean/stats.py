"""Statistical summary tables for the zero-shot prior-mean BO analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from frp_mlde.priors_mean.config import CONDITION_LABELS, DATASETS, active_conditions
from frp_mlde.priors_mean.data import informativeness_by_dataset, regret_reduction
from frp_mlde.statistics.analysis import apply_benjamini_hochberg

#: Real zero-shot priors (exclude scrambled negative controls and the oracle
#: upper bound) — the intermediate-informativeness band of the benefit/ρ trend.
REAL_PRIOR_CONDITIONS: list[str] = ["corrected_pmms", "uncorrected_pmms", "esmif"]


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
    ref_df = run_metrics_df[run_metrics_df["condition"] == "no_prior"]
    rows: list[dict] = []
    for ds in DATASETS:
        ref = ref_df[ref_df["dataset"] == ds].sort_values("seed")["final_best_norm"].to_numpy()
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
        q[valid] = apply_benjamini_hochberg(p_raw[valid].tolist(), alpha=0.05)["adjusted_p_values"]
    for i, r in enumerate(rows):
        r["p_value (raw)"] = round(float(p_raw[i]), 3) if valid[i] else np.nan
        r["q_value (BH)"] = round(float(q[i]), 3) if valid[i] else np.nan
        r["q < 0.05"] = "✓" if (valid[i] and q[i] < 0.05) else ""
        del r["p_raw"]
    return pd.DataFrame(rows)


def raw_vs_corrected_pmms_by_landscape(
    run_metrics_df: pd.DataFrame,
    metrics: tuple[str, ...] = ("final_best_norm", "cum_mean_auc_norm"),
) -> pd.DataFrame:
    """Dataset-level paired test: raw vs. corrected pMMS across the nine landscapes.

    A per-dataset paired Wilcoxon on the 25 seed-matched replicates (as in
    :func:`wilcoxon_vs_no_prior`) treats every seed as independent evidence, but seeds
    within one dataset share the same fitness landscape and BO scaffold and are not
    independent trials of *"is raw generally better than corrected"* -- pooling them for
    a cross-landscape claim is pseudoreplication. This instead collapses each dataset to
    its 25-seed mean (one independent observation per landscape) and runs a paired
    two-sided Wilcoxon signed-rank test plus an exact sign test across the nine dataset
    means, with Cohen's d_z (mean paired difference / SD of paired differences) as the
    effect size.

    Columns: ``metric, n_datasets, mean_diff (raw - corrected), n_positive (raw >
    corrected), wilcoxon_p, sign_test_p, cohens_dz``.
    """
    if run_metrics_df.empty:
        return pd.DataFrame()
    both = run_metrics_df[run_metrics_df["condition"].isin(["uncorrected_pmms", "corrected_pmms"])]
    rows: list[dict] = []
    for metric in metrics:
        ds_means = both.groupby(["dataset", "condition"])[metric].mean().unstack("condition")
        ds_means = ds_means.dropna(subset=["uncorrected_pmms", "corrected_pmms"])
        n = int(ds_means.shape[0])
        if n < 3:
            continue
        raw, corrected = ds_means["uncorrected_pmms"].to_numpy(), ds_means["corrected_pmms"].to_numpy()
        diff = raw - corrected
        if np.allclose(diff, 0.0):
            p_wilcoxon = 1.0
        else:
            try:
                _, p_wilcoxon = stats.wilcoxon(raw, corrected)
            except ValueError:
                p_wilcoxon = float("nan")
        n_pos = int((diff > 0).sum())
        p_sign = stats.binomtest(n_pos, n=n, p=0.5).pvalue
        sd = float(diff.std(ddof=1))
        dz = float(diff.mean() / sd) if sd > 0 else float("nan")
        rows.append({
            "metric": metric,
            "n_datasets": n,
            "mean_diff (raw - corrected)": round(float(diff.mean()), 4),
            "n_positive (raw > corrected)": n_pos,
            "wilcoxon_p": round(float(p_wilcoxon), 4),
            "sign_test_p": round(float(p_sign), 4),
            "cohens_dz": round(dz, 3) if not np.isnan(dz) else float("nan"),
        })
    return pd.DataFrame(rows)


def regret_reduction_summary(
    run_metrics_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    metric: str = "aucc_norm",
    *,
    min_seeds: int = 5,
) -> pd.DataFrame:
    """Per (dataset, condition) benefit vs. ``no_prior`` with a paired test and ρ.

    For each prior condition and dataset this joins:

    * the mean/SEM fractional regret reduction (``benefit``) from
      :func:`~frp_mlde.priors_mean.data.regret_reduction`;
    * a two-sided paired Wilcoxon on the seed-matched ``paired_diff`` (does the prior
      change the metric relative to ``no_prior``?), BH-FDR corrected across all cells;
    * the prior's rank informativeness ``spearman`` (Spearman ρ with oracle DMS).

    The result is the tidy backing table for the benefit-vs-informativeness figure and
    the trend test. Columns: ``dataset, condition, condition_label, spearman,
    benefit_mean, benefit_sem, n_seeds, paired_diff_mean, p_value (raw), q_value (BH),
    q < 0.05, headroom``.
    """
    rr = regret_reduction(run_metrics_df, metric)
    info = informativeness_by_dataset(scores_df)
    if rr.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for (dataset, condition), grp in rr.groupby(["dataset", "condition"]):
        benefit = grp["benefit"].to_numpy()
        diff = grp["paired_diff"].to_numpy()
        n = int(grp.shape[0])
        if n < min_seeds:
            continue
        # Saturated cells (headroom below threshold) carry all-NaN benefit; report NaN
        # summaries without invoking nanmean/nanstd on an empty slice.
        finite = benefit[~np.isnan(benefit)]
        benefit_mean = float(finite.mean()) if finite.size else float("nan")
        benefit_sem = (
            float(finite.std() / np.sqrt(finite.size)) if finite.size > 1 else float("nan")
        )
        # Two-sided paired Wilcoxon on the raw paired differences (benefit is a linear
        # rescaling of these, so the test is identical but robust to the NaN benefit of
        # a saturated cell); degenerate all-zero differences are treated as p = 1.
        if np.allclose(diff, 0.0):
            p_raw = 1.0
        else:
            try:
                _, p_raw = stats.wilcoxon(diff, alternative="two-sided")
            except ValueError:
                p_raw = float("nan")
        rows.append(
            {
                "dataset": dataset,
                "condition": condition,
                "condition_label": CONDITION_LABELS.get(condition, condition),
                "benefit_mean": benefit_mean,
                "benefit_sem": benefit_sem,
                "n_seeds": n,
                "paired_diff_mean": float(np.mean(diff)),
                "headroom": float(grp["headroom"].iloc[0]),
                "p_raw": p_raw,
            }
        )
    if not rows:
        return pd.DataFrame()

    p_raw = np.array([r["p_raw"] for r in rows])
    valid = ~np.isnan(p_raw)
    q = np.full(p_raw.shape, np.nan)
    if valid.any():
        q[valid] = apply_benjamini_hochberg(p_raw[valid].tolist(), alpha=0.05)[
            "adjusted_p_values"
        ]
    for i, r in enumerate(rows):
        r["p_value (raw)"] = round(float(p_raw[i]), 4) if valid[i] else np.nan
        r["q_value (BH)"] = round(float(q[i]), 4) if valid[i] else np.nan
        r["q < 0.05"] = "✓" if (valid[i] and q[i] < 0.05) else ""
        del r["p_raw"]

    out = pd.DataFrame(rows)
    if not info.empty:
        out = out.merge(
            info[["dataset", "condition", "spearman"]],
            on=["dataset", "condition"],
            how="left",
        )
    return out


def informativeness_benefit_trend(cell_summary: pd.DataFrame) -> pd.DataFrame:
    """Test whether benefit rises with prior informativeness, blocked by dataset.

    Tests the central hypothesis — *benefit rises with prior informativeness* — over
    three nested groups of (dataset × condition) cells:

    * ``real priors`` — the intermediate-informativeness zero-shot priors only;
    * ``+ scrambled`` — adds the ρ ≈ 0 negative-control anchor;
    * ``+ oracle`` — adds the ρ = 1 upper-bound anchor (full informativeness range).

    Cells sharing a dataset are not independent — they come from the same fitness
    landscape and share the same BO run noise — so pooling all (dataset × condition)
    cells into a single Spearman/Pearson call pseudoreplicates: the effective sample
    size is the number of datasets, not the number of cells. Instead, for each group we
    compute one within-dataset Spearman rho (informativeness vs. benefit, across that
    dataset's conditions) per dataset, then run a one-sample Wilcoxon signed-rank test
    on those per-dataset rhos against zero. This mirrors ``batch_size_trend_test`` in
    ``notebooks/batch_size/convergence_analysis.ipynb``, which blocks by dataset for the
    same reason.

    The full-range group is the primary test; the real-priors-only group is the honest
    caveat (whether the trend survives within the narrow band of realistic zero-shot
    scores, at only 3 conditions per dataset). Columns: ``group, n_datasets, n_cells,
    rho_mean, rho_sd, n_positive, wilcoxon_stat, wilcoxon_p``.
    """
    if cell_summary.empty:
        return pd.DataFrame()
    groups: dict[str, list[str]] = {
        "real priors": REAL_PRIOR_CONDITIONS,
        "+ scrambled": REAL_PRIOR_CONDITIONS + ["scrambled_pmms", "scrambled_esmif"],
        "+ oracle (full range)": REAL_PRIOR_CONDITIONS
        + ["scrambled_pmms", "scrambled_esmif", "oracle_dms"],
    }
    rows: list[dict] = []
    for name, conds in groups.items():
        sub = cell_summary[cell_summary["condition"].isin(conds)].dropna(
            subset=["spearman", "benefit_mean"]
        )
        rhos = []
        for _, g in sub.groupby("dataset"):
            if g.shape[0] < 3:
                continue
            rho, _ = stats.spearmanr(g["spearman"], g["benefit_mean"])
            if not np.isnan(rho):
                rhos.append(rho)
        rhos = np.array(rhos)
        if rhos.size < 3:
            continue
        w = stats.wilcoxon(rhos)
        rows.append(
            {
                "group": name,
                "n_datasets": int(rhos.size),
                "n_cells": int(sub.shape[0]),
                "rho_mean": round(float(rhos.mean()), 3),
                "rho_sd": round(float(rhos.std(ddof=1)), 3),
                "n_positive": int((rhos > 0).sum()),
                "wilcoxon_stat": float(w.statistic),
                "wilcoxon_p": float(f"{w.pvalue:.3g}"),
            }
        )
    return pd.DataFrame(rows)
