"""Data loading and metric computation for the zero-shot prior-mean BO analysis.

All loaders read the self-contained tables under ``data/priors_mean`` produced by
``build_priors_data.py``. Each returns a tidy :class:`pandas.DataFrame`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from frp_mlde.priors_mean.config import (
    BO_DIR,
    DATASETS,
    SCORE_CONDITION_MAP,
    SCORES_DIR,
)


def load_convergence(datasets: list[str] | None = None) -> pd.DataFrame:
    """Load and concatenate per-eval BO convergence records for ``datasets``.

    Columns: ``dataset, condition, seed, eval_idx, iteration, fitness_at_eval,
    best_so_far``.
    """
    frames = []
    for dataset in datasets or DATASETS:
        path = BO_DIR / dataset / "convergence_all_seeds.csv.gz"
        if not path.exists():
            warnings.warn(f"Missing convergence for '{dataset}': {path}")
            continue
        df = pd.read_csv(path)
        if "dataset" not in df.columns:
            df["dataset"] = dataset
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_alpha_trajectories(datasets: list[str] | None = None) -> pd.DataFrame:
    """Load learnable-alpha (prior weight) trajectories, one row per iteration.

    Parses the JSON ``alpha_trajectory`` list stored in ``results_all_seeds.csv``.
    Columns: ``dataset, condition, seed, iteration, alpha``.
    """
    rows: list[dict] = []
    for dataset in datasets or DATASETS:
        path = BO_DIR / dataset / "results_all_seeds.csv"
        if not path.exists():
            warnings.warn(f"Missing results for '{dataset}': {path}")
            continue
        res_df = pd.read_csv(path)
        if "alpha_trajectory" not in res_df.columns:
            continue
        for _, r in res_df.iterrows():
            raw = r.get("alpha_trajectory", "[]")
            try:
                traj = json.loads(raw) if isinstance(raw, str) else []
            except (json.JSONDecodeError, TypeError):
                traj = []
            for i, a in enumerate(traj):
                rows.append(
                    {
                        "dataset": r["dataset"],
                        "condition": r["condition"],
                        "seed": int(r["seed"]),
                        "iteration": i + 1,
                        "alpha": float(a),
                    }
                )
    return pd.DataFrame(rows, columns=["dataset", "condition", "seed", "iteration", "alpha"])


def load_scores(datasets: list[str] | None = None) -> pd.DataFrame:
    """Load slim zero-shot-score / oracle-DMS tables and tag each with its dataset.

    Columns: score columns (``pmms_score`` etc.), ``DMS_score``, ``dataset``.
    """
    frames = []
    for dataset in datasets or DATASETS:
        path = SCORES_DIR / f"{dataset}_scores_dms.csv"
        if not path.exists():
            warnings.warn(f"Missing scores for '{dataset}': {path}")
            continue
        df = pd.read_csv(path)
        df["dataset"] = dataset
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def oracle_minmax(conv_df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-dataset (min, max) of empirical ``best_so_far`` for normalisation."""
    if conv_df.empty:
        return {}, {}
    agg = conv_df.groupby("dataset")["best_so_far"].agg(["min", "max"])
    return agg["min"].to_dict(), agg["max"].to_dict()


def _normalise(value: float, lo: float, hi: float) -> float:
    """Min-max normalise ``value`` into [0, 1]; return 0.0 for a degenerate range."""
    rng = hi - lo
    return (value - lo) / rng if rng > 1e-8 else 0.0


def add_normalised_best(
    conv_df: pd.DataFrame,
    min_map: dict[str, float],
    max_map: dict[str, float],
) -> pd.DataFrame:
    """Return ``conv_df`` with a ``best_so_far_norm`` column (per-dataset min-max)."""
    if conv_df.empty:
        return conv_df
    out = conv_df.copy()
    out["best_so_far_norm"] = [
        _normalise(bsf, min_map.get(ds, 0.0), max_map.get(ds, 1.0))
        for bsf, ds in zip(out["best_so_far"], out["dataset"])
    ]
    return out


def _cumulative_mean_curve(sub: pd.DataFrame, iters: list) -> dict[object, float]:
    """Running mean of ``fitness_at_eval`` up to each iteration, raw scale.

    Keyed by iteration; iterations before the first observed evaluation are
    omitted (mirrors ``best_so_far``, which is likewise undefined until data
    exists). Shared by :func:`compute_run_metrics` (per-seed scalar summary)
    and :func:`~frp_mlde.priors_mean.plots._cumulative_seed_means` (per-seed
    trajectory for plotting).
    """
    by_iter = sub.groupby("iteration")["fitness_at_eval"]
    cum_sum, cum_count, curve = 0.0, 0, {}
    for it in iters:
        batch = by_iter.get_group(it).dropna() if it in by_iter.groups else []
        cum_sum += float(np.sum(batch))
        cum_count += len(batch)
        if cum_count > 0:
            curve[it] = cum_sum / cum_count
    return curve


def compute_run_metrics(
    conv_df: pd.DataFrame,
    min_map: dict[str, float],
    max_map: dict[str, float],
) -> pd.DataFrame:
    """Per (condition, dataset, seed) final-best, AUCC and cumulative-mean AUC.

    AUCC is the mean best-so-far across iterations (area under the convergence
    curve / n_iters) — convergence *speed* to the best variant found so far.
    ``cum_mean_auc`` is the analogous area under the *cumulative-mean* curve
    (the running mean of every evaluated variant, not just the best-so-far),
    averaged across iterations: it captures whether a prior wastes early
    batches proposing poor variants, a distinct failure mode from slow
    convergence (cf. the early-batch dip for uninformative priors in the
    per-dataset cumulative-mean trajectory plots).

    Columns: ``condition, dataset, seed, final_best, aucc, cum_mean_auc,
    final_best_norm, aucc_norm, cum_mean_auc_norm, n_iters``.
    """
    if conv_df.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for (cond, ds, seed), grp in conv_df.groupby(["condition", "dataset", "seed"]):
        grp_sorted = grp.sort_values("iteration")
        bsf = grp_sorted["best_so_far"].to_numpy()
        if bsf.size == 0:
            continue
        lo, hi = min_map.get(ds, 0.0), max_map.get(ds, 1.0)
        final_best = float(bsf[-1])
        aucc = float(np.mean(bsf))
        iters = sorted(grp_sorted["iteration"].unique())
        cm_curve = _cumulative_mean_curve(grp_sorted, iters)
        cum_mean_auc = float(np.mean(list(cm_curve.values()))) if cm_curve else float("nan")
        rows.append(
            {
                "condition": cond,
                "dataset": ds,
                "seed": int(seed),
                "final_best": final_best,
                "aucc": aucc,
                "cum_mean_auc": cum_mean_auc,
                "final_best_norm": _normalise(final_best, lo, hi),
                "aucc_norm": _normalise(aucc, lo, hi),
                "cum_mean_auc_norm": _normalise(cum_mean_auc, lo, hi),
                "n_iters": int(bsf.size),
            }
        )
    return pd.DataFrame(rows)


#: Spearman correlation of the oracle DMS score with itself — the informativeness
#: of the ``oracle_dms`` upper-bound condition, which has no zero-shot score column.
_ORACLE_INFORMATIVENESS: float = 1.0


def informativeness_by_dataset(
    scores_df: pd.DataFrame,
    *,
    datasets: list[str] | None = None,
    include_oracle: bool = True,
) -> pd.DataFrame:
    """Rank informativeness of each prior: Spearman(prior score, oracle DMS) per dataset.

    The Bayesian-optimization prior mean exploits the *rank* of the zero-shot score,
    so Spearman ρ (not Pearson) is the natural axis against which to test whether a
    prior helps. Scrambled priors appear here with ρ ≈ 0 by construction (the score /
    position mapping is permuted), and — when ``include_oracle`` — the ``oracle_dms``
    condition is added at ρ = 1 (DMS vs. itself). Together these anchor the extremes
    of the informativeness axis.

    Columns: ``dataset, condition, score_col, spearman, p_value, n``.
    """
    if scores_df.empty:
        return pd.DataFrame()
    if datasets is None:
        present = set(scores_df["dataset"])
        datasets = [d for d in DATASETS if d in present]
        datasets += [d for d in scores_df["dataset"].unique() if d not in set(datasets)]
    rows: list[dict] = []
    for dataset in datasets:
        sub = scores_df[scores_df["dataset"] == dataset]
        if sub.empty:
            continue
        y = sub["DMS_score"].to_numpy()
        for score_col, condition in SCORE_CONDITION_MAP.items():
            if score_col not in sub.columns:
                continue
            x = sub[score_col].to_numpy()
            rho, p = stats.spearmanr(x, y, nan_policy="omit")
            n = int(np.sum(~np.isnan(x) & ~np.isnan(y)))
            rows.append(
                {
                    "dataset": dataset,
                    "condition": condition,
                    "score_col": score_col,
                    "spearman": float(rho),
                    "p_value": float(p),
                    "n": n,
                }
            )
        if include_oracle:
            rows.append(
                {
                    "dataset": dataset,
                    "condition": "oracle_dms",
                    "score_col": "DMS_score",
                    "spearman": _ORACLE_INFORMATIVENESS,
                    "p_value": 0.0,
                    "n": int(np.sum(~np.isnan(y))),
                }
            )
    return pd.DataFrame(rows)


def regret_reduction(
    run_metrics_df: pd.DataFrame,
    metric: str = "aucc_norm",
    *,
    min_headroom: float = 0.02,
) -> pd.DataFrame:
    """Per-seed fractional regret reduction of each prior condition vs. ``no_prior``.

    Regret is the shortfall of a normalised metric from its optimum::

        regret = 1 - metric        (metric in [0, 1]; 1 = best achievable)

    and the *fractional regret reduction* of a prior on a seed is the paired
    improvement over ``no_prior`` expressed as a fraction of the headroom that
    ``no_prior`` leaves on the table::

        benefit = (metric_prior - metric_no_prior) / (1 - mean_seed[metric_no_prior])

    The denominator is the per-dataset mean ``no_prior`` headroom, so ``benefit`` is a
    linear rescaling of the seed-matched paired difference (``metric_prior -
    metric_no_prior``): a paired test on either is equivalent. Normalising by headroom
    makes the benefit comparable across datasets and removes the ceiling artefact where
    a near-optimal ``no_prior`` baseline leaves almost no room to improve. Cells whose
    ``no_prior`` headroom is below ``min_headroom`` (effectively saturated) yield
    ``NaN`` benefit and should be excluded from cross-dataset comparison.

    ``metric`` is ``"aucc_norm"`` (cumulative-regret reduction — convergence speed) or
    ``"final_best_norm"`` (terminal-regret reduction — best variant found).

    Columns: ``dataset, condition, seed, metric_prior, metric_no_prior, paired_diff,
    benefit, headroom``.
    """
    if run_metrics_df.empty or "no_prior" not in set(run_metrics_df["condition"]):
        return pd.DataFrame()
    rows: list[dict] = []
    for dataset, sub in run_metrics_df.groupby("dataset"):
        ref = sub[sub["condition"] == "no_prior"].set_index("seed")[metric]
        if ref.empty:
            continue
        headroom = 1.0 - float(ref.mean())
        for condition in sub["condition"].unique():
            if condition == "no_prior":
                continue
            alt = sub[sub["condition"] == condition].set_index("seed")[metric]
            common = ref.index.intersection(alt.index)
            if common.empty:
                continue
            for seed in common:
                diff = float(alt.loc[seed] - ref.loc[seed])
                benefit = diff / headroom if headroom > min_headroom else float("nan")
                rows.append(
                    {
                        "dataset": dataset,
                        "condition": condition,
                        "seed": int(seed),
                        "metric_prior": float(alt.loc[seed]),
                        "metric_no_prior": float(ref.loc[seed]),
                        "paired_diff": diff,
                        "benefit": benefit,
                        "headroom": headroom,
                    }
                )
    return pd.DataFrame(rows)
