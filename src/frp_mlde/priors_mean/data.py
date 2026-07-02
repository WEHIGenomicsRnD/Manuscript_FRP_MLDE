"""Data loading and metric computation for the zero-shot prior-mean BO analysis.

All loaders read the self-contained tables under ``data/priors_mean`` produced by
``build_priors_data.py``. Each returns a tidy :class:`pandas.DataFrame`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from frp_mlde.priors_mean.config import (
    BO_DIR,
    DATASETS,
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
    exists). Used by :func:`~frp_mlde.priors_mean.plots._cumulative_seed_means`
    for the per-dataset cumulative-mean trajectory plot.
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
    """Per (condition, dataset, seed) final-best and AUCC, raw and normalised.

    AUCC is the mean best-so-far across iterations (area under the convergence
    curve / n_iters). Columns: ``condition, dataset, seed, final_best, aucc,
    final_best_norm, aucc_norm, n_iters``.
    """
    if conv_df.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for (cond, ds, seed), grp in conv_df.groupby(["condition", "dataset", "seed"]):
        bsf = grp.sort_values("iteration")["best_so_far"].to_numpy()
        if bsf.size == 0:
            continue
        lo, hi = min_map.get(ds, 0.0), max_map.get(ds, 1.0)
        final_best = float(bsf[-1])
        aucc = float(np.mean(bsf))
        rows.append(
            {
                "condition": cond,
                "dataset": ds,
                "seed": int(seed),
                "final_best": final_best,
                "aucc": aucc,
                "final_best_norm": _normalise(final_best, lo, hi),
                "aucc_norm": _normalise(aucc, lo, hi),
                "n_iters": int(bsf.size),
            }
        )
    return pd.DataFrame(rows)
