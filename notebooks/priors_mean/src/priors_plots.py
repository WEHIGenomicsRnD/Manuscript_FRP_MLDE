"""Figure builders for the zero-shot prior-mean BO analysis.

Every public function returns a :class:`matplotlib.figure.Figure`; the caller is
responsible for saving. Logic is ported from the source marimo notebook, with the
repeated per-seed aggregation factored into shared helpers.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from priors_config import (
    CONDITION_COLORS,
    CONDITION_LABELS,
    CONDITION_ORDER,
    SCORE_LABELS,
    active_conditions,
)

# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _facet_grid(n_panels: int, n_cols: int = 3, panel: tuple[float, float] = (5, 4)):
    """Create a faceted figure/axes grid flattened to a 1-D list of axes."""
    n_rows = (n_panels + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(panel[0] * n_cols, panel[1] * n_rows), squeeze=False
    )
    return fig, axes.ravel().tolist(), n_rows, n_cols


def _seed_mean_std(
    sub: pd.DataFrame, iters: list, value_col: str
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std across seeds of ``value_col`` at each iteration in ``iters``."""
    seed_curves = {
        seed: dict(zip(g.sort_values("iteration")["iteration"], g.sort_values("iteration")[value_col]))
        for seed, g in sub.groupby("seed")
    }
    means, stds = [], []
    for it in iters:
        vals = [c[it] for c in seed_curves.values() if it in c]
        means.append(np.mean(vals) if vals else np.nan)
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)
    return np.asarray(means), np.asarray(stds)


def _cumulative_seed_means(
    sub: pd.DataFrame, iters: list, lo: float, hi: float
) -> dict[int, dict]:
    """Per-seed cumulative-mean (normalised) of ``fitness_at_eval`` up to each iter."""
    rng = hi - lo
    seed_means: dict[int, dict] = {}
    for seed, g in sub.groupby("seed"):
        g_sorted = g.sort_values(["iteration", "eval_idx"])
        cum_sum, cum_count, per_iter = 0.0, 0, {}
        for it in iters:
            batch = g_sorted[g_sorted["iteration"] == it]["fitness_at_eval"].dropna()
            cum_sum += float(batch.sum())
            cum_count += len(batch)
            if cum_count > 0:
                per_iter[it] = (cum_sum / cum_count - lo) / rng if rng > 1e-8 else 0.0
        seed_means[seed] = per_iter
    return seed_means


def _plot_band(ax, x, means, spread, color, label) -> None:
    """Plot a mean line with a ±spread shaded band."""
    ax.plot(x, means, color=color, label=label, linewidth=1.8)
    ax.fill_between(x, means - spread, means + spread, color=color, alpha=0.15)


def _facet_legend(fig, axes: list, n_panels: int, ncol_used: int) -> None:
    """Place a shared condition legend in the first empty panel, else below the figure."""
    handles, labels = axes[0].get_legend_handles_labels()
    empty = list(range(n_panels, len(axes)))
    if empty and handles:
        leg_ax = axes[empty[-1]]
        leg_ax.axis("off")
        leg_ax.legend(handles, labels, title="Condition", loc="center", frameon=True)
        for idx in empty[:-1]:
            axes[idx].set_visible(False)
    else:
        for idx in empty:
            axes[idx].set_visible(False)
        if handles:
            fig.legend(
                handles, labels, title="Condition", loc="lower center",
                bbox_to_anchor=(0.5, -0.02), ncol=min(3, ncol_used),
            )


# --------------------------------------------------------------------------- #
# Single-protein panels (main-figure candidates)
# --------------------------------------------------------------------------- #


def plot_score_hexbin(scores_df: pd.DataFrame, dataset: str, x_col: str) -> plt.Figure:
    """Hexbin of a zero-shot score vs oracle DMS for one dataset, with r / rho."""
    sub = scores_df[scores_df["dataset"] == dataset].dropna(subset=[x_col, "DMS_score"])
    x, y = sub[x_col].to_numpy(), sub["DMS_score"].to_numpy()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hexbin(x, y, gridsize=45, mincnt=1, bins="log", cmap="Blues", linewidths=0, rasterized=True)
    m, b = np.polyfit(x, y, 1)
    x_line = np.array([x.min(), x.max()])
    ax.plot(x_line, m * x_line + b, color="#E84646", linewidth=1.4, zorder=5)

    r, _ = stats.pearsonr(x, y)
    rho, _ = stats.spearmanr(x, y)
    ax.annotate(
        f"r = {r:.2f},  ρ = {rho:.2f}\nn = {len(x):,}",
        xy=(0.05, 0.95), xycoords="axes fraction", va="top",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.7, "lw": 0},
    )
    ax.set_title(dataset.upper(), fontweight="bold")
    ax.set_xlabel(SCORE_LABELS.get(x_col, x_col))
    ax.set_ylabel("Oracle DMS score")
    fig.tight_layout()
    return fig


def plot_convergence_single(
    conv_df: pd.DataFrame, dataset: str, conditions: list[str]
) -> plt.Figure:
    """Best-so-far convergence (mean +/- std across seeds, normalised) for one dataset."""
    ds_data = conv_df[conv_df["dataset"] == dataset]
    conds = active_conditions(set(ds_data["condition"]), conditions)
    iters = sorted(ds_data["iteration"].unique())

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond in conds:
        means, stds = _seed_mean_std(ds_data[ds_data["condition"] == cond], iters, "best_so_far_norm")
        _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], CONDITION_LABELS[cond])
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("Batch")
    ax.set_ylabel("Best observed variant (normalised)")
    ax.set_title(f"{dataset.upper()}: BO convergence to best variant")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    return fig


def plot_cumulative_mean_single(
    conv_df: pd.DataFrame, dataset: str, min_map, max_map, conditions: list[str]
) -> plt.Figure:
    """Cumulative mean fitness (mean +/- SEM across seeds, normalised) for one dataset."""
    ds_data = conv_df[conv_df["dataset"] == dataset]
    conds = active_conditions(set(ds_data["condition"]), conditions)
    iters = sorted(ds_data["iteration"].unique())
    lo, hi = min_map.get(dataset, 0.0), max_map.get(dataset, 1.0)

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond in conds:
        seed_means = _cumulative_seed_means(ds_data[ds_data["condition"] == cond], iters, lo, hi)
        means, sems = [], []
        for it in iters:
            vals = [c[it] for c in seed_means.values() if it in c]
            means.append(np.mean(vals) if vals else np.nan)
            sems.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        means, sems = np.asarray(means), np.asarray(sems)
        ax.plot(iters, means, color=CONDITION_COLORS[cond], label=CONDITION_LABELS[cond],
                linewidth=1.8, marker="o", markersize=4)
        ax.fill_between(iters, means - sems, means + sems, color=CONDITION_COLORS[cond], alpha=0.15)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("Batch")
    ax.set_ylabel("Cumulative mean fitness (normalised)")
    ax.set_title(f"{dataset.upper()}: cumulative mean fitness")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    return fig


def plot_alpha_single(
    alpha_df: pd.DataFrame, dataset: str, conditions: list[str]
) -> plt.Figure:
    """Learnable-alpha (prior weight) trajectory for one dataset."""
    ds_data = alpha_df[alpha_df["dataset"] == dataset]
    conds = active_conditions(set(ds_data["condition"]), conditions)
    iters = sorted(ds_data["iteration"].unique())

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond in conds:
        means, stds = _seed_mean_std(ds_data[ds_data["condition"] == cond], iters, "alpha")
        _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], CONDITION_LABELS[cond])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("Batch")
    ax.set_ylabel("α (prior weight)")
    ax.set_title(f"{dataset.upper()}: alpha trajectory")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Faceted panels across all datasets (supplement candidates)
# --------------------------------------------------------------------------- #


def plot_convergence_facet(
    conv_df: pd.DataFrame, datasets: list[str], conditions: list[str]
) -> plt.Figure:
    """Best-so-far convergence faceted by dataset (mean +/- std, normalised)."""
    fig, axes, _, n_cols = _facet_grid(len(datasets))
    conds = active_conditions(set(conv_df["condition"]), conditions)
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ds_data = conv_df[conv_df["dataset"] == ds]
        iters = sorted(ds_data["iteration"].unique())
        for cond in conds:
            means, stds = _seed_mean_std(ds_data[ds_data["condition"] == cond], iters, "best_so_far_norm")
            _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], CONDITION_LABELS[cond])
        ax.set_title(ds.upper(), fontweight="bold")
        ax.set_xlabel("BO iteration")
        ax.set_ylabel("Best so far (normalised)")
    _facet_legend(fig, axes, len(datasets), len(conds))
    fig.suptitle("BO convergence by dataset (mean ± 1 std across seeds, normalised)")
    fig.tight_layout()
    return fig


def plot_alpha_facet(
    alpha_df: pd.DataFrame, datasets: list[str], conditions: list[str]
) -> plt.Figure:
    """Learnable-alpha trajectory faceted by dataset (mean +/- std across seeds)."""
    fig, axes, _, n_cols = _facet_grid(len(datasets))
    conds = active_conditions(set(alpha_df["condition"]), conditions)
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ds_data = alpha_df[alpha_df["dataset"] == ds]
        iters = sorted(ds_data["iteration"].unique())
        for cond in conds:
            means, stds = _seed_mean_std(ds_data[ds_data["condition"] == cond], iters, "alpha")
            _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], CONDITION_LABELS[cond])
        ax.set_ylim(bottom=0)
        ax.set_title(ds.upper(), fontweight="bold")
        ax.set_xlabel("BO iteration")
        ax.set_ylabel("α (prior weight)")
    _facet_legend(fig, axes, len(datasets), len(conds))
    fig.suptitle("Alpha (prior weight) trajectory by dataset (mean ± 1 std across seeds)")
    fig.tight_layout()
    return fig


def plot_final_best_facet(
    run_metrics_df: pd.DataFrame, datasets: list[str], conditions: list[str]
) -> plt.Figure:
    """Final-best fitness box plots by condition, one panel per dataset (normalised)."""
    conds = active_conditions(set(run_metrics_df["condition"]), conditions)
    labels_order = [CONDITION_LABELS[c] for c in conds]
    palette = {CONDITION_LABELS[c]: CONDITION_COLORS[c] for c in conds}
    plot_df = run_metrics_df.assign(condition_label=run_metrics_df["condition"].map(CONDITION_LABELS))
    ds_list = [d for d in datasets if d in plot_df["dataset"].unique()]

    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.5 * len(ds_list), 5), squeeze=False)
    for col, (ax, ds) in enumerate(zip(axes.ravel(), ds_list)):
        sns.boxplot(
            data=plot_df[plot_df["dataset"] == ds], x="condition_label", y="final_best_norm",
            order=labels_order, hue="condition_label", palette=palette, legend=False,
            ax=ax, width=0.6,
        )
        ax.set_title(ds.upper(), fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Final best fitness (normalised)" if col == 0 else "")
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")
    fig.suptitle("Final best fitness by condition (box = IQR across seeds, normalised)")
    fig.tight_layout()
    return fig


def plot_aucc_facet(
    run_metrics_df: pd.DataFrame, datasets: list[str], conditions: list[str]
) -> plt.Figure:
    """AUCC bar chart (mean +/- SEM across seeds) by condition, one panel per dataset."""
    conds = active_conditions(set(run_metrics_df["condition"]), conditions)
    ds_list = [d for d in datasets if d in run_metrics_df["dataset"].unique()]

    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.5 * len(ds_list), 5), squeeze=False)
    for col, (ax, ds) in enumerate(zip(axes.ravel(), ds_list)):
        sub = run_metrics_df[run_metrics_df["dataset"] == ds]
        means, sems, colors = [], [], []
        for cond in conds:
            vals = sub[sub["condition"] == cond]["aucc_norm"].to_numpy()
            means.append(float(np.mean(vals)) if vals.size else 0.0)
            sems.append(float(np.std(vals) / np.sqrt(vals.size)) if vals.size > 1 else 0.0)
            colors.append(CONDITION_COLORS[cond])
        x_pos = np.arange(len(conds))
        ax.bar(x_pos, means, color=colors, alpha=0.85, width=0.65)
        ax.errorbar(x_pos, means, yerr=sems, fmt="none", color="black", capsize=4, linewidth=1.2)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([CONDITION_LABELS[c] for c in conds], rotation=45, ha="right")
        ax.set_title(ds.upper(), fontweight="bold")
        ax.set_ylabel("Mean best-so-far AUCC (normalised)" if col == 0 else "")
    fig.suptitle("Area under convergence curve (AUCC) by condition (mean ± 1 SEM, normalised)")
    fig.tight_layout()
    return fig


def plot_topk_fraction(
    run_metrics_df: pd.DataFrame, datasets: list[str], conditions: list[str],
    top_ks: tuple[float, ...] = (0.01, 0.05, 0.10),
) -> plt.Figure:
    """Fraction of seeds reaching >= (1 - k) x oracle-max normalised fitness, grouped bars."""
    conds = active_conditions(set(run_metrics_df["condition"]), conditions)
    fig, axes, _, _ = _facet_grid(len(datasets))
    tk_colors = ["#4C78A8", "#F58518", "#E45756"]
    bar_w = 0.25
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = run_metrics_df[run_metrics_df["dataset"] == ds]
        x_pos = np.arange(len(conds))
        for ki, k in enumerate(top_ks):
            fracs = [
                float((sub[sub["condition"] == c]["final_best_norm"].to_numpy() >= 1.0 - k).mean())
                if (sub["condition"] == c).any() else 0.0
                for c in conds
            ]
            ax.bar(x_pos + (ki - 1) * bar_w, fracs, width=bar_w, color=tk_colors[ki],
                   label=f"top {int(k * 100)}%", alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([CONDITION_LABELS[c] for c in conds], rotation=40, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(ds.upper(), fontweight="bold")
        ax.set_ylabel("Fraction of seeds")
        ax.legend(loc="upper right")
    for idx in range(len(datasets), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle("Top-k fraction: seeds reaching top-k% normalised fitness")
    fig.tight_layout()
    return fig


def plot_topn_activity(
    conv_df: pd.DataFrame, min_map, max_map, conditions: list[str], n: int
) -> plt.Figure:
    """Top-n mean/median activity per campaign, pooled across datasets (normalised)."""
    conds = active_conditions(set(conv_df["condition"]), conditions)
    rows: list[dict] = []
    for (cond, ds, seed), grp in conv_df.groupby(["condition", "dataset", "seed"]):
        lo, hi = min_map.get(ds, 0.0), max_map.get(ds, 1.0)
        rng = hi - lo
        vals = grp["fitness_at_eval"].dropna().sort_values(ascending=False).to_numpy()[:n]
        if vals.size == 0:
            continue
        rows.append({
            "condition": cond,
            "top_n_mean": (float(vals.mean()) - lo) / rng if rng > 1e-8 else 0.0,
            "top_n_median": (float(np.median(vals)) - lo) / rng if rng > 1e-8 else 0.0,
        })
    topn_df = pd.DataFrame(rows)
    colors = [CONDITION_COLORS[c] for c in conds]
    tick_labels = [CONDITION_LABELS[c] for c in conds]

    fig, (ax_mean, ax_median) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, ylabel in [
        (ax_mean, "top_n_mean", f"Top-{n} mean fitness (normalised)"),
        (ax_median, "top_n_median", f"Top-{n} median fitness (normalised)"),
    ]:
        data = [topn_df[topn_df["condition"] == c][metric].to_numpy() for c in conds]
        bp = ax.boxplot(data, patch_artist=True, medianprops={"color": "black", "linewidth": 1.5})
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(conds) + 1))
        ax.set_xticklabels(tick_labels, rotation=40, ha="right")
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
    fig.suptitle(f"Top-{n} activity by condition (pooled across datasets × seeds, normalised)")
    fig.tight_layout()
    return fig


def plot_score_hexbin_facet(
    scores_df: pd.DataFrame, datasets: list[str], x_col: str
) -> plt.Figure:
    """Hexbin of a zero-shot score vs oracle DMS, faceted by dataset, with r / rho."""
    fig, axes, _, n_cols = _facet_grid(len(datasets), panel=(4.5, 4))
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = scores_df[scores_df["dataset"] == ds].dropna(subset=[x_col, "DMS_score"])
        if sub.empty:
            ax.set_visible(False)
            continue
        x, y = sub[x_col].to_numpy(), sub["DMS_score"].to_numpy()
        ax.hexbin(x, y, gridsize=45, mincnt=1, bins="log", cmap="Blues", linewidths=0, rasterized=True)
        m, b = np.polyfit(x, y, 1)
        x_line = np.array([x.min(), x.max()])
        ax.plot(x_line, m * x_line + b, color="#E84646", linewidth=1.4, zorder=5)
        r, _ = stats.pearsonr(x, y)
        rho, _ = stats.spearmanr(x, y)
        ax.set_title(ds.upper(), fontweight="bold")
        ax.set_xlabel(SCORE_LABELS.get(x_col, x_col))
        ax.set_ylabel("Oracle DMS score")
        ax.annotate(
            f"r = {r:.2f},  ρ = {rho:.2f}\nn = {len(x):,}",
            xy=(0.05, 0.95), xycoords="axes fraction", va="top",
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.7, "lw": 0},
        )
    for idx in range(len(datasets), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle(f"{SCORE_LABELS.get(x_col, x_col)} vs oracle DMS score")
    fig.tight_layout()
    return fig
