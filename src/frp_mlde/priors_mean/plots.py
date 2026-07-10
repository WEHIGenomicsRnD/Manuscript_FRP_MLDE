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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from frp_mlde.priors_mean.config import (
    CONDITION_COLORS,
    CONDITION_LABELS,
    SCORE_CONDITION_MAP,
    SCORE_LABELS,
    active_conditions,
    dataset_label,
)
from frp_mlde.priors_mean.data import _cumulative_mean_curve, _normalise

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
    seed_curves = {}
    for seed, g in sub.groupby("seed"):
        g_sorted = g.sort_values("iteration")
        seed_curves[seed] = dict(zip(g_sorted["iteration"], g_sorted[value_col]))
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
    return {
        seed: {it: _normalise(v, lo, hi) for it, v in _cumulative_mean_curve(g, iters).items()}
        for seed, g in sub.groupby("seed")
    }


def _plot_band(
    ax, x, means, spread, color, label, *, marker: str | None = None, markersize: float = 4
) -> None:
    """Plot a mean line with a ±spread shaded band."""
    ax.plot(x, means, color=color, label=label, linewidth=1.8, marker=marker, markersize=markersize)
    ax.fill_between(x, means - spread, means + spread, color=color, alpha=0.15)


def _condition_cmap(condition: str) -> LinearSegmentedColormap:
    """Sequential white -> condition-colour colormap, for density plots keyed by condition."""
    color = CONDITION_COLORS.get(condition, "#4C78A8")
    return LinearSegmentedColormap.from_list(f"{condition}_seq", ["#ffffff", color])


def _hexbin_panel(
    ax, x: np.ndarray, y: np.ndarray, x_col: str,
    *, xlabel: str | None = None, ylabel: str | None = None, cmap=None,
) -> None:
    """Draw a score-vs-DMS hexbin with a regression line and r / rho annotation."""
    ax.set_xlabel(xlabel if xlabel is not None else SCORE_LABELS.get(x_col, x_col))
    ax.set_ylabel(ylabel if ylabel is not None else "Oracle DMS score")
    if len(x) < 2:  # need at least two points to fit / correlate
        ax.text(0.5, 0.5, "insufficient data", ha="center", va="center",
                transform=ax.transAxes)
        return
    ax.hexbin(x, y, gridsize=45, mincnt=1, bins="log",
              cmap=cmap if cmap is not None else "Blues", linewidths=0, rasterized=True)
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


# A 3x3 facet grid is a ~15x12in canvas -- more than double the ~7x5.5in single-panel
# figures (e.g. plot_benefit_vs_informativeness). Matching those figures' point sizes
# renders proportionally tiny once such a large canvas is scaled down for viewing, so
# "big" facet text (panel titles, shared axis labels, suptitle, legend) is set well
# above the single-panel sizes to read at a comparable size on screen.
#
# These are further scaled ~1.6x above that screen-legible baseline because these
# facets are also embedded (at ~0.20-0.24x) into sup_comp.pdf, which is itself placed
# at .95\textwidth in a ~468pt twocolumn column (~0.77x) -- empirically measured (by
# rendering sup_comp.svg at true scale) to shrink a 22pt title to an illegible ~3pt at
# print. See manuscript/todo.md "sup_comp.pdf 3x3-grid panels" item.
_FACET_TITLE_FONTSIZE = 36
_FACET_TICK_FONTSIZE = 33
# 10% below the screen-legible baseline above (56) to match batch_size's axis titles.
_FACET_AXIS_LABEL_FONTSIZE = 50
# 20% below the size that matched sup_comp's other facet text, so the legend reads
# lighter than the titles/axis labels while still sharing their sizing baseline.
_FACET_LEGEND_FONTSIZE = 34
_FACET_LEGEND_TITLE_FONTSIZE = 39


def _facet_axis_labels(fig, xlabel: str, ylabel: str) -> None:
    """Draw one shared, large, bold x/y label for the whole figure (``fig.supxlabel``/
    ``supylabel`` don't inherit the ``axes.labelsize``/``axes.labelweight`` rcParams
    used by per-axis labels elsewhere, so the size is set explicitly)."""
    fig.supxlabel(xlabel, fontsize=_FACET_AXIS_LABEL_FONTSIZE, fontweight="bold")
    fig.supylabel(ylabel, fontsize=_FACET_AXIS_LABEL_FONTSIZE, fontweight="bold")


def _facet_legend(fig, axes: list, n_panels: int, ncol_used: int, *, side: bool = False) -> None:
    """Place a shared condition legend.

    ``side=True`` puts it outside the grid, vertically centred on the figure's right
    edge (matching the single-legend layout of ``plot_benefit_vs_informativeness``);
    otherwise it goes in the first empty facet panel, or centred below the figure if
    there is no empty panel.
    """
    handles, labels = axes[0].get_legend_handles_labels()
    empty = list(range(n_panels, len(axes)))
    if not handles:
        for idx in empty:
            axes[idx].set_visible(False)
        return
    if side:
        for idx in empty:
            axes[idx].set_visible(False)
        fig.legend(
            handles, labels, title="Condition", loc="center left",
            bbox_to_anchor=(0.86, 0.5), frameon=False,
            fontsize=_FACET_LEGEND_FONTSIZE, title_fontsize=_FACET_LEGEND_TITLE_FONTSIZE,
        )
    elif empty:
        leg_ax = axes[empty[-1]]
        leg_ax.axis("off")
        leg_ax.legend(handles, labels, title="Condition", loc="center", frameon=True)
        for idx in empty[:-1]:
            axes[idx].set_visible(False)
    else:
        fig.legend(
            handles, labels, title="Condition", loc="lower center",
            bbox_to_anchor=(0.5, -0.02), ncol=min(3, ncol_used),
        )


# --------------------------------------------------------------------------- #
# Single-protein panels (main-figure candidates)
# --------------------------------------------------------------------------- #


def plot_score_comparison_single(
    scores_df: pd.DataFrame, dataset: str, x_cols: list[str],
    *, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
    condition_labels: dict[str, str] | None = None, gridsize: int = 45,
) -> plt.Figure:
    """Overlaid hexbin densities of one or more zero-shot scores vs oracle DMS.

    Each column in ``x_cols`` is drawn as its own semi-transparent hexbin, coloured
    by its mapped BO condition (via ``SCORE_CONDITION_MAP``) to match the colour
    used for that condition in the BO-convergence plots, and annotated with its
    Spearman rho. ``gridsize`` controls the hexbin resolution (passed straight to
    :meth:`~matplotlib.axes.Axes.hexbin`).
    """
    labels = condition_labels or CONDITION_LABELS
    sub_ds = scores_df[scores_df["dataset"] == dataset]
    n = len(x_cols)

    # Main plot + one narrow density colorbar per score column + a legend column,
    # all laid out left-to-right so the wide main panel leaves room on the right
    # for both without overlapping.
    fig, axes = plt.subplots(
        1, n + 2, figsize=(6 + n * 0.9 + 2.3, 5),
        gridspec_kw={"width_ratios": [10] + [0.6] * n + [3]},
    )
    ax, cb_axes, legend_ax = axes[0], axes[1:1 + n], axes[-1]
    legend_ax.axis("off")

    legend_handles = []
    annotations = []
    for x_col, cb_ax in zip(x_cols, cb_axes):
        cond = SCORE_CONDITION_MAP.get(x_col, x_col)
        color = CONDITION_COLORS.get(cond, "#4C78A8")
        label = labels.get(cond, cond)
        legend_handles.append(Patch(facecolor=color, label=label))
        sub = sub_ds.dropna(subset=[x_col, "DMS_score"])
        x, y = sub[x_col].to_numpy(), sub["DMS_score"].to_numpy()
        if len(x) < 2:  # need at least two points to bin / correlate
            cb_ax.axis("off")
            continue
        hb = ax.hexbin(x, y, gridsize=gridsize, mincnt=1, bins="log", cmap=_condition_cmap(cond),
                        alpha=0.6, linewidths=0, rasterized=True)
        cb = fig.colorbar(hb, cax=cb_ax)
        cb.set_label(f"{label} (log₁₀ count)", fontsize=9)
        rho, _ = stats.spearmanr(x, y)
        annotations.append(f"{label}: ρ = {rho:.2f}")

    ax.set_xlabel(xlabel if xlabel is not None else "Zero-shot score")
    ax.set_ylabel(ylabel if ylabel is not None else "Oracle DMS score")
    ax.set_title(title if title is not None else dataset_label(dataset))
    if annotations:
        ax.annotate(
            "\n".join(annotations),
            xy=(0.05, 0.95), xycoords="axes fraction", va="top",
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.7, "lw": 0},
        )
    legend_ax.legend(handles=legend_handles, loc="center left", frameon=True)
    fig.tight_layout()
    return fig


def plot_score_comparison_rows(
    scores_df: pd.DataFrame, dataset: str, x_cols: list[str],
    *, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
    condition_labels: dict[str, str] | None = None, gridsize: int = 45,
) -> plt.Figure:
    """Row-faceted hexbin of one or more zero-shot scores vs oracle DMS.

    One row per ``x_cols`` entry (its own hexbin + density colorbar), coloured by
    its mapped BO condition (via ``SCORE_CONDITION_MAP``) and annotated with its
    Spearman rho. Uses the same width as :func:`plot_score_comparison_single`;
    height grows with the number of rows so each hexbin keeps a sane aspect ratio
    (a single row matches that function's height exactly).
    """
    labels = condition_labels or CONDITION_LABELS
    sub_ds = scores_df[scores_df["dataset"] == dataset]
    n = len(x_cols)

    fig_width = 6 + n * 0.9 + 2.3
    fig, axes = plt.subplots(
        n, 2, figsize=(fig_width, 5 + (n - 1) * 3.5),
        gridspec_kw={"width_ratios": [10, 0.6]}, squeeze=False,
    )

    # This panel's canvas is wider than the single-protein plots (7 in reference, e.g.
    # plot_convergence_single), so fonts at the shared rcParams size render visually
    # smaller once both are scaled to a common width for manuscript assembly. Scale
    # label/tick fonts up by the same factor to keep apparent text size consistent.
    label_scale = fig_width / 7.0
    label_fontsize = plt.rcParams["axes.labelsize"] * label_scale
    tick_fontsize = plt.rcParams["xtick.labelsize"] * label_scale

    for row, x_col in enumerate(x_cols):
        ax, cb_ax = axes[row]
        cond = SCORE_CONDITION_MAP.get(x_col, x_col)
        label = labels.get(cond, cond)
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        if row == n - 1:
            ax.set_xlabel(
                xlabel if xlabel is not None else "Zero-shot score",
                fontsize=label_fontsize, fontweight=plt.rcParams["axes.labelweight"],
            )

        sub = sub_ds.dropna(subset=[x_col, "DMS_score"])
        x, y = sub[x_col].to_numpy(), sub["DMS_score"].to_numpy()
        if len(x) < 2:  # need at least two points to bin / correlate
            cb_ax.axis("off")
            ax.text(0.5, 0.5, "insufficient data", ha="center", va="center", transform=ax.transAxes)
            continue
        hb = ax.hexbin(x, y, gridsize=gridsize, mincnt=1, bins="log", cmap=_condition_cmap(cond),
                        linewidths=0, rasterized=True)
        cb = fig.colorbar(hb, cax=cb_ax)
        cb.set_label(f"log₁₀ count – {label}", fontsize=18)
        rho, _ = stats.spearmanr(x, y)
        ax.annotate(
            f"ρ = {rho:.2f}",
            xy=(0.05, 0.92), xycoords="axes fraction", va="top",
            fontsize=plt.rcParams["font.size"] * 1.5,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.7, "lw": 0},
        )

    fig.supylabel(ylabel if ylabel is not None else "Oracle DMS score",
                   fontsize=label_fontsize, fontweight=plt.rcParams["axes.labelweight"])
    fig.suptitle(title if title is not None else dataset_label(dataset))
    fig.tight_layout()
    return fig


def plot_convergence_single(
    conv_df: pd.DataFrame, dataset: str, conditions: list[str],
    *, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
    condition_labels: dict[str, str] | None = None,
) -> plt.Figure:
    """Best-so-far convergence (mean +/- std across seeds, normalised) for one dataset."""
    labels = condition_labels or CONDITION_LABELS
    ds_data = conv_df[conv_df["dataset"] == dataset]
    conds = active_conditions(set(ds_data["condition"]), conditions)
    iters = sorted(ds_data["iteration"].unique())

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond in conds:
        means, stds = _seed_mean_std(ds_data[ds_data["condition"] == cond], iters, "best_so_far_norm")
        _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], labels[cond], marker="o", markersize=4)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel(xlabel if xlabel is not None else "Batch")
    ax.set_ylabel(ylabel if ylabel is not None else "Best observed variant")
    ax.set_title(title if title is not None else dataset_label(dataset))
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    return fig


def plot_cumulative_mean_single(
    conv_df: pd.DataFrame, dataset: str, min_map, max_map, conditions: list[str],
    *, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
    condition_labels: dict[str, str] | None = None,
) -> plt.Figure:
    """Cumulative mean fitness (mean +/- std across seeds, normalised) for one dataset."""
    labels = condition_labels or CONDITION_LABELS
    ds_data = conv_df[conv_df["dataset"] == dataset]
    conds = active_conditions(set(ds_data["condition"]), conditions)
    iters = sorted(ds_data["iteration"].unique())
    lo, hi = min_map.get(dataset, 0.0), max_map.get(dataset, 1.0)

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond in conds:
        seed_means = _cumulative_seed_means(ds_data[ds_data["condition"] == cond], iters, lo, hi)
        means, stds = [], []
        for it in iters:
            vals = [c[it] for c in seed_means.values() if it in c]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if len(vals) > 1 else 0.0)
        means, stds = np.asarray(means), np.asarray(stds)
        ax.plot(iters, means, color=CONDITION_COLORS[cond], label=labels[cond],
                linewidth=1.8, marker="o", markersize=4)
        ax.fill_between(iters, means - stds, means + stds, color=CONDITION_COLORS[cond], alpha=0.15)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel(xlabel if xlabel is not None else "Batch")
    ax.set_ylabel(ylabel if ylabel is not None else "Cumulative mean fitness")
    ax.set_title(title if title is not None else dataset_label(dataset))
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    return fig


def plot_alpha_single(
    alpha_df: pd.DataFrame, dataset: str, conditions: list[str],
    *, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
    condition_labels: dict[str, str] | None = None,
) -> plt.Figure:
    """Learnable-alpha (prior weight) trajectory for one dataset."""
    labels = condition_labels or CONDITION_LABELS
    ds_data = alpha_df[alpha_df["dataset"] == dataset]
    conds = active_conditions(set(ds_data["condition"]), conditions)
    iters = sorted(ds_data["iteration"].unique())

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond in conds:
        means, stds = _seed_mean_std(ds_data[ds_data["condition"] == cond], iters, "alpha")
        _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], labels[cond], marker="o", markersize=4)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel(xlabel if xlabel is not None else "Batch")
    ax.set_ylabel(ylabel if ylabel is not None else "α (prior weight)")
    ax.set_title(title if title is not None else f"{dataset_label(dataset)}: alpha trajectory")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Faceted panels across all datasets (supplement candidates)
# --------------------------------------------------------------------------- #


def _facet_seed_curves(
    df: pd.DataFrame, datasets: list[str], conditions: list[str],
    value_col: str, ylabel: str, ylim_bottom: bool = False,
    *, xlabel: str | None = None, legend_right: bool = False, shared_axis_labels: bool = False,
) -> plt.Figure:
    """Facet mean +/- std seed curves of ``value_col`` by dataset (one panel each).

    ``shared_axis_labels`` draws one x/y label for the whole figure (via
    ``fig.supxlabel``/``supylabel``) instead of repeating it on every panel.
    """
    fig, axes, _, _ = _facet_grid(len(datasets))
    conds = active_conditions(set(df["condition"]), conditions)
    xlabel_text = xlabel if xlabel is not None else "BO iteration"
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ds_data = df[df["dataset"] == ds]
        iters = sorted(ds_data["iteration"].unique())
        for cond in conds:
            means, stds = _seed_mean_std(ds_data[ds_data["condition"] == cond], iters, value_col)
            _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], CONDITION_LABELS[cond],
                       marker="o", markersize=4)
        if ylim_bottom:
            ax.set_ylim(bottom=0)
        if shared_axis_labels:
            ax.set_title(dataset_label(ds), fontsize=_FACET_TITLE_FONTSIZE, fontweight="bold")
            ax.tick_params(axis="x", labelsize=_FACET_TICK_FONTSIZE, rotation=90)
            ax.tick_params(axis="y", labelsize=_FACET_TICK_FONTSIZE)
        else:
            ax.set_title(dataset_label(ds))
            ax.set_xlabel(xlabel_text)
            ax.set_ylabel(ylabel)
    if shared_axis_labels:
        _facet_axis_labels(fig, xlabel_text, ylabel)
    _facet_legend(fig, axes, len(datasets), len(conds), side=legend_right)
    fig.tight_layout(rect=(0, 0, 0.85, 0.96) if legend_right else (0, 0, 1, 1))
    return fig


def plot_convergence_facet(
    conv_df: pd.DataFrame, datasets: list[str], conditions: list[str],
    *, xlabel: str | None = None, ylabel: str | None = None,
) -> plt.Figure:
    """Best-so-far convergence faceted by dataset (mean +/- std, normalised)."""
    return _facet_seed_curves(
        conv_df, datasets, conditions, "best_so_far_norm",
        ylabel if ylabel is not None else "Best so far",
        xlabel=xlabel, legend_right=True, shared_axis_labels=True,
    )


def plot_cumulative_mean_facet(
    conv_df: pd.DataFrame, datasets: list[str], conditions: list[str],
    min_map, max_map,
    *, xlabel: str | None = None, ylabel: str | None = None,
) -> plt.Figure:
    """Cumulative mean fitness faceted by dataset (mean +/- std across seeds, normalised)."""
    fig, axes, _, _ = _facet_grid(len(datasets))
    conds = active_conditions(set(conv_df["condition"]), conditions)
    xlabel_text = xlabel if xlabel is not None else "BO iteration"
    ylabel_text = ylabel if ylabel is not None else "Cumulative mean fitness"
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ds_data = conv_df[conv_df["dataset"] == ds]
        iters = sorted(ds_data["iteration"].unique())
        lo, hi = min_map.get(ds, 0.0), max_map.get(ds, 1.0)
        for cond in conds:
            seed_means = _cumulative_seed_means(ds_data[ds_data["condition"] == cond], iters, lo, hi)
            means, stds = [], []
            for it in iters:
                vals = [c[it] for c in seed_means.values() if it in c]
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if len(vals) > 1 else 0.0)
            means, stds = np.asarray(means), np.asarray(stds)
            _plot_band(ax, iters, means, stds, CONDITION_COLORS[cond], CONDITION_LABELS[cond],
                       marker="o", markersize=4)
        ax.set_title(dataset_label(ds), fontsize=_FACET_TITLE_FONTSIZE, fontweight="bold")
        ax.tick_params(axis="x", labelsize=_FACET_TICK_FONTSIZE, rotation=90)
        ax.tick_params(axis="y", labelsize=_FACET_TICK_FONTSIZE)
    _facet_axis_labels(fig, xlabel_text, ylabel_text)
    _facet_legend(fig, axes, len(datasets), len(conds), side=True)
    fig.tight_layout(rect=(0, 0, 0.85, 0.96))
    return fig


def plot_alpha_facet(
    alpha_df: pd.DataFrame, datasets: list[str], conditions: list[str],
    *, xlabel: str | None = None, ylabel: str | None = None,
) -> plt.Figure:
    """Learnable-alpha trajectory faceted by dataset (mean +/- std across seeds)."""
    return _facet_seed_curves(
        alpha_df, datasets, conditions, "alpha",
        ylabel if ylabel is not None else "α (prior weight)",
        ylim_bottom=True,
        xlabel=xlabel,
        legend_right=True,
        shared_axis_labels=True,
    )


def plot_final_best_facet(
    run_metrics_df: pd.DataFrame, datasets: list[str], conditions: list[str],
    *, suptitle: str | None = None, ylabel: str | None = None,
) -> plt.Figure:
    """Final-best fitness box plots by condition, one panel per dataset (normalised)."""
    conds = active_conditions(set(run_metrics_df["condition"]), conditions)
    labels_order = [CONDITION_LABELS[c] for c in conds]
    palette = {CONDITION_LABELS[c]: CONDITION_COLORS[c] for c in conds}
    plot_df = run_metrics_df.assign(condition_label=run_metrics_df["condition"].map(CONDITION_LABELS))
    ds_list = [d for d in datasets if d in plot_df["dataset"].unique()]
    ylabel = ylabel if ylabel is not None else "Final best fitness (normalised)"

    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.5 * len(ds_list), 5), squeeze=False)
    for col, (ax, ds) in enumerate(zip(axes.ravel(), ds_list)):
        sns.boxplot(
            data=plot_df[plot_df["dataset"] == ds], x="condition_label", y="final_best_norm",
            order=labels_order, hue="condition_label", palette=palette, legend=False,
            ax=ax, width=0.6,
        )
        ax.set_title(dataset_label(ds))
        ax.set_xlabel("")
        ax.set_ylabel(ylabel if col == 0 else "")
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")
    fig.suptitle(suptitle if suptitle is not None else "Final best fitness by condition (box = IQR across seeds, normalised)")
    fig.tight_layout()
    return fig


def plot_aucc_facet(
    run_metrics_df: pd.DataFrame, datasets: list[str], conditions: list[str],
    *, suptitle: str | None = None, ylabel: str | None = None,
) -> plt.Figure:
    """AUCC bar chart (mean +/- SEM across seeds) by condition, one panel per dataset."""
    conds = active_conditions(set(run_metrics_df["condition"]), conditions)
    ds_list = [d for d in datasets if d in run_metrics_df["dataset"].unique()]
    ylabel = ylabel if ylabel is not None else "Mean best-so-far AUCC (normalised)"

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
        ax.set_title(dataset_label(ds))
        ax.set_ylabel(ylabel if col == 0 else "")
    fig.suptitle(suptitle if suptitle is not None else "Area under convergence curve (AUCC) by condition (mean ± 1 SEM, normalised)")
    fig.tight_layout()
    return fig


def plot_topk_fraction(
    run_metrics_df: pd.DataFrame, datasets: list[str], conditions: list[str],
    top_ks: tuple[float, ...] = (0.01, 0.05, 0.10),
    *, suptitle: str | None = None, ylabel: str | None = None,
) -> plt.Figure:
    """Fraction of seeds reaching >= (1 - k) x oracle-max normalised fitness, grouped bars."""
    conds = active_conditions(set(run_metrics_df["condition"]), conditions)
    fig, axes, _, _ = _facet_grid(len(datasets))
    tk_colors = ["#4C78A8", "#F58518", "#E45756"]
    bar_w = 0.25
    ylabel = ylabel if ylabel is not None else "Fraction of seeds"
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
        ax.set_title(dataset_label(ds))
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right")
    for idx in range(len(datasets), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle(suptitle if suptitle is not None else "Top-k fraction: seeds reaching top-k% normalised fitness")
    fig.tight_layout()
    return fig


def plot_topn_activity(
    conv_df: pd.DataFrame, min_map, max_map, conditions: list[str], n: int,
    *, suptitle: str | None = None, mean_ylabel: str | None = None, median_ylabel: str | None = None,
) -> plt.Figure:
    """Top-n mean/median activity per campaign, pooled across datasets (normalised)."""
    conds = active_conditions(set(conv_df["condition"]), conditions)
    rows: list[dict] = []
    for (cond, ds, seed), grp in conv_df.groupby(["condition", "dataset", "seed"]):
        lo, hi = min_map.get(ds, 0.0), max_map.get(ds, 1.0)
        vals = grp["fitness_at_eval"].dropna().sort_values(ascending=False).to_numpy()[:n]
        if vals.size == 0:
            continue
        rows.append({
            "condition": cond,
            "top_n_mean": _normalise(float(vals.mean()), lo, hi),
            "top_n_median": _normalise(float(np.median(vals)), lo, hi),
        })
    topn_df = pd.DataFrame(rows)
    colors = [CONDITION_COLORS[c] for c in conds]
    tick_labels = [CONDITION_LABELS[c] for c in conds]
    mean_ylabel = mean_ylabel if mean_ylabel is not None else f"Top-{n} mean fitness (normalised)"
    median_ylabel = median_ylabel if median_ylabel is not None else f"Top-{n} median fitness (normalised)"

    fig, (ax_mean, ax_median) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, ylabel in [
        (ax_mean, "top_n_mean", mean_ylabel),
        (ax_median, "top_n_median", median_ylabel),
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
    fig.suptitle(suptitle if suptitle is not None else f"Top-{n} activity by condition (pooled across datasets × seeds, normalised)")
    fig.tight_layout()
    return fig


def plot_score_hexbin_facet(
    scores_df: pd.DataFrame, datasets: list[str], x_col: str,
    *, suptitle: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
) -> plt.Figure:
    """Hexbin of a zero-shot score vs oracle DMS, faceted by dataset, with r / rho."""
    cmap = _condition_cmap(SCORE_CONDITION_MAP.get(x_col, x_col))
    fig, axes, _, _ = _facet_grid(len(datasets), panel=(4.5, 4))
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = scores_df[scores_df["dataset"] == ds].dropna(subset=[x_col, "DMS_score"])
        if sub.empty:
            ax.set_visible(False)
            continue
        x, y = sub[x_col].to_numpy(), sub["DMS_score"].to_numpy()
        _hexbin_panel(ax, x, y, x_col, xlabel=xlabel, ylabel=ylabel, cmap=cmap)
        ax.set_title(dataset_label(ds))
    for idx in range(len(datasets), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle(suptitle if suptitle is not None else f"{SCORE_LABELS.get(x_col, x_col)} vs oracle DMS score")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Benefit vs informativeness (cross-dataset summary panel)
# --------------------------------------------------------------------------- #

#: Distinct markers cycled over datasets in the benefit-vs-informativeness scatter.
_DATASET_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")


def plot_benefit_vs_informativeness(
    cell_summary: pd.DataFrame,
    *,
    conditions: list[str] | None = None,
    condition_labels: dict[str, str] | None = None,
    xlabel: str = "Prior informativeness (ρ)",
    ylabel: str = "Regret reduction vs. no prior",
    title: str | None = None,
    annotate_cells: bool = False,
    show_dataset_shapes: bool = True,
    legend_fontsize: float | str | None = None,
    legend_title_fontsize: float | str | None = None,
) -> plt.Figure:
    """Single-panel summary: BO benefit vs. prior informativeness across cells.

    Each point is one (dataset × condition) cell from
    :func:`~frp_mlde.priors_mean.stats.regret_reduction_summary`: x = Spearman ρ of the
    prior with oracle DMS, y = mean fractional regret reduction vs. ``no_prior``
    (± 1 SEM). Colour encodes the prior condition (shared ``CONDITION_COLORS``).
    Scrambled controls sit at ρ ≈ 0 and the oracle at ρ = 1, anchoring the
    informativeness axis. A dashed line at y = 0 marks parity with ``no_prior``.

    ``conditions`` restricts (and orders the legend of) which prior conditions are shown.
    ``condition_labels`` overrides the legend labels (e.g. ``MAIN_CONDITION_LABELS`` to
    show "pMMS" for the raw score). No title is drawn unless ``title`` is given.

    ``show_dataset_shapes`` toggles whether marker shape also encodes the dataset (with
    a second "Dataset" legend); when ``False`` every point uses the same marker and only
    the "Prior" (colour) legend is drawn. ``legend_fontsize``/``legend_title_fontsize``
    set the legend entry/title font size (e.g. shrink for a crowded supplement figure
    with many datasets).
    """
    labels = condition_labels if condition_labels is not None else CONDITION_LABELS
    fig = plt.figure(figsize=(7, 5.5))
    # Fixed axes rect (rather than tight_layout) so the plot window is pixel-identical
    # between the main (one legend) and supplement (two legends) variants -- tight_layout
    # would otherwise resize the axes to fit whatever legend content is present.
    ax = fig.add_axes((0.11, 0.11, 0.6, 0.86))
    if cell_summary.empty:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return fig

    df = cell_summary.dropna(subset=["spearman", "benefit_mean"]).copy()
    if conditions is not None:
        df = df[df["condition"].isin(conditions)]
    if df.empty:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return fig
    datasets = sorted(df["dataset"].unique())
    if show_dataset_shapes:
        marker_map = {ds: _DATASET_MARKERS[i % len(_DATASET_MARKERS)] for i, ds in enumerate(datasets)}
    else:
        marker_map = dict.fromkeys(datasets, "o")

    ax.axhline(0.0, ls="--", color="0.5", lw=1.2, zorder=1)

    for _, row in df.iterrows():
        ax.errorbar(
            row["spearman"], row["benefit_mean"], yerr=row["benefit_sem"],
            fmt=marker_map[row["dataset"]], ms=9,
            color=CONDITION_COLORS.get(row["condition"], "0.4"),
            ecolor="0.6", elinewidth=1, capsize=3,
            markeredgecolor="0.2", markeredgewidth=0.5, zorder=3,
        )
        if annotate_cells:
            ax.annotate(
                dataset_label(row["dataset"]), (row["spearman"], row["benefit_mean"]),
                textcoords="offset points", xytext=(6, 4), fontsize="x-small", color="0.4",
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    # Prior (colour) legend, plus dataset (marker) legend when shapes are shown.
    conds = active_conditions(set(df["condition"]))
    cond_handles = [
        Patch(facecolor=CONDITION_COLORS[c], label=labels.get(c, c)) for c in conds
    ]
    legend_kwargs = {"fontsize": legend_fontsize, "title_fontsize": legend_title_fontsize}
    if show_dataset_shapes:
        leg1 = ax.legend(
            handles=cond_handles, title="Prior", loc="upper left", bbox_to_anchor=(1.01, 1.0),
            frameon=True, **legend_kwargs,
        )
        ax.add_artist(leg1)
        ds_handles = [
            Line2D([], [], marker=marker_map[ds], color="0.3", ls="none", ms=8, label=dataset_label(ds))
            for ds in datasets
        ]
        ax.legend(
            handles=ds_handles, title="Dataset", loc="lower left", bbox_to_anchor=(1.01, 0.0),
            frameon=True, **legend_kwargs,
        )
    else:
        ax.legend(
            handles=cond_handles, title="Prior", loc="upper left", bbox_to_anchor=(1.01, 1.0),
            frameon=True, **legend_kwargs,
        )
    return fig
