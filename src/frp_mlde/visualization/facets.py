"""Shared scaffolding for per-dataset facet-grid figures.

Covers only the layout/styling mechanics common to the batch_size and priors_mean
convergence facets (grid creation, shared axis labels, per-panel title/tick styling,
side legend placement). Deliberately does **not** cover statistics (e.g. mean+/-std
vs median+/-IQR) or colour/handle-building, which differ by design between notebooks
and stay in each notebook's own code.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.figure import Figure


def facet_grid(
    n_panels: int, n_cols: int = 3, panel: tuple[float, float] = (5, 4)
) -> tuple[Figure, list[plt.Axes], int, int]:
    """Create a faceted figure/axes grid flattened to a 1-D list of axes."""
    n_rows = (n_panels + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(panel[0] * n_cols, panel[1] * n_rows), squeeze=False
    )
    return fig, axes.ravel().tolist(), n_rows, n_cols


def facet_axis_labels(fig: Figure, xlabel: str, ylabel: str, fontsize: float, *, fontweight: str = "bold") -> None:
    """Draw one shared x/y label for the whole figure (``fig.supxlabel``/``supylabel``
    don't inherit the ``axes.labelsize``/``axes.labelweight`` rcParams used by
    per-axis labels elsewhere, so weight/size are set explicitly)."""
    fig.supxlabel(xlabel, fontsize=fontsize, fontweight=fontweight)
    fig.supylabel(ylabel, fontsize=fontsize, fontweight=fontweight)


def facet_panel_title(ax: plt.Axes, text: str, fontsize: float, *, fontweight: str = "bold") -> None:
    """Set a facet panel's title at the shared facet size (vs. the smaller rcParams
    default used by single-panel plots)."""
    ax.set_title(text, fontsize=fontsize, fontweight=fontweight)


def facet_panel_ticks(ax: plt.Axes, fontsize: float, *, x_rotation: float = 90) -> None:
    """Style a facet panel's tick labels; x ticks are rotated by default since the
    larger facet tick font otherwise collides in a dense grid."""
    ax.tick_params(axis="x", labelsize=fontsize, rotation=x_rotation)
    ax.tick_params(axis="y", labelsize=fontsize)


def facet_side_legend(
    fig: Figure, handles: list[Artist], labels: list[str], title: str,
    *, fontsize: float, title_fontsize: float, frameon: bool = False,
    bbox_to_anchor: tuple[float, float] = (0.86, 0.5),
) -> None:
    """Place one legend outside the grid, vertically centred on the figure's right
    edge. Callers build their own ``handles``/``labels`` (colour scheme and legend
    order are notebook-specific); this only standardises the placement/styling call."""
    fig.legend(
        handles, labels, title=title, loc="center left",
        bbox_to_anchor=bbox_to_anchor, frameon=frameon,
        fontsize=fontsize, title_fontsize=title_fontsize,
    )


__all__ = [
    "facet_grid",
    "facet_axis_labels",
    "facet_panel_title",
    "facet_panel_ticks",
    "facet_side_legend",
]
