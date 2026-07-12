"""Visualization and plotting-style helpers."""

from frp_mlde.visualization.facets import (
    facet_axis_labels,
    facet_grid,
    facet_panel_ticks,
    facet_panel_title,
    facet_side_legend,
)
from frp_mlde.visualization.palette import (
    DATASET_COLORS,
    DATASET_LABELS,
    DATASET_ORDER,
    VARIANT_COLORS,
    VARIANT_ORDER,
    dataset_color,
    dataset_label,
    variant_color,
)
from frp_mlde.visualization.style import set_global_plot_style

__all__ = [
    "set_global_plot_style",
    "VARIANT_ORDER",
    "VARIANT_COLORS",
    "DATASET_ORDER",
    "DATASET_COLORS",
    "DATASET_LABELS",
    "variant_color",
    "dataset_color",
    "dataset_label",
    "facet_grid",
    "facet_axis_labels",
    "facet_panel_title",
    "facet_panel_ticks",
    "facet_side_legend",
]
