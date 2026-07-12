"""Shim re-exporting the canonical figure palette from the ``frp_mlde`` package.

Mirrors ``seaborn_plot_style.py`` so notebooks that add ``scripts/`` to
``sys.path`` can ``from utils.palette import VARIANT_COLORS, DATASET_COLORS, ...``
without needing ``frp_mlde`` on the path directly.
"""

from pathlib import Path
import sys

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if _SRC_ROOT.exists() and str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from frp_mlde.visualization.palette import (  # noqa: E402
    DATASET_COLORS,
    DATASET_LABELS,
    DATASET_ORDER,
    VARIANT_COLORS,
    VARIANT_ORDER,
    dataset_color,
    dataset_label,
    variant_color,
)

__all__ = [
    "VARIANT_ORDER",
    "VARIANT_COLORS",
    "DATASET_ORDER",
    "DATASET_COLORS",
    "DATASET_LABELS",
    "variant_color",
    "dataset_color",
    "dataset_label",
]
