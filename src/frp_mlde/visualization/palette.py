"""Canonical colour maps for biological entities used across manuscript figures.

Every figure-generating notebook should import its colours from here rather than
defining a local palette, so that a given entity (an engineered variant, or a
ProteinGym DMS dataset) keeps the *same* colour in every panel it appears in.

Two maps are provided:

* :data:`VARIANT_COLORS` -- miRFP670nano3 parental + engineered variants, used by
  the biology figures (Fig 2 / Fig S3). Colours are the first four entries of the
  seaborn ``Dark2`` palette, matching the original explicit assignment in the
  Tycho DSF notebook (Fig 2d).
* :data:`DATASET_COLORS` -- the nine ProteinGym DMS landscapes, used by the
  retrospective-simulation figures (Fig 3 / Fig S1). Colours are ``tab10`` indexed
  by :data:`DATASET_ORDER` position.

Helper accessors (:func:`variant_color`, :func:`dataset_color`) normalise the key
(variant separators / dataset case) so callers can pass whatever notation they
already use.
"""

from __future__ import annotations

#: Canonical plotting order for the biological variants (parental first).
VARIANT_ORDER: list[str] = [
    "Parental",
    "K6G_L50F_A143T",
    "I130C_V138I_Q145K",
    "K6G_V68Y_T80V",
]

#: Variant -> hex colour. seaborn ``Dark2`` indices 0-3 (teal, orange, purple,
#: magenta). Matches the explicit map in ``tyco_dsf_analysis.ipynb`` (Fig 2d).
VARIANT_COLORS: dict[str, str] = {
    "Parental":          "#1b9e77",  # Dark2[0] teal
    "K6G_L50F_A143T":    "#d95f02",  # Dark2[1] orange
    "I130C_V138I_Q145K": "#7570b3",  # Dark2[2] purple
    "K6G_V68Y_T80V":     "#e7298a",  # Dark2[3] magenta
}

#: Canonical plotting / faceting order for the nine ProteinGym DMS landscapes
#: (``phot`` / CreiLOV last, matching the batch_size and priors_mean configs).
DATASET_ORDER: list[str] = [
    "a4d664",
    "f7ybw8",
    "cbs",
    "ccr5",
    "msh2",
    "grb2",
    "ncap",
    "rask",
    "phot",
]

#: Dataset key -> hex colour. matplotlib ``tab10`` indexed by ``DATASET_ORDER``
#: position (blue, orange, green, red, purple, brown, pink, grey, olive).
DATASET_COLORS: dict[str, str] = {
    "a4d664": "#1f77b4",  # tab10[0] blue
    "f7ybw8": "#ff7f0e",  # tab10[1] orange
    "cbs":    "#2ca02c",  # tab10[2] green
    "ccr5":   "#d62728",  # tab10[3] red
    "msh2":   "#9467bd",  # tab10[4] purple
    "grb2":   "#8c564b",  # tab10[5] brown
    "ncap":   "#e377c2",  # tab10[6] pink
    "rask":   "#7f7f7f",  # tab10[7] grey
    "phot":   "#bcbd22",  # tab10[8] olive
}

#: Dataset key -> display label for plot titles / legends. ``phot`` is annotated
#: with its common construct name, CreiLOV.
DATASET_LABELS: dict[str, str] = {
    "a4d664": "A4D664_9INFA",
    "f7ybw8": "F7YBW8_MESOW",
    "cbs":    "CBS_HUMAN",
    "ccr5":   "CCR5_HUMAN",
    "msh2":   "MSH2_HUMAN",
    "grb2":   "GRB2_HUMAN",
    "ncap":   "NCAP_I34A1",
    "rask":   "RASK_HUMAN",
    "phot":   "PHOT_CHLRE (CreiLOV)",
}


def _normalise_variant(name: str) -> str:
    """Canonicalise a variant label so hyphen/underscore notation both resolve."""
    return name.strip().replace("-", "_").replace(" ", "_")


def variant_color(name: str, default: str = "#666666") -> str:
    """Return the canonical colour for ``name`` (hyphen or underscore notation).

    Falls back to a neutral grey (``default``) for unknown labels so a plotting
    call never raises on an unexpected variant.
    """
    return VARIANT_COLORS.get(_normalise_variant(name), default)


def dataset_color(key: str, default: str = "#666666") -> str:
    """Return the canonical colour for ProteinGym dataset ``key`` (case-insensitive)."""
    return DATASET_COLORS.get(key.strip().lower(), default)


def dataset_label(key: str) -> str:
    """Return the display label for ProteinGym dataset ``key`` (upper-cased fallback)."""
    return DATASET_LABELS.get(key.strip().lower(), key.upper())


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
