"""Top-level package for reusable FRP MLDE utilities.

This package is introduced as the canonical home for reusable Python code in
the repository. Existing utility modules remain in place during the migration
to avoid breaking notebooks, tests, and scripts.
"""

__version__ = "0.1.0"

__all__ = [
    "bayesian_opt",
    "data",
    "ml",
    "mutations",
    "priors_mean",
    "protein_lm",
    "sequences",
    "statistics",
    "visualization",
]
