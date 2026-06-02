"""Data path helpers for the FRP MLDE repository."""

import os
from pathlib import Path


def get_data_root() -> Path:
    """Return the repository data directory.

    Priority:
    1. ``DATA_ROOT`` environment variable.
    2. Repository-relative ``data`` directory inferred from this file.

    Raises
    ------
    FileNotFoundError
        If the data directory cannot be located.
    """
    if "DATA_ROOT" in os.environ:
        data_root = Path(os.environ["DATA_ROOT"]).resolve()
    else:
        data_root = Path(__file__).resolve().parents[3] / "data"

    if not data_root.exists():
        raise FileNotFoundError(
            f"Data root not found at {data_root}. "
            "Set DATA_ROOT environment variable or ensure data/ subfolder exists."
        )

    return data_root


__all__ = ["get_data_root"]