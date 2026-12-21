"""Helpers for vendoring per-assay sweep outputs from ``mlde_prot`` into this repo.

Each ProteinGym-scale sweep in ``mlde_prot`` publishes one directory per assay holding
small CSV tables. The notebooks here read a single parquet per table instead, copied into
``data/`` so the analysis is self-contained. These helpers do that copy:

* :func:`selected_assays` reads the shared ``in_sweep & in_prior`` assay selection,
* :func:`stack_assays` writes one parquet with a fixed schema and one row group per assay,
* :func:`sha256` and :func:`write_checksums` record what was read, so a later copy can be
  checked against the files a given run consumed.

A fixed schema means column types never depend on the values of a single assay, and one
row group per assay keeps peak memory at the largest single assay.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


#: Assays the manifest flags ``in_sweep & in_prior`` but the shared set still drops,
#: mapped to why. ``PIN1_HUMAN_Tsuboyama_2023_1I6C`` has 802 variants, below the 874 the
#: revised batch-size sweep needs (480-evaluation slice + 384 holdout + 10 pool), so that
#: sweep never ran it; it is dropped from the other two figures as well so all three
#: report on one landscape set. This is a pool-size limit, not a quality problem.
SHARED_EXCLUSIONS: dict[str, str] = {
    "PIN1_HUMAN_Tsuboyama_2023_1I6C": "pool of 802 variants is below the 874 the "
    "revised batch-size sweep needs",
}


def selected_assays(manifest_csv: Path) -> list[str]:
    """DMS_ids flagged ``in_sweep & in_prior`` in the manifest, less :data:`SHARED_EXCLUSIONS`.

    This is the shared landscape set every simulation figure reports on; the two manifest
    columns stopped being nested, so both are required.
    """
    manifest = pd.read_csv(manifest_csv, usecols=["DMS_id", "in_sweep", "in_prior"])
    selected = manifest.loc[manifest["in_sweep"] & manifest["in_prior"], "DMS_id"]
    return sorted(set(selected) - set(SHARED_EXCLUSIONS))


def sha256(path: Path) -> str:
    """Hex sha256 digest of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_assay(path: Path, assay: str, schema: pa.Schema) -> pd.DataFrame:
    """One assay's table, with its columns and ``dataset`` column validated."""
    frame = pd.read_csv(path)
    if list(frame.columns) != schema.names:
        raise ValueError(f"{path}: columns {list(frame.columns)} != {schema.names}")
    if set(frame["dataset"]) != {assay}:
        raise ValueError(
            f"{path}: dataset column {sorted(set(frame['dataset']))} != folder {assay}"
        )
    return frame


def stack_assays(
    assays: list[str],
    source_dir: Path,
    filename: str,
    schema: pa.Schema,
    destination: Path,
) -> tuple[int, dict[Path, str]]:
    """Stack ``source_dir/<assay>/<filename>`` into one parquet file.

    Writes one row group per assay. Returns the row count and the sha256 digest of every
    source file read, for :func:`write_checksums`.
    """
    n_rows = 0
    digests: dict[Path, str] = {}
    with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
        for assay in assays:
            path = source_dir / assay / filename
            digests[path] = sha256(path)
            frame = read_assay(path, assay, schema)
            writer.write_table(
                pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
            )
            n_rows += len(frame)
    return n_rows, digests


def write_checksums(digests: dict[Path, str], source_dir: Path, destination: Path) -> int:
    """Write ``sha256  <path relative to source_dir>`` lines; return the number written.

    Check them later with ``sha256sum -c`` run inside ``source_dir``.
    """
    lines = [
        f"{digest}  {path.relative_to(source_dir)}"
        for path, digest in sorted(digests.items())
    ]
    destination.write_text(
        f"# sha256 of the source files under {source_dir}\n" + "\n".join(lines) + "\n"
    )
    return len(lines)
