"""Mutation parsing and validation helpers."""

import re
from typing import Optional


def validate_sequence(seq: str, allow_x: bool = False) -> bool:
    """Return ``True`` when a protein sequence contains only valid residues."""
    standard_aa = set("ACDEFGHIKLMNPQRSTVWY")
    if allow_x:
        standard_aa.add("X")
    return set(seq.upper()).issubset(standard_aa)


def parse_mutation(mut_str: str) -> Optional[tuple[str, int, str]]:
    """Parse mutation notation like ``A23F`` into components."""
    match = re.match(r"^([A-Z])(\d+)([A-Z\*])$", mut_str.strip().upper())
    if match:
        wt_aa, pos_str, mut_aa = match.groups()
        return (wt_aa, int(pos_str), mut_aa)
    return None


def classify_mutant_type(sample_id: str) -> str:
    """Classify a sample identifier as WT, single, multi, or other."""
    sample_id_stripped = str(sample_id).strip()

    if any(char.islower() for char in sample_id_stripped):
        raise ValueError(
            f"Sample ID '{sample_id_stripped}' contains lowercase letters. "
            "All Sample IDs must be uppercase (e.g., 'A23F', not 'a23f')."
        )

    sample_id_upper = sample_id_stripped.upper()
    if sample_id_upper == "WT":
        return "WT"
    if "_" in sample_id_upper:
        return "Multi"
    if parse_mutation(sample_id_upper) is not None:
        return "Single"
    return "Other"


def parse_multimutant(multi_id: str) -> Optional[list[str]]:
    """Parse multi-mutant notation like ``A23F_G45D`` into components."""
    if "_" not in str(multi_id):
        return None
    mutations = str(multi_id).strip().upper().split("_")
    if all(parse_mutation(mutation) is not None for mutation in mutations):
        return mutations
    return None


def parse_mutation_string(mutation_id: str) -> int:
    """Extract the 1-indexed position from a mutation string."""
    match = re.search(r"(\d+)", mutation_id)
    if not match:
        raise ValueError(f"Cannot parse position from mutation string: {mutation_id}")
    return int(match.group(1))


__all__ = [
    "classify_mutant_type",
    "parse_multimutant",
    "parse_mutation",
    "parse_mutation_string",
    "validate_sequence",
]