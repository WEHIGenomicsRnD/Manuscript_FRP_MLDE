"""
Compute masked marginal fitness scores for protein mutations using ESM models.

This module scores protein mutations using the masked marginal scoring method:

    Fitness = Σ_{i∈M} [log p(x_i^mut | x_{-i}) - log p(x_i^WT | x_{-i})]

where M are the mutation positions, x_i^mut is the mutant residue at position i,
and x_i^WT is the wild-type residue. All mutation positions are masked simultaneously
in a single forward pass for efficiency.

Mutation Notation:
    - Single mutation: >A23F (wild-type A at position 23 mutated to F)
    - Multiple mutations: >A23F_G45D_L67V (underscore-separated)
    - Positions are 1-indexed (biological convention)

Fitness Interpretation:
    - Positive score: Mutation predicted to improve fitness vs wild-type
    - Negative score: Mutation predicted to reduce fitness vs wild-type
    - Zero: No predicted change

Key functions:
    - load_model: Load and prepare an ESM model for inference
    - parse_mutations_from_id: Extract mutations from sequence ID
    - validate_mutations: Verify mutations match actual sequences
    - score_sequence_fitness: Score mutant sequences against wild-type reference

SETUP REQUIREMENT
-----------------
This module requires the mlde_gpu environment to be activated before use:

    $ source scripts/activate_env.sh

The environment must be active for:
    - PyTorch and GPU support (torch, cuda)
    - ESM models (esm, esm3, esmc)
    - Dependencies: pandas, tqdm, Biopython
"""

from typing import Dict, List, Optional, Tuple, Union
import re
import torch
import pandas as pd
from esm.models.esm3 import ESM3
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig, ESMProteinTensor
from tqdm import tqdm


# Standard amino acids for sequence validation
STANDARD_AA: set[str] = set("ACDEFGHIKLMNPQRSTVWY")


def load_model(
    model_type: str = "esm3_open",
    model_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Union[ESM3, ESMC]:
    """
    Load and prepare an ESM model for inference.

    Loads a pretrained ESM model (ESM3 or ESMC) and transfers it to the specified device.
    The model is set to evaluation mode to disable dropout and batch normalization updates.

    Parameters
    ----------
    model_type : str, optional
        Model identifier. Supported values: "esmc_300M", "esmc_600M", "esm3_open".
        Default is "esm3_open".
    model_path : Optional[str], optional
        Local path to model checkpoint. If None, attempts to load from HuggingFace hub.
        Default is None.
    device : Optional[torch.device], optional
        Device to load model onto (e.g., torch.device("cuda") or torch.device("cpu")).
        If None, automatically selects CUDA if available, else CPU.
        Default is None.

    Returns
    -------
    Union[ESM3, ESMC]
        Loaded model in evaluation mode.

    Raises
    ------
    ValueError
        If model_type is not one of the supported models.
    RuntimeError
        If model loading fails (e.g., network issues, corrupted checkpoint).

    Examples
    --------
    >>> model = load_model("esm3_open")  # Auto-device selection
    >>> model = load_model("esmc_300M", device=torch.device("cpu"))  # CPU
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        if model_type == "esmc_300M":
            model = ESMC.from_pretrained(model_path or "esmc_300m").to(device)
        elif model_type == "esmc_600M":
            model = ESMC.from_pretrained(model_path or "esmc_600m").to(device)
        elif model_type == "esm3_open":
            model = ESM3.from_pretrained(model_path or "esm3-open").to(device)
        else:
            raise ValueError(
                f"Unsupported model type: {model_type}. "
                f"Choose from: 'esmc_300M', 'esmc_600M', 'esm3_open'"
            )

        model.eval()
        return model
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{model_type}': {str(e)}"
        ) from e


def validate_sequence(sequence: str) -> bool:
    """
    Validate that a sequence contains only standard amino acids.

    Parameters
    ----------
    sequence : str
        Protein sequence to validate.

    Returns
    -------
    bool
        True if all characters are standard amino acids, False otherwise.

    Examples
    --------
    >>> validate_sequence("ACDEFGHIKLMNPQRSTVWY")
    True
    >>> validate_sequence("ACDEFX")
    False
    """
    return set(sequence.upper()).issubset(STANDARD_AA)


def parse_mutations_from_id(sequence_id: str) -> List[Tuple[int, str, str]]:
    """
    Parse mutation notation from sequence ID into structured format.

    Extracts underscore-separated mutations in format <WT><Pos><Mut>.
    Positions are 1-indexed (biological convention).

    Parameters
    ----------
    sequence_id : str
        Sequence identifier containing mutation notation.
        Examples: "A23F", "variant1_A23F_G45D", "A23F_G45D_L67V".

    Returns
    -------
    List[Tuple[int, str, str]]
        List of (position, wt_aa, mut_aa) tuples.
        Position is 1-indexed.

    Raises
    ------
    ValueError
        If no valid mutations found in sequence ID or if mutation format is invalid.

    Examples
    --------
    >>> parse_mutations_from_id("A23F")
    [(23, 'A', 'F')]
    >>> parse_mutations_from_id("variant1_A23F_G45D")
    [(23, 'A', 'F'), (45, 'G', 'D')]
    >>> parse_mutations_from_id("A23F_G45D_L67V")
    [(23, 'A', 'F'), (45, 'G', 'D'), (67, 'L', 'V')]
    """
    # Mutation pattern: single letter (WT), digits (position), single letter (mutant)
    mutation_pattern = r'([A-Z])(\d+)([A-Z])'
    
    matches = re.findall(mutation_pattern, sequence_id.upper())
    
    if not matches:
        raise ValueError(
            f"No valid mutations found in sequence ID: '{sequence_id}'. "
            f"Expected format: 'A23F' or 'A23F_G45D' (underscore-separated). "
            f"Mutation notation must be <WT><Position><Mut> with 1-indexed positions."
        )
    
    mutations = []
    for wt_aa, pos_str, mut_aa in matches:
        pos = int(pos_str)
        if pos < 1:
            raise ValueError(
                f"Invalid position {pos} in mutation {wt_aa}{pos}{mut_aa}. "
                f"Positions must be >= 1 (1-indexed)."
            )
        if wt_aa not in STANDARD_AA or mut_aa not in STANDARD_AA:
            raise ValueError(
                f"Invalid amino acid in mutation {wt_aa}{pos}{mut_aa}. "
                f"Valid amino acids: {sorted(STANDARD_AA)}"
            )
        mutations.append((pos, wt_aa, mut_aa))
    
    return mutations


def validate_mutations(
    mutations: List[Tuple[int, str, str]],
    wild_type_sequence: str,
    mutant_sequence: str,
    sequence_id: str = "<unknown>",
) -> None:
    """
    Validate that parsed mutations match actual sequence differences.

    Checks that:
    1. Wild-type sequence has expected amino acid at mutation positions
    2. Mutant sequence has expected amino acid at mutation positions
    3. Positions are within sequence bounds

    Parameters
    ----------
    mutations : List[Tuple[int, str, str]]
        List of (position, wt_aa, mut_aa) tuples. Positions are 1-indexed.
    wild_type_sequence : str
        Reference wild-type sequence.
    mutant_sequence : str
        Mutant sequence to validate.
    sequence_id : str, optional
        Sequence identifier for error messages. Default is "<unknown>".

    Raises
    ------
    ValueError
        If mutations don't match actual sequence differences or positions are out of bounds.

    Examples
    --------
    >>> wt = "ACDEFG"
    >>> mut = "FCDEFG"
    >>> validate_mutations([(1, 'A', 'F')], wt, mut, "A1F")
    # No error - mutation matches
    
    >>> validate_mutations([(1, 'A', 'G')], wt, mut, "A1G")
    ValueError: Mutation A1G: mutant sequence has 'F' at position 1, expected 'G'
    """
    wt_len = len(wild_type_sequence)
    mut_len = len(mutant_sequence)
    
    if wt_len != mut_len:
        raise ValueError(
            f"Sequence '{sequence_id}': wild-type and mutant sequences have different lengths. "
            f"Wild-type: {wt_len}, Mutant: {mut_len}"
        )
    
    for pos, wt_aa, mut_aa in mutations:
        # Check position bounds
        if pos < 1 or pos > wt_len:
            raise ValueError(
                f"Sequence '{sequence_id}': mutation {wt_aa}{pos}{mut_aa} position out of bounds. "
                f"Sequence length: {wt_len}, Position: {pos} (1-indexed)"
            )
        
        # Convert to 0-indexed for sequence access
        idx = pos - 1
        
        # Check wild-type match
        actual_wt = wild_type_sequence[idx].upper()
        if actual_wt != wt_aa:
            raise ValueError(
                f"Sequence '{sequence_id}': mutation {wt_aa}{pos}{mut_aa} mismatch. "
                f"Wild-type sequence has '{actual_wt}' at position {pos}, expected '{wt_aa}'"
            )
        
        # Check mutant match
        actual_mut = mutant_sequence[idx].upper()
        if actual_mut != mut_aa:
            raise ValueError(
                f"Sequence '{sequence_id}': mutation {wt_aa}{pos}{mut_aa} mismatch. "
                f"Mutant sequence has '{actual_mut}' at position {pos}, expected '{mut_aa}'"
            )


def _score_mutations_masked_marginal(
    mutant_sequence: str,
    wild_type_sequence: str,
    mutations: List[Tuple[int, str, str]],
    model: Union[ESM3, ESMC],
    device: Optional[torch.device] = None,
) -> Tuple[float, float, float]:
    """
    Compute masked marginal fitness score for mutations.

    Implements the masked marginal scoring function:
        Fitness = Σ_{i∈M} [log p(x_i^mut | x_{-i}) - log p(x_i^WT | x_{-i})]

    All mutation positions are masked simultaneously in a single forward pass
    for computational efficiency.

    Parameters
    ----------
    mutant_sequence : str
        Mutant protein sequence (must contain only standard amino acids).
    wild_type_sequence : str
        Wild-type reference sequence (same length as mutant_sequence).
    mutations : List[Tuple[int, str, str]]
        List of (position, wt_aa, mut_aa) tuples. Positions are 1-indexed.
    model : Union[ESM3, ESMC]
        Loaded ESM model in eval mode.
    device : Optional[torch.device], optional
        Device for inference. If None, uses model's current device.
        Default is None.

    Returns
    -------
    Tuple[float, float, float]
        (fitness, wt_logp_sum, mut_logp_sum) where:
        - fitness: Summed log-probability difference (mut - wt)
        - wt_logp_sum: Sum of wild-type log-probabilities
        - mut_logp_sum: Sum of mutant log-probabilities

    Raises
    ------
    ValueError
        If sequences are empty, contain invalid amino acids, or have mismatched lengths.
    RuntimeError
        If encoding or inference fails.

    Examples
    --------
    >>> model = load_model("esm3_open")
    >>> wt = "ACDEFG"
    >>> mut = "FCDEFG"
    >>> mutations = [(1, 'A', 'F')]
    >>> fitness, wt_logp, mut_logp = _score_mutations_masked_marginal(mut, wt, mutations, model)
    >>> print(f"Fitness (mut-wt): {fitness:.4f}")
    """
    if not mutant_sequence or not wild_type_sequence:
        raise ValueError("Sequences cannot be empty")
    if not validate_sequence(mutant_sequence):
        raise ValueError(
            f"Mutant sequence contains invalid amino acids. "
            f"Valid amino acids: {sorted(STANDARD_AA)}"
        )
    if not validate_sequence(wild_type_sequence):
        raise ValueError(
            f"Wild-type sequence contains invalid amino acids. "
            f"Valid amino acids: {sorted(STANDARD_AA)}"
        )
    if len(mutant_sequence) != len(wild_type_sequence):
        raise ValueError(
            f"Mutant and wild-type sequences have different lengths: "
            f"{len(mutant_sequence)} vs {len(wild_type_sequence)}"
        )
    if not mutations:
        raise ValueError("Mutations list cannot be empty")

    if device is None:
        device = next(model.parameters()).device

    try:
        # Encode the mutant sequence once
        protein = ESMProtein(sequence=mutant_sequence)
        protein_tensor = model.encode(protein)
        sequence_tokens = protein_tensor.sequence

        # Determine mask token ID
        mask_token_id = getattr(model, "mask_token_id", 32)
        if isinstance(model, ESM3) and hasattr(model, "tokenizers"):
            mask_token_id = model.tokenizers.sequence.mask_token_id

        # Create masked tensor with ALL mutation positions masked simultaneously
        masked_tokens = sequence_tokens.clone()
        mutation_token_positions = []
        for pos, wt_aa, mut_aa in mutations:
            token_pos = pos  # pos is 1-indexed, +1 for BOS = pos+1-1 = pos
            masked_tokens[token_pos] = mask_token_id
            mutation_token_positions.append(token_pos)

        # Single forward pass with all positions masked
        masked_tensor = ESMProteinTensor(sequence=masked_tokens)
        with torch.no_grad():
            logits_output = model.logits(masked_tensor, LogitsConfig(sequence=True))
            logits = logits_output.logits.sequence[0]  # Shape: [seq_len+2, vocab_size]
            # Cast to float32 to handle dtype mismatches with BFloat16 models
            logits = logits.float()

        # Extract log-probabilities for wild-type and mutant amino acids
        wt_logp_sum = 0.0
        mut_logp_sum = 0.0

        for pos, wt_aa, mut_aa in mutations:
            token_pos = pos
            logits_at_pos = logits[token_pos]
            # Ensure logits_at_pos is float32 for log_softmax operation
            if logits_at_pos.dtype != torch.float32:
                logits_at_pos = logits_at_pos.float()
            logp = torch.log_softmax(logits_at_pos, dim=-1)

            # Get token IDs for wild-type and mutant amino acids
            # Use the original unmasked token ID for mutant (from encoded sequence)
            # Explicitly convert to int to handle BFloat16 dtype on GPU
            mut_token_id = int(sequence_tokens[token_pos].item())

            # For wild-type, we need to get the token ID from encoding WT amino acid
            # Create temporary protein with just the WT amino acid to get its token
            wt_protein = ESMProtein(sequence=wt_aa)
            wt_tensor = model.encode(wt_protein)
            wt_token_id = int(wt_tensor.sequence[1].item())  # Position 1 (after BOS)

            # Extract log-probabilities
            wt_logp = logp[wt_token_id].item()
            mut_logp = logp[mut_token_id].item()

            wt_logp_sum += wt_logp
            mut_logp_sum += mut_logp

        # Fitness is the difference: log p(mut) - log p(wt)
        fitness = mut_logp_sum - wt_logp_sum

        return fitness, wt_logp_sum, mut_logp_sum

    except Exception as e:
        raise RuntimeError(
            f"Failed to compute masked marginal score: {str(e)}"
        ) from e


def score_sequence_fitness(
    mutant_sequence: str,
    wild_type_sequence: str,
    mutations: List[Tuple[int, str, str]],
    model: Optional[Union[ESM3, ESMC]] = None,
    model_type: str = "esm3_open",
    model_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Union[float, int]]:
    """
    Score fitness for a mutant sequence using masked marginal scoring.

    Computes the masked marginal fitness score:
        Fitness = Σ_{i∈M} [log p(x_i^mut | x_{-i}) - log p(x_i^WT | x_{-i})]

    All mutation positions are masked simultaneously for efficiency.

    Parameters
    ----------
    mutant_sequence : str
        Mutant protein sequence.
    wild_type_sequence : str
        Wild-type reference sequence.
    mutations : List[Tuple[int, str, str]]
        List of (position, wt_aa, mut_aa) tuples. Positions are 1-indexed.
    model : Optional[Union[ESM3, ESMC]], optional
        Preloaded ESM model in eval mode. If None, model will be loaded using
        model_type and model_path. Default is None.
    model_type : str, optional
        Model identifier if model is None. Supported: "esmc_300M", "esmc_600M", "esm3_open".
        Default is "esm3_open".
    model_path : Optional[str], optional
        Local path to model checkpoint. Used only if model is None. Default is None.
    device : Optional[torch.device], optional
        Device for inference. If None, automatically selects CUDA if available, else CPU.
        Default is None.

    Returns
    -------
    Dict[str, Union[float, int]]
        Dictionary with keys:
        - 'fitness': Summed log-probability difference (mut - wt)
        - 'wt_logp': Sum of wild-type log-probabilities
        - 'mut_logp': Sum of mutant log-probabilities
        - 'n_mutations': Number of mutations

    Raises
    ------
    ValueError
        If sequences are invalid or mutations list is empty.
    RuntimeError
        If model loading or inference fails.

    Examples
    --------
    >>> # Single mutation
    >>> result = score_sequence_fitness(
    ...     mutant_sequence="FCDEFG",
    ...     wild_type_sequence="ACDEFG",
    ...     mutations=[(1, 'A', 'F')]
    ... )
    >>> print(f"Fitness: {result['fitness']:.4f}")

    >>> # Multiple mutations
    >>> result = score_sequence_fitness(
    ...     mutant_sequence="FCDFEG",
    ...     wild_type_sequence="ACDEFG",
    ...     mutations=[(1, 'A', 'F'), (4, 'E', 'F')]
    ... )
    >>> print(f"Fitness: {result['fitness']:.4f}, N mutations: {result['n_mutations']}")
    """
    # Load model if not provided
    if model is None:
        model = load_model(model_type=model_type, model_path=model_path, device=device)

    # Set device from model if not explicitly provided
    if device is None:
        device = next(model.parameters()).device

    # Score mutations
    fitness, wt_logp_sum, mut_logp_sum = _score_mutations_masked_marginal(
        mutant_sequence=mutant_sequence,
        wild_type_sequence=wild_type_sequence,
        mutations=mutations,
        model=model,
        device=device,
    )

    return {
        "fitness": fitness,
        "wt_logp": wt_logp_sum,
        "mut_logp": mut_logp_sum,
        "n_mutations": len(mutations),
    }


if __name__ == "__main__":
    """
    Command-line interface for masked marginal fitness scoring.

    Reads mutant sequences from FASTA file, parses mutations from sequence IDs,
    validates against wild-type reference, and computes masked marginal scores.

    Sequence ID Format:
        - Single mutation: >A23F
        - Multiple mutations: >A23F_G45D_L67V (underscore-separated)
        - Positions are 1-indexed (biological convention)

    Usage:
        python score_entire_seq.py --input-fasta mutants.fasta \\
                                   --wild-type-fasta wild_type.fasta \\
                                   --output-csv scores.csv.gz \\
                                   --model-type esm3_open \\
                                   --device cuda

    REQUIRED: Activate environment before running this script.
        $ source scripts/activate_env.sh
    """
    import sys
    import argparse
    from pathlib import Path
    from Bio import SeqIO

    parser = argparse.ArgumentParser(
        description="Score protein mutations using ESM models with masked marginal scoring.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Sequence ID format:
  Single mutation:     >A23F
  Multiple mutations:  >A23F_G45D_L67V (underscore-separated)
  Positions are 1-indexed (biological convention)

Example:
  python score_entire_seq.py \\
      --input-fasta mutants.fasta \\
      --wild-type-fasta wild_type.fasta \\
      --output-csv scores.csv.gz
        """
    )
    parser.add_argument(
        "--input-fasta",
        type=str,
        required=True,
        help="Path to input FASTA file with mutant sequences",
    )
    parser.add_argument(
        "--wild-type-fasta",
        type=str,
        required=True,
        help="Path to FASTA file with wild-type reference sequence (single sequence)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        required=True,
        help="Path to output CSV.gz file for results",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="esm3_open",
        choices=["esmc_300M", "esmc_600M", "esm3_open"],
        help="ESM model to use (default: esm3_open)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference: 'cuda' or 'cpu' (default: cuda)",
    )

    args = parser.parse_args()

    try:
        # Validate input files
        input_path = Path(args.input_fasta)
        if not input_path.exists():
            print(f"ERROR: Input FASTA file not found: {input_path}", file=sys.stderr)
            sys.exit(1)

        wt_path = Path(args.wild_type_fasta)
        if not wt_path.exists():
            print(f"ERROR: Wild-type FASTA file not found: {wt_path}", file=sys.stderr)
            sys.exit(1)

        # Load wild-type sequence
        print(f"Reading wild-type sequence from: {wt_path}")
        wt_records = list(SeqIO.parse(wt_path, "fasta"))
        if len(wt_records) == 0:
            print("ERROR: Wild-type FASTA file is empty", file=sys.stderr)
            sys.exit(1)
        if len(wt_records) > 1:
            print(
                f"ERROR: Wild-type FASTA file contains {len(wt_records)} sequences. "
                f"Expected exactly one sequence.",
                file=sys.stderr
            )
            sys.exit(1)

        wild_type_sequence = str(wt_records[0].seq).upper()
        wt_id = wt_records[0].id
        print(f"Wild-type sequence ID: {wt_id}")
        print(f"Wild-type sequence length: {len(wild_type_sequence)}")

        # Validate wild-type sequence
        if not validate_sequence(wild_type_sequence):
            print(
                f"ERROR: Wild-type sequence contains invalid amino acids. "
                f"Valid amino acids: {sorted(STANDARD_AA)}",
                file=sys.stderr
            )
            sys.exit(1)

        # Parse device
        device = torch.device(args.device)
        print(f"Using device: {device}")

        # Load model
        print(f"Loading model: {args.model_type}")
        model = load_model(args.model_type, device=device)

        # Read mutant sequences
        print(f"Reading mutant sequences from: {input_path}")
        mutant_records = list(SeqIO.parse(input_path, "fasta"))
        print(f"Loaded {len(mutant_records)} mutant sequences")

        # Score sequences
        print("Scoring sequences...")
        results = []
        skipped_wt = 0
        skipped_errors = 0

        for record in tqdm(mutant_records, desc="Processing sequences", unit="seq"):
            seq_id = record.id
            mutant_seq = str(record.seq).upper()

            try:
                # Parse mutations from sequence ID
                mutations = parse_mutations_from_id(seq_id)

                # Validate mutations against sequences
                validate_mutations(mutations, wild_type_sequence, mutant_seq, seq_id)

                # Score mutant
                result = score_sequence_fitness(
                    mutant_sequence=mutant_seq,
                    wild_type_sequence=wild_type_sequence,
                    mutations=mutations,
                    model=model,
                    device=device,
                )

                # Format mutations string
                mutations_str = "_".join([f"{wt}{pos}{mut}" for pos, wt, mut in mutations])

                results.append({
                    "id": seq_id,
                    "sequence": mutant_seq,
                    "fitness": result["fitness"],
                    "wt_logp": result["wt_logp"],
                    "mut_logp": result["mut_logp"],
                    "n_mutations": result["n_mutations"],
                    "mutations": mutations_str,
                })

            except ValueError as e:
                # Check if it's because no mutations were found (might be wild-type)
                if "No valid mutations found" in str(e):
                    print(f"WARNING: Skipping '{seq_id}' - no mutations found in ID (may be wild-type)", file=sys.stderr)
                    skipped_wt += 1
                else:
                    print(f"ERROR: Failed to process '{seq_id}': {str(e)}", file=sys.stderr)
                    skipped_errors += 1
            except Exception as e:
                print(f"ERROR: Failed to score '{seq_id}': {str(e)}", file=sys.stderr)
                skipped_errors += 1

        # Convert to DataFrame
        if not results:
            print("ERROR: No sequences were successfully scored", file=sys.stderr)
            sys.exit(1)

        results_df = pd.DataFrame(results)

        # Write output
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_path, index=False, compression="gzip")
        print(f"\nResults written to: {output_path}")
        print(f"Successfully scored: {len(results_df)} sequences")
        if skipped_wt > 0:
            print(f"Skipped (no mutations): {skipped_wt} sequences")
        if skipped_errors > 0:
            print(f"Skipped (errors): {skipped_errors} sequences")

    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

