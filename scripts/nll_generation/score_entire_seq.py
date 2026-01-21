"""
Compute whole-sequence fitness scores using ESM models with masked token prediction.

This module provides utilities to score protein sequences using ESM3 or ESMC models.
Fitness is computed as the average log-probability of wild-type amino acids when
other positions are masked during forward passes.

The metric is effectively NLL (negative log-likelihood).
More negative = worse fitness (lower predicted probability for true amino acids)
Less negative (closer to 0) = better fitness (higher predicted probability)

Key functions:
    - load_model: Load and prepare an ESM model for inference.
    - score_sequence_fitness: Score single or multiple sequences with optional batching.

SETUP REQUIREMENT
-----------------
This module requires the mlde_gpu environment to be activated before use:

    $ source scripts/activate_env.sh

The environment must be active for:
    - PyTorch and GPU support (torch, cuda)
    - ESM models (esm, esm3, esmc)
    - Dependencies: pandas, tqdm, Biopython
"""

from typing import Dict, Optional, Union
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


def _compute_sequence_score(
    sequence: str,
    model: Union[ESM3, ESMC],
    device: Optional[torch.device] = None,
) -> float:
    """
    Compute average fitness score for a single sequence.

    Encodes the sequence, then iteratively masks each position and computes the
    log-probability of the wild-type amino acid at that position. Fitness is
    the mean across all positions.

    Parameters
    ----------
    sequence : str
        Protein sequence (must contain only standard amino acids).
    model : Union[ESM3, ESMC]
        Loaded ESM model in eval mode.
    device : Optional[torch.device], optional
        Device for inference. If None, uses model's current device.
        Default is None.

    Returns
    -------
    float
        Average log-probability (fitness score) for the sequence.

    Raises
    ------
    ValueError
        If sequence is empty or contains non-standard amino acids.
    RuntimeError
        If encoding or inference fails.

    Examples
    --------
    >>> model = load_model("esm3_open")
    >>> score = _compute_sequence_score("ACDEFGHIKLMNPQRSTVWY", model)
    >>> print(f"Fitness: {score:.4f}")
    """
    if not sequence:
        raise ValueError("Sequence cannot be empty")
    if not validate_sequence(sequence):
        raise ValueError(
            f"Sequence contains invalid amino acids. "
            f"Valid amino acids: {sorted(STANDARD_AA)}"
        )

    if device is None:
        device = next(model.parameters()).device

    try:
        # Pre-encode the full sequence once
        protein = ESMProtein(sequence=sequence)
        protein_tensor = model.encode(protein)

        sequence_tokens = protein_tensor.sequence
        seq_len = len(sequence)

        # Determine mask token ID based on model type
        mask_token_id = getattr(model, "mask_token_id", 32)
        if isinstance(model, ESM3) and hasattr(model, "tokenizers"):
            mask_token_id = model.tokenizers.sequence.mask_token_id

        total_score = 0.0

        # Mask & logits only in loop (no gradient computation)
        with torch.no_grad():
            for seq_pos in range(seq_len):
                token_pos = seq_pos + 1  # Account for BOS (beginning-of-sequence) token
                masked_tokens = sequence_tokens.clone()
                masked_tokens[token_pos] = mask_token_id
                masked_tensor = ESMProteinTensor(sequence=masked_tokens)
                logits = model.logits(masked_tensor, LogitsConfig(sequence=True)).logits.sequence[0, token_pos]
                logp = torch.log_softmax(logits, dim=-1)
                orig_id = sequence_tokens[token_pos].item()
                total_score += logp[orig_id].item()

        # Return average log-probability as fitness score
        return total_score / seq_len

    except Exception as e:
        raise RuntimeError(
            f"Failed to compute sequence score: {str(e)}"
        ) from e


def score_sequence_fitness(
    sequence: Union[str, Dict[str, str]],
    model: Optional[Union[ESM3, ESMC]] = None,
    model_type: str = "esm3_open",
    model_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Union[float, pd.DataFrame]:
    """
    Score fitness for single or multiple protein sequences.

    Computes average log-probability (fitness score) using masked token prediction.
    For single sequences, returns a scalar. For multiple sequences (dict input),
    returns a DataFrame with columns ['id', 'sequence', 'fitness'].

    Parameters
    ----------
    sequence : Union[str, Dict[str, str]]
        If str: single protein sequence.
        If dict: mapping of sequence IDs to sequences.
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
    Union[float, pd.DataFrame]
        - float: Average fitness score for single sequence input.
        - pd.DataFrame: Columns ['id', 'sequence', 'fitness'] for dict input.

    Raises
    ------
    ValueError
        If input is not a string or dict, or if sequence is invalid.
    RuntimeError
        If model loading or inference fails.

    Examples
    --------
    >>> # Single sequence
    >>> score = score_sequence_fitness("ACDEFGHIKLMNPQRSTVWY")
    >>> print(f"Fitness: {score:.4f}")

    >>> # Multiple sequences
    >>> sequences = {
    ...     "seq1": "ACDEFGHIKLMNPQRSTVWY",
    ...     "seq2": "MVHLTPEEKS",
    ... }
    >>> results = score_sequence_fitness(sequences, model_type="esmc_300M")
    >>> print(results)
    """
    # Load model if not provided
    if model is None:
        model = load_model(model_type=model_type, model_path=model_path, device=device)

    # Set device from model if not explicitly provided
    if device is None:
        device = next(model.parameters()).device

    # Process dict of sequences
    if isinstance(sequence, dict):
        records = []
        for seq_id, seq in tqdm(sequence.items(), desc="Processing sequences", unit="seq"):
            fitness = _compute_sequence_score(seq, model, device)
            records.append({"id": seq_id, "sequence": seq, "fitness": fitness})
        return pd.DataFrame(records)

    # Process single sequence
    if not isinstance(sequence, str):
        raise ValueError(
            f"Input must be a sequence string or a dict of sequences, "
            f"got {type(sequence).__name__}"
        )

    return _compute_sequence_score(sequence, model, device)


if __name__ == "__main__":
    """
    Command-line interface for sequence fitness scoring.

    Reads protein sequences from FASTA file, scores them using ESM models,
    and writes results to compressed CSV file.

    Usage:
        python score_entire_seq.py --input-fasta sequences.fasta \\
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
        description="Score protein sequences using ESM models with masked token prediction."
    )
    parser.add_argument(
        "--input-fasta",
        type=str,
        required=True,
        help="Path to input FASTA file with protein sequences",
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
        # Validate input file
        input_path = Path(args.input_fasta)
        if not input_path.exists():
            print(f"ERROR: Input FASTA file not found: {input_path}", file=sys.stderr)
            sys.exit(1)

        # Parse device
        device = torch.device(args.device)
        print(f"Using device: {device}")

        # Load model
        print(f"Loading model: {args.model_type}")
        model = load_model(args.model_type, device=device)

        # Read FASTA sequences
        print(f"Reading sequences from: {input_path}")
        sequences = {}
        for record in SeqIO.parse(input_path, "fasta"):
            sequences[record.id] = str(record.seq)
        print(f"Loaded {len(sequences)} sequences")

        # Score sequences
        print("Scoring sequences...")
        results_df = score_sequence_fitness(
            sequences, model=model, device=device
        )

        # Write output
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_path, index=False, compression="gzip")
        print(f"Results written to: {output_path}")
        print(f"Total sequences scored: {len(results_df)}")

    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        sys.exit(1)

