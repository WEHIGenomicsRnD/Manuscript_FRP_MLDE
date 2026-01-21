import torch
import numpy as np
import pandas as pd
from esm.models.esm3 import ESM3
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig, ESMProteinTensor
from tqdm import tqdm


def load_model(model_type="esmc_300M", model_path=None):
    if model_type == "esmc_300M":
        model = ESMC.from_pretrained(model_path or "esmc_300m").to("cuda")
    elif model_type == "esmc_600M":
        model = ESMC.from_pretrained(model_path or "esmc_600m").to("cuda")
    elif model_type == "esm3_open":
        model = ESM3.from_pretrained(model_path or "esm3-open").to("cuda")
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.eval()
    return model


def _compute_sequence_score(sequence, model, window_size=1024):
    """
    Internal: compute average fitness for one sequence string more efficiently.
    """
    # Pre-encode the full sequence once
    protein = ESMProtein(sequence=sequence)
    protein_tensor = model.encode(protein)

    sequence_tokens = protein_tensor.sequence
    seq_len = len(sequence)
    # Determine mask token id
    mask_token_id = getattr(model, "mask_token_id", 32)
    if isinstance(model, ESM3) and hasattr(model, "tokenizers"):
        mask_token_id = model.tokenizers.sequence.mask_token_id

    total_score = 0.0
    # Mask & logits only in loop
    with torch.no_grad():
        for seq_pos in range(seq_len):
            token_pos = seq_pos + 1  # account for BOS token
            masked_tokens = sequence_tokens.clone()
            masked_tokens[token_pos] = mask_token_id
            masked_tensor = ESMProteinTensor(sequence=masked_tokens)
            logits = model.logits(masked_tensor, LogitsConfig(sequence=True)).logits.sequence[0, token_pos]
            logp = torch.log_softmax(logits, dim=-1)
            orig_id = sequence_tokens[token_pos].item()
            total_score += logp[orig_id].item()

    # Return average log-probability as fitness
    return total_score / seq_len


def score_sequence_fitness(sequence, model=None, model_type="esm3_open", model_path=None, window_size=1024):
    """
    Scores fitness for either a single sequence or a dictionary of sequences.

    Args:
        sequence (str or dict): If str, a single protein sequence; if dict, keys are IDs and values are sequences.
        model: Preloaded ESM model (optional).
        model_type (str): 'esmc_300M', 'esmc_600M', or 'esm3_open'.
        model_path (str): Local path to checkpoint (optional).
        window_size (int): Max residues per window.

    Returns:
        float: Average fitness for single sequence input.
        pd.DataFrame: Columns ['id','sequence','fitness'] for dict input.
    """
    if model is None:
        model = load_model(model_type, model_path)

    # If input is dict, process all and return DataFrame
    if isinstance(sequence, dict):
        records = []
        for seq_id, seq in tqdm(sequence.items(), desc="Processing sequences", unit="seq"):
            fitness = _compute_sequence_score(seq, model, window_size)
            records.append({"id": seq_id, "sequence": seq, "fitness": fitness})
        return pd.DataFrame(records)

    # Single sequence
    if not isinstance(sequence, str):
        raise ValueError("Input must be a sequence string or a dict of sequences")
    return _compute_sequence_score(sequence, model, window_size)
