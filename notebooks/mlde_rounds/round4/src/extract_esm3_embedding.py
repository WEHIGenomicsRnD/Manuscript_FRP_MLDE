#!/usr/bin/env python

import torch
import numpy as np
import pandas as pd
import argparse
import os
from huggingface_hub import login
from esm.pretrained import ESM3_structure_encoder_v0
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, SamplingConfig
from esm.utils.structure.protein_chain import ProteinChain
from esm.utils.constants.models import ESM3_OPEN_SMALL # Using the constant for the small open model

def get_pdb_embedding(pdb_id="7lsc", chain_id="A", device="cpu"):
    """
    Extracts structural embeddings from a PDB ID using ESM3_structure_encoder_v0.
    Fetches structure from RCSB.
    Uses ProteinChain (from esm.utils.structure.protein_chain).
    """
    # Initialize the structure encoder
    print(f"Using device: {device}")
    encoder = ESM3_structure_encoder_v0(device=device)

    # Fetch PDB structure from RCSB
    # Uses ProteinChain
    chain = ProteinChain.from_rcsb(pdb_id, chain_id)
    coords, plddt, residue_index = chain.to_structure_encoder_inputs()

    # Move tensors to the specified device
    coords = coords.to(device)
    plddt = plddt.to(device)
    residue_index = residue_index.to(device)

    # Generate embeddings
    with torch.no_grad():
        hidden_reps, structure_tokens = encoder.encode(coords, residue_index=residue_index)
    return hidden_reps

def get_sequence_embedding(sequence_str: str, device_name: str = "cpu"):
    """
    Generates sequence embeddings for a given amino acid sequence string
    using the ESM3 SDK-style API (ESM3_OPEN_SMALL model).
    
    Args:
        sequence_str: Protein sequence string
        device_name: Device to run model on ("cpu", "cuda", etc.)
        embedding_layer_index: Which layer of the model to extract embeddings from 
                              (default: -1, which corresponds to the last layer)
                              Note: Currently only the final layer embeddings are accessible
    """
    print(f"Using device string for sequence embedding: {device_name}")
    
    actual_torch_device = torch.device(device_name)
    print(f"Converted to torch.device: {actual_torch_device}")

    # Load ESM-3 sequence model and move to device
    client = ESM3.from_pretrained(ESM3_OPEN_SMALL).to(actual_torch_device)

    protein = ESMProtein(sequence=sequence_str)
    protein_tensor = client.encode(protein)

    with torch.no_grad():
        output = client.forward_and_sample(
            protein_tensor, 
            SamplingConfig(return_per_residue_embeddings=True)
        )
    
    return output.per_residue_embedding

def get_mean_sequence_embedding(sequence_str: str, device_name: str = "cpu"):
    """
    Generates mean sequence embedding for a given amino acid sequence by averaging
    across all residue embeddings.
    
    Args:
        sequence_str: Protein sequence string
        device_name: Device to run model on ("cpu", "cuda", etc.)
        
    Returns:
        torch.Tensor: Mean embedding vector of shape (embedding_dim,)
    """
    # Get per-residue embeddings
    per_residue_embedding = get_sequence_embedding(sequence_str, device_name)
    # average over remaining positions
    mean_embedding = per_residue_embedding.mean(dim=0)
    
    return mean_embedding

def get_batch_mean_embeddings(fasta_file: str, device_name: str = "cpu", batch_size: int = 32, output_file: str = "mean_embeddings.csv.gz"):
    """
    Process protein sequences from a FASTA file and return their mean embeddings in a DataFrame.
    
    Args:
        fasta_file: Path to FASTA file containing protein sequences
        device_name: Device to run model on ("cpu", "cuda", etc.)
        batch_size: Number of sequences to process in each mini-batch
        
    Returns:
        pandas.DataFrame: DataFrame where rows are proteins (identified by FASTA header),
                         one column contains the full sequence, and remaining columns
                         contain the mean embedding values
    """
    # Parse FASTA file
    headers = []
    sequences = []
    
    current_header = None
    current_sequence = ""
    
    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_header is not None:
                    headers.append(current_header)
                    sequences.append(current_sequence)
                current_header = line[1:]  # Remove the '>' character
                current_sequence = ""
            else:
                current_sequence += line
                
        # Add the last sequence
        if current_header is not None:
            headers.append(current_header)
            sequences.append(current_sequence)
    
    num_sequences = len(sequences)
    all_embeddings = []
    
    # Process sequences in batches
    for i in range(0, num_sequences, batch_size):
        batch_headers = headers[i:i+batch_size]
        batch_sequences = sequences[i:i+batch_size]
        batch_embeddings = []
        
        print(f"Processing batch {i//batch_size + 1}/{(num_sequences-1)//batch_size + 1} ({len(batch_sequences)} sequences)")
        
        for seq in batch_sequences:
            mean_emb = get_mean_sequence_embedding(seq, device_name)
            batch_embeddings.append(mean_emb.cpu().numpy())
        
        # Create DataFrame for this batch
        for j, (header, seq, emb) in enumerate(zip(batch_headers, batch_sequences, batch_embeddings)):
            embedding_dict = {f"embedding_{k}": v for k, v in enumerate(emb)}
            embedding_dict["header"] = header
            embedding_dict["sequence"] = seq
            all_embeddings.append(embedding_dict)
    
    # Create final DataFrame
    result_df = pd.DataFrame(all_embeddings)
    
    # Reorder columns to have header and sequence first
    cols = result_df.columns.tolist()
    cols = [col for col in cols if col in ["header", "sequence"]] + [col for col in cols if col not in ["header", "sequence"]]
    result_df = result_df[cols]
    
# Write DataFrame to a gzipped CSV at the specified path
    result_df.to_csv(output_file, index=False, compression='gzip')
    # return for CLI feedback
    return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process a FASTA file and write mean embeddings to a gzipped CSV."
    )
    parser.add_argument(
        "--fasta_file",
        type=str,
        required=True,
        help="Path to the input FASTA file"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to the output gzipped CSV file"
    )
    parser.add_argument(
        "--device_name",
        type=str,
        default="cpu",
        help="Torch device (e.g. 'cpu' or 'cuda')"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Number of sequences to process per batch"
    )
    args = parser.parse_args()

    os.environ["HF_TOKEN"] = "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"
    login(token=os.environ["HF_TOKEN"])

    get_batch_mean_embeddings(
        fasta_file=args.fasta_file,
        device_name=args.device_name,
        batch_size=args.batch_size,
        output_file=args.output_file
    )
    # CLI feedback
    print(f"Done! Wrote embeddings to {args.output_file}")
    print(f"DataFrame shape: {df.shape}")