def generate_all_possible_mutants(sequence: str, output_fasta_path: str, AA_list: list = None) -> str:
    """
    Generates all possible single-point mutants for a given protein sequence
    and writes them to a FASTA file. Only one position is mutated at a time.
    
    For a sequence of length N and an amino acid list of length 19 (excluding 
    the wild-type amino acid), this will generate up to N*19 mutants.

    Each mutant is represented as a string in the format:
    "WAA<Position>MAA"
    where:
        - WAA is the one-letter code of the Wild-type Amino Acid.
        - <Position> is the 1-based position of the mutation in the sequence.
        - MAA is the one-letter code of the Mutated Amino Acid.

    Args:
        sequence (str): The wild-type protein sequence.
        output_fasta_path (str): Path where the FASTA file will be saved.
        AA_list (list, optional): List of amino acids to consider for mutation.
                                  Defaults to the 20 standard amino acids if None.

    Returns:
        str: Path to the created FASTA file
    """
    if AA_list is None:
        AA_list = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']

    mutants = []
    for position_index, wild_type_amino_acid in enumerate(sequence):
        for mutated_amino_acid in AA_list:
            if wild_type_amino_acid != mutated_amino_acid:  # Only generate actual mutations
                # Position is 1-based
                mutants.append(f"{wild_type_amino_acid}{position_index + 1}{mutated_amino_acid}")
    
    # Write mutations to a FASTA file
    with open(output_fasta_path, 'w') as f:
        # Write original sequence
        f.write(f">WT\n{sequence}\n")
        
        # Write all mutants
        for mutant_id in mutants:
            # Parse mutation information
            wt_aa = mutant_id[0]
            position = int(mutant_id[1:-1])  # Position is 1-based in the ID
            mut_aa = mutant_id[-1]
            
            # Create mutated sequence (position-1 because sequence is 0-indexed)
            mutated_sequence = sequence[:position-1] + mut_aa + sequence[position:]
            
            # Write to FASTA file
            f.write(f">{mutant_id}\n{mutated_sequence}\n")
    
    print(f"Created FASTA file with 1 wild-type sequence and {len(mutants)} mutants at {output_fasta_path}")