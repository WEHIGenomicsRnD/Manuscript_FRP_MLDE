"""
reverse_translate module

This module provides the `reverse_translate` function to convert an amino acid
sequence into a codon‐optimized DNA sequence for E. coli. It uses Biopython's
CodonTable together with Sharp & Li (1987) relative adaptiveness weights to
either randomly sample codons according to their adaptation (weighted) or
choose the most frequent codon for each amino acid (unweighted).

Functions:
    reverse_translate(seq: str, weighted: bool = True, table_id: int = 11) -> str
        Translate a protein sequence into a DNA sequence.
"""

from Bio.Data import CodonTable
import random

# Sharp & Li (1987) relative adaptiveness values, normalised to 1.0
_SHARP_ECOLI = {
    # Ala
    "GCG":0.23,"GCA":0.15,"GCT":0.77,"GCC":1.00,
    # Arg
    "CGT":0.77,"CGC":1.00,"CGA":0.08,"CGG":0.20,"AGA":0.00,"AGG":0.00,
    # Asn
    "AAT":1.00,"AAC":0.57,
    # Asp
    "GAT":1.00,"GAC":0.44,
    # Cys
    "TGT":1.00,"TGC":0.68,
    # Gln
    "CAA":0.34,"CAG":1.00,
    # Glu
    "GAA":1.00,"GAG":0.39,
    # Gly
    "GGT":1.00,"GGC":0.75,"GGA":0.25,"GGG":0.16,
    # His
    "CAT":1.00,"CAC":0.42,
    # Ile
    "ATT":1.00,"ATC":0.80,"ATA":0.15,
    # Leu
    "TTA":0.14,"TTG":0.13,"CTA":0.08,"CTG":1.00,"CTC":0.32,"CTT":0.46,
    # Lys
    "AAA":1.00,"AAG":0.46,
    # Met (start)
    "ATG":1.00,
    # Phe
    "TTT":1.00,"TTC":0.58,
    # Pro
    "CCT":1.00,"CCC":0.55,"CCA":0.07,"CCG":0.11,
    # Ser
    "TCT":1.00,"TCC":0.70,"TCA":0.23,"TCG":0.15,"AGC":0.28,"AGT":0.24,
    # Thr
    "ACT":1.00,"ACC":0.83,"ACA":0.15,"ACG":0.10,
    # Trp
    "TGG":1.00,
    # Tyr
    "TAT":1.00,"TAC":0.57,
    # Val
    "GTT":1.00,"GTC":0.62,"GTA":0.15,"GTG":0.36
}

def reverse_translate(seq, weighted=True, table_id=11):
    table = CodonTable.unambiguous_dna_by_id[table_id]
    aa2codons = {}
    for codon, aa in table.forward_table.items():
        aa2codons.setdefault(aa, []).append(codon)

    def pick(aa):
        codons = aa2codons[aa]
        if weighted:
            w = [_SHARP_ECOLI.get(c, 0.01) for c in codons]
            return random.choices(codons, w)[0]
        return max(codons, key=lambda c: _SHARP_ECOLI.get(c, 0.0))

    return "".join(pick(a) for a in seq)