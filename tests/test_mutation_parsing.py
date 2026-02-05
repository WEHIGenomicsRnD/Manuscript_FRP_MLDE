"""
Tests for mutation parsing functions.

Tests parse_mutation_string(), parse_mutation(), parse_multimutant(),
and classify_mutant_type() from interpret_model_utils.
"""

import sys
from pathlib import Path
import pytest

# Add scripts to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "scripts" / "utils"))
sys.path.insert(0, str(project_root / "scripts" / "mms_generation"))

from interpret_model_utils import (
    parse_mutation,
    parse_multimutant,
    classify_mutant_type,
)
from pc_selection_utils import parse_mutation_string


class TestParseMutation:
    """Tests for parse_mutation() function."""

    def test_valid_single_mutation(self):
        """Test parsing valid single mutations."""
        assert parse_mutation("A23F") == ("A", 23, "F")
        assert parse_mutation("G45D") == ("G", 45, "D")
        assert parse_mutation("M1K") == ("M", 1, "K")
        assert parse_mutation("V170W") == ("V", 170, "W")

    def test_valid_mutation_with_stop_codon(self):
        """Test parsing mutations with stop codon notation."""
        assert parse_mutation("A23*") == ("A", 23, "*")

    def test_lowercase_normalized(self):
        """Test that lowercase input is normalized."""
        assert parse_mutation("a23f") == ("A", 23, "F")
        assert parse_mutation("g45d") == ("G", 45, "D")

    def test_invalid_mutations(self):
        """Test that invalid mutations return None."""
        assert parse_mutation("A23") is None  # Missing mutant AA
        assert parse_mutation("23F") is None  # Missing wildtype AA
        assert parse_mutation("A23F_G45D") is None  # Should use parse_multimutant
        assert parse_mutation("ABC") is None  # No position
        assert parse_mutation("") is None  # Empty string

    def test_whitespace_handling(self):
        """Test that whitespace is handled correctly."""
        assert parse_mutation(" A23F ") == ("A", 23, "F")


class TestParseMutationString:
    """Tests for parse_mutation_string() function."""

    def test_valid_position_extraction(self):
        """Test extracting positions from various mutations."""
        assert parse_mutation_string("A23F") == 23
        assert parse_mutation_string("G45D") == 45
        assert parse_mutation_string("M1K") == 1
        assert parse_mutation_string("V170W") == 170

    def test_multi_digit_positions(self):
        """Test positions with multiple digits."""
        assert parse_mutation_string("A100F") == 100
        assert parse_mutation_string("G123D") == 123
        assert parse_mutation_string("V999W") == 999

    def test_invalid_format_raises_error(self):
        """Test that invalid formats raise ValueError."""
        with pytest.raises(ValueError, match="Cannot parse position"):
            parse_mutation_string("WT")

        with pytest.raises(ValueError, match="Cannot parse position"):
            parse_mutation_string("ABC")

        with pytest.raises(ValueError, match="Cannot parse position"):
            parse_mutation_string("")


class TestParseMultimutant:
    """Tests for parse_multimutant() function."""

    def test_valid_double_mutant(self):
        """Test parsing valid double mutations."""
        result = parse_multimutant("A23F_G45D")
        assert result == ["A23F", "G45D"]

    def test_valid_triple_mutant(self):
        """Test parsing valid triple mutations."""
        result = parse_multimutant("A23F_G45D_V70K")
        assert result == ["A23F", "G45D", "V70K"]

    def test_case_insensitive(self):
        """Test that lowercase mutations are normalized."""
        result = parse_multimutant("a23f_g45d")
        assert result == ["A23F", "G45D"]

    def test_no_underscores_returns_none(self):
        """Test that single mutations return None."""
        assert parse_multimutant("A23F") is None

    def test_invalid_components_return_none(self):
        """Test that multimutants with invalid components return None."""
        assert parse_multimutant("A23_G45D") is None  # First component invalid
        assert parse_multimutant("A23F_G45") is None  # Second component invalid

    def test_whitespace_handling(self):
        """Test whitespace handling in multimutants."""
        result = parse_multimutant(" A23F_G45D ")
        assert result == ["A23F", "G45D"]


class TestClassifyMutantType:
    """Tests for classify_mutant_type() function."""

    def test_wildtype_classification(self):
        """Test WT classification."""
        assert classify_mutant_type("WT") == "WT"

    def test_single_mutant_classification(self):
        """Test Single mutant classification."""
        assert classify_mutant_type("A23F") == "Single"
        assert classify_mutant_type("G45D") == "Single"
        assert classify_mutant_type("M1K") == "Single"

    def test_multi_mutant_classification(self):
        """Test Multi mutant classification."""
        assert classify_mutant_type("A23F_G45D") == "Multi"
        assert classify_mutant_type("A23F_G45D_V70K") == "Multi"

    def test_other_classification(self):
        """Test Other classification for unrecognized formats."""
        assert classify_mutant_type("ABC") == "Other"
        assert classify_mutant_type("NOTAMUTATION") == "Other"

    def test_lowercase_raises_error(self):
        """Test that lowercase letters in mutation raise ValueError."""
        with pytest.raises(ValueError, match="lowercase letters"):
            classify_mutant_type("a23f_G45D")  # lowercase in multimutant

        with pytest.raises(ValueError, match="lowercase letters"):
            classify_mutant_type("A23f")  # lowercase mutant AA

    def test_whitespace_handling(self):
        """Test whitespace is handled correctly."""
        assert classify_mutant_type(" WT ") == "WT"
        assert classify_mutant_type(" A23F ") == "Single"


class TestMutationImportValidation:
    """Tests to ensure all mutation functions can be imported."""

    def test_parse_mutation_import(self):
        """Test that parse_mutation can be imported."""
        from interpret_model_utils import parse_mutation
        assert callable(parse_mutation)

    def test_parse_multimutant_import(self):
        """Test that parse_multimutant can be imported."""
        from interpret_model_utils import parse_multimutant
        assert callable(parse_multimutant)

    def test_classify_mutant_type_import(self):
        """Test that classify_mutant_type can be imported."""
        from interpret_model_utils import classify_mutant_type
        assert callable(classify_mutant_type)

    def test_parse_mutation_string_import(self):
        """Test that parse_mutation_string can be imported."""
        from pc_selection_utils import parse_mutation_string
        assert callable(parse_mutation_string)


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_position_mutations(self):
        """Test mutations at position 1."""
        assert parse_mutation("M1K") == ("M", 1, "K")
        assert parse_mutation_string("M1K") == 1

    def test_large_position_numbers(self):
        """Test mutations at very large positions."""
        assert parse_mutation("A999F") == ("A", 999, "F")
        assert parse_mutation_string("A9999F") == 9999

    def test_all_amino_acids(self):
        """Test parsing with all standard amino acids."""
        standard_aa = "ACDEFGHIKLMNPQRSTVWY"
        for aa in standard_aa:
            result = parse_mutation(f"{aa}10{aa}")
            assert result == (aa, 10, aa)
