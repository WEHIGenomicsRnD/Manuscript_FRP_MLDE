"""Unit tests for ranking-based evaluation utilities.

Tests top-k enrichment, NDCG, and evaluate_ranking functions
used for assessing model selection quality in Bayesian optimisation.
"""

import numpy as np
import pytest

from scripts.utils.interpret_model_utils import (
    evaluate_ranking,
    ndcg_score,
    top_k_enrichment,
)


class TestTopKEnrichment:
    """Tests for top_k_enrichment function."""

    def test_perfect_ranking(self):
        """Perfect predictions should give maximum enrichment."""
        y_true = np.arange(20, dtype=float)
        y_pred = y_true.copy()
        result = top_k_enrichment(y_true, y_pred, k_fraction=0.25)

        assert result["recall"] == 1.0
        assert result["enrichment_factor"] == pytest.approx(1.0 / 0.25)
        assert result["k"] == 5
        assert result["random_baseline"] == 0.25

    def test_inverse_ranking(self):
        """Inverted predictions should give zero enrichment."""
        y_true = np.arange(20, dtype=float)
        y_pred = -y_true  # perfect anti-correlation
        result = top_k_enrichment(y_true, y_pred, k_fraction=0.25)

        assert result["recall"] == 0.0
        assert result["enrichment_factor"] == 0.0

    def test_constant_predictions(self):
        """Constant predictions give enrichment at random baseline."""
        y_true = np.arange(20, dtype=float)
        y_pred = np.ones(20)
        result = top_k_enrichment(y_true, y_pred, k_fraction=0.25)

        # With ties in predictions, argsort is deterministic but arbitrary
        # Enrichment should be between 0 and max
        assert 0.0 <= result["recall"] <= 1.0
        assert 0.0 <= result["enrichment_factor"] <= 1.0 / 0.25

    def test_k_fraction_10_percent(self):
        """Top-10% enrichment with 10 samples."""
        y_true = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
        y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
        result = top_k_enrichment(y_true, y_pred, k_fraction=0.10)

        assert result["k"] == 1
        assert result["recall"] == 1.0  # top-1 correctly identified

    def test_k_fraction_50_percent(self):
        """Top-50% with perfect ranking."""
        y_true = np.arange(10, dtype=float)
        y_pred = y_true.copy()
        result = top_k_enrichment(y_true, y_pred, k_fraction=0.50)

        assert result["k"] == 5
        assert result["recall"] == 1.0
        assert result["enrichment_factor"] == pytest.approx(2.0)

    def test_minimum_k_is_one(self):
        """k should be at least 1 even for very small fractions."""
        y_true = np.arange(5, dtype=float)
        y_pred = y_true.copy()
        result = top_k_enrichment(y_true, y_pred, k_fraction=0.01)

        assert result["k"] == 1

    def test_partial_overlap(self):
        """Predictions that partially identify top variants."""
        y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
        # Pred ranks: indices 6,7 are high in true; pred puts 5,7 as top
        y_pred = np.array([1, 2, 3, 4, 5, 8, 4, 7], dtype=float)
        result = top_k_enrichment(y_true, y_pred, k_fraction=0.25)

        # Top-25% of 8 = top 2. True top-2: indices 6,7. Pred top-2: indices 5,7
        assert result["k"] == 2
        assert result["recall"] == 0.5  # 1 of 2 found


class TestNDCGScore:
    """Tests for ndcg_score function."""

    def test_perfect_ranking(self):
        """Perfect ranking should give NDCG = 1.0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = y_true.copy()
        assert ndcg_score(y_true, y_pred) == pytest.approx(1.0)

    def test_inverse_ranking(self):
        """Reversed ranking should give NDCG < 1.0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = -y_true
        score = ndcg_score(y_true, y_pred)
        assert score < 1.0
        assert score > 0.0  # still > 0 because relevance is non-negative

    def test_constant_true_values(self):
        """All equal true values should give NDCG = 0.0 (zero relevance)."""
        y_true = np.ones(10)
        y_pred = np.arange(10, dtype=float)
        assert ndcg_score(y_true, y_pred) == pytest.approx(0.0)

    def test_ndcg_range(self):
        """NDCG should always be in [0, 1]."""
        rng = np.random.default_rng(42)
        for _ in range(20):
            y_true = rng.standard_normal(50)
            y_pred = rng.standard_normal(50)
            score = ndcg_score(y_true, y_pred)
            assert 0.0 <= score <= 1.0 + 1e-10

    def test_negative_values_handled(self):
        """Negative true values should be shifted to non-negative."""
        y_true = np.array([-5, -3, -1, 1, 3])
        y_pred = y_true.copy()
        score = ndcg_score(y_true, y_pred)
        assert score == pytest.approx(1.0)

    def test_two_elements(self):
        """Minimal case with 2 elements."""
        y_true = np.array([0.0, 1.0])
        y_pred = np.array([0.0, 1.0])
        assert ndcg_score(y_true, y_pred) == pytest.approx(1.0)

        # Swapped
        y_pred_swap = np.array([1.0, 0.0])
        score = ndcg_score(y_true, y_pred_swap)
        assert score < 1.0


class TestEvaluateRanking:
    """Tests for evaluate_ranking comprehensive function."""

    def test_returns_all_keys(self):
        """Should return all expected metric keys."""
        y_true = np.arange(20, dtype=float)
        y_pred = y_true + np.random.default_rng(42).standard_normal(20) * 0.1
        result = evaluate_ranking(y_true, y_pred)

        assert "spearman_r" in result
        assert "spearman_p" in result
        assert "kendall_tau" in result
        assert "kendall_p" in result
        assert "ndcg" in result
        assert "enrichment" in result

    def test_default_k_fractions(self):
        """Default k_fractions should be [0.10, 0.25, 0.33]."""
        y_true = np.arange(20, dtype=float)
        y_pred = y_true.copy()
        result = evaluate_ranking(y_true, y_pred)

        assert 0.10 in result["enrichment"]
        assert 0.25 in result["enrichment"]
        assert 0.33 in result["enrichment"]

    def test_custom_k_fractions(self):
        """Custom k_fractions should be respected."""
        y_true = np.arange(20, dtype=float)
        y_pred = y_true.copy()
        result = evaluate_ranking(y_true, y_pred, k_fractions=[0.05, 0.50])

        assert 0.05 in result["enrichment"]
        assert 0.50 in result["enrichment"]
        assert 0.25 not in result["enrichment"]

    def test_perfect_correlation(self):
        """Perfect predictions should give Spearman/Kendall = 1.0."""
        y_true = np.arange(20, dtype=float)
        y_pred = y_true.copy()
        result = evaluate_ranking(y_true, y_pred)

        assert result["spearman_r"] == pytest.approx(1.0)
        assert result["kendall_tau"] == pytest.approx(1.0)
        assert result["ndcg"] == pytest.approx(1.0)

    def test_random_predictions(self):
        """Random predictions should give metrics near zero (not exactly)."""
        rng = np.random.default_rng(123)
        y_true = rng.standard_normal(100)
        y_pred = rng.standard_normal(100)  # independent
        result = evaluate_ranking(y_true, y_pred)

        # With 100 samples, random Spearman should be close to 0
        assert abs(result["spearman_r"]) < 0.3
        assert abs(result["kendall_tau"]) < 0.3

    def test_enrichment_structure(self):
        """Each enrichment entry should have expected keys."""
        y_true = np.arange(20, dtype=float)
        y_pred = y_true.copy()
        result = evaluate_ranking(y_true, y_pred)

        for frac, enrich in result["enrichment"].items():
            assert "recall" in enrich
            assert "enrichment_factor" in enrich
            assert "k" in enrich
            assert "random_baseline" in enrich
