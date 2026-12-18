"""Unit tests for statistical utilities module.

Tests multiple testing corrections, normality tests, outlier detection,
and prediction intervals for linear regression.

Author: Generated for Manuscript FRP MLDE Project
Date: 2026-02-09
"""

import numpy as np
import pytest
from scipy import stats

from scripts.utils.statistical_utils import (
    apply_benjamini_hochberg,
    apply_bonferroni_correction,
    apply_holm,
    calculate_correlation_metrics,
    calculate_prediction_interval,
    correlation_with_diagnostics,
    detect_outliers_zscore,
    test_normality as check_normality,
)


class TestBonferroniCorrection:
    """Tests for Bonferroni multiple testing correction."""

    def test_bonferroni_basic(self):
        """Test Bonferroni correction with known p-values."""
        p_values = [0.01, 0.02, 0.03]
        result = apply_bonferroni_correction(p_values, alpha=0.05)

        assert result["adjusted_alpha"] == pytest.approx(0.05 / 3, abs=1e-6)
        assert result["n_comparisons"] == 3
        assert result["significant"][0] is True  # 0.01 < 0.0167
        assert result["significant"][1] is False  # 0.02 > 0.0167
        assert result["significant"][2] is False  # 0.03 > 0.0167

    def test_bonferroni_single_comparison(self):
        """Test Bonferroni with single comparison (no correction needed)."""
        p_values = [0.03]
        result = apply_bonferroni_correction(p_values, alpha=0.05)

        assert result["adjusted_alpha"] == 0.05
        assert result["significant"][0] is True

    def test_bonferroni_empty_raises(self):
        """Test that empty p-values list raises error."""
        with pytest.raises(ValueError, match="cannot be empty"):
            apply_bonferroni_correction([], alpha=0.05)

    def test_bonferroni_invalid_alpha_raises(self):
        """Test that invalid alpha raises a helpful error."""
        with pytest.raises(ValueError, match="alpha"):
            apply_bonferroni_correction([0.01, 0.02], alpha=1.0)

    def test_bonferroni_invalid_p_value_raises(self):
        """Test that out-of-range p-values raise error."""
        with pytest.raises(ValueError, match="between 0 and 1"):
            apply_bonferroni_correction([0.01, 1.2], alpha=0.05)


class TestBenjaminiHochberg:
    """Tests for Benjamini-Hochberg FDR correction."""

    def test_bh_basic(self):
        """Test BH correction with known p-values."""
        p_values = [0.01, 0.04, 0.03, 0.05]
        result = apply_benjamini_hochberg(p_values, alpha=0.05)

        # BH should reject more hypotheses than Bonferroni
        assert result["n_comparisons"] == 4
        # At least the first p-value should be significant
        assert result["significant"][0] is True

    def test_bh_all_significant(self):
        """Test BH when all p-values are significant."""
        p_values = [0.001, 0.002, 0.003]
        result = apply_benjamini_hochberg(p_values, alpha=0.05)

        assert all(result["significant"])

    def test_bh_none_significant(self):
        """Test BH when no p-values are significant."""
        p_values = [0.1, 0.2, 0.3]
        result = apply_benjamini_hochberg(p_values, alpha=0.05)

        assert not any(result["significant"])

    def test_bh_adjusted_pvalues(self):
        """Test that adjusted p-values are all <= 1.0."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]
        result = apply_benjamini_hochberg(p_values, alpha=0.05)

        assert all(p <= 1.0 for p in result["adjusted_p_values"])

    def test_bh_invalid_alpha_raises(self):
        """Test that invalid FDR alpha raises error."""
        with pytest.raises(ValueError, match="alpha"):
            apply_benjamini_hochberg([0.01, 0.02], alpha=0.0)


class TestHolm:
    """Tests for Holm step-down family-wise error-rate correction."""

    def test_holm_known_values(self):
        """Adjusted p-values follow (n - i) * p, made monotone and capped at 1."""
        result = apply_holm([0.001, 0.01, 0.02, 0.04], alpha=0.05)

        # 4*0.001, 3*0.01, 2*0.02, 1*0.04 -> the last two tie at 0.04 after the running max
        assert result["adjusted_p_values"] == pytest.approx([0.004, 0.03, 0.04, 0.04])
        assert result["n_comparisons"] == 4

    def test_holm_order_independent(self):
        """The adjustment follows each p-value, not its position in the list."""
        ordered = apply_holm([0.001, 0.01, 0.02, 0.04])["adjusted_p_values"]
        shuffled = apply_holm([0.02, 0.04, 0.001, 0.01])["adjusted_p_values"]

        assert shuffled == pytest.approx([ordered[2], ordered[3], ordered[0], ordered[1]])

    def test_holm_is_conservative_against_bh(self):
        """Holm controls FWER, so it never reports a smaller q than BH."""
        p_values = [0.001, 0.01, 0.02, 0.04, 0.3]
        holm = apply_holm(p_values)["adjusted_p_values"]
        bh = apply_benjamini_hochberg(p_values)["adjusted_p_values"]

        assert all(h >= b - 1e-12 for h, b in zip(holm, bh))

    def test_holm_capped_at_one(self):
        """Large p-values saturate at 1.0 rather than exceeding it."""
        result = apply_holm([0.5, 0.6, 0.7], alpha=0.05)

        assert all(p <= 1.0 for p in result["adjusted_p_values"])
        assert not any(result["significant"])

    def test_holm_invalid_alpha_raises(self):
        """Test that invalid alpha raises error."""
        with pytest.raises(ValueError, match="alpha"):
            apply_holm([0.01, 0.02], alpha=0.0)


class TestNormalityTest:
    """Tests for normality testing functions."""

    def test_shapiro_normal_data(self):
        """Test Shapiro-Wilk with normal data."""
        np.random.seed(42)
        data = np.random.randn(100)
        result = check_normality(data, test="shapiro")

        assert "statistic" in result
        assert "p_value" in result
        assert "is_normal" in result
        # Normal data should generally pass normality test
        assert result["is_normal"] is True

    def test_shapiro_nonnormal_data(self):
        """Test Shapiro-Wilk with non-normal data (uniform)."""
        np.random.seed(42)
        data = np.random.uniform(0, 1, 100)
        result = check_normality(data, test="shapiro")

        # Uniform data should fail normality test
        assert result["p_value"] < 0.05

    def test_anderson_normal_data(self):
        """Test Anderson-Darling with normal data."""
        np.random.seed(42)
        data = np.random.randn(100)
        result = check_normality(data, test="anderson")

        assert "statistic" in result
        assert result["p_value"] is not None
        assert "is_normal" in result

    def test_too_few_values_raises(self):
        """Test that too-few values raise a clear error."""
        data = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="at least 3 observations"):
            check_normality(data, test="shapiro")

    def test_invalid_test_raises(self):
        """Test that invalid test name raises error."""
        data = np.random.randn(50)
        with pytest.raises(ValueError, match="Unknown test"):
            check_normality(data, test="invalid")

    def test_nan_raises(self):
        """Test that NaN values raise error."""
        data = np.array([1, 2, np.nan, 4])
        with pytest.raises(ValueError, match="NaN or infinite"):
            check_normality(data, test="shapiro")


class TestOutlierDetection:
    """Tests for z-score outlier detection."""

    def test_outlier_detection_known_outliers(self):
        """Test z-score outlier detection with known outliers."""
        np.random.seed(42)
        # Data with mean=0, std=1, and outliers at ±5
        data = np.concatenate([np.random.randn(100), [5.0, -5.0]])
        result = detect_outliers_zscore(data, threshold=3.0)

        # Should detect at least the two extreme outliers
        assert result["n_outliers"] >= 2
        assert len(result["outlier_indices"]) >= 2

    def test_outlier_no_outliers(self):
        """Test with data that has no outliers."""
        np.random.seed(42)
        data = np.random.randn(100)
        result = detect_outliers_zscore(data, threshold=3.0)

        # Very few outliers expected for normal data
        assert result["n_outliers"] < 5  # ~0.3% expected

    def test_outlier_empty_data(self):
        """Test with empty data."""
        data = np.array([])
        result = detect_outliers_zscore(data, threshold=3.0)

        assert result["n_outliers"] == 0
        assert len(result["outlier_indices"]) == 0

    def test_outlier_zero_variance(self):
        """Test with constant data (zero variance)."""
        data = np.ones(50)
        result = detect_outliers_zscore(data, threshold=3.0)

        # No outliers possible with zero variance
        assert result["n_outliers"] == 0
        assert np.all(result["z_scores"] == 0)

    def test_outlier_nan_raises(self):
        """Test that NaN values raise error."""
        data = np.array([1, 2, np.nan, 4])
        with pytest.raises(ValueError, match="NaN or infinite"):
            detect_outliers_zscore(data, threshold=3.0)

    def test_outlier_invalid_threshold_raises(self):
        """Test that non-positive thresholds are rejected."""
        data = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="threshold"):
            detect_outliers_zscore(data, threshold=0.0)


class TestPredictionInterval:
    """Tests for prediction interval calculation."""

    def test_prediction_interval_perfect_fit(self):
        """Test prediction interval with perfect linear fit."""
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = 2 * x + 1  # y = 2x + 1 (perfect fit)
        x_pred = np.array([3.0])

        y_lower, y_upper = calculate_prediction_interval(x, y, x_pred)

        # With perfect fit, expected value is exactly 2*3+1=7
        # But interval should still be non-zero due to uncertainty
        expected_y = 7.0
        assert y_lower[0] < expected_y < y_upper[0]
        assert y_upper[0] - y_lower[0] > 0

    def test_prediction_interval_noisy_data(self):
        """Test prediction interval with noisy data."""
        np.random.seed(42)
        x = np.linspace(0, 10, 50)
        y = 2 * x + 1 + np.random.randn(50) * 2  # y = 2x + 1 + noise

        x_pred = np.linspace(0, 10, 20)
        y_lower, y_upper = calculate_prediction_interval(x, y, x_pred)

        # Check that intervals are wider than zero
        assert np.all(y_upper > y_lower)
        # Check that intervals contain most predictions
        y_pred_expected = 2 * x_pred + 1
        assert np.all(y_lower < y_pred_expected)
        assert np.all(y_upper > y_pred_expected)

    def test_prediction_interval_extrapolation_wider(self):
        """Test that extrapolation has wider intervals than interpolation."""
        np.random.seed(42)
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = 2 * x + 1 + np.random.randn(5) * 0.5

        # Interpolation (within range)
        x_interp = np.array([3.0])
        y_lower_interp, y_upper_interp = calculate_prediction_interval(
            x, y, x_interp, confidence=0.95
        )

        # Extrapolation (outside range)
        x_extrap = np.array([10.0])
        y_lower_extrap, y_upper_extrap = calculate_prediction_interval(
            x, y, x_extrap, confidence=0.95
        )

        # Extrapolation interval should be wider
        width_interp = y_upper_interp[0] - y_lower_interp[0]
        width_extrap = y_upper_extrap[0] - y_lower_extrap[0]
        assert width_extrap > width_interp

    def test_prediction_interval_insufficient_data(self):
        """Test that insufficient data raises error."""
        x = np.array([1.0, 2.0])
        y = np.array([2.0, 4.0])
        x_pred = np.array([3.0])

        with pytest.raises(ValueError, match="at least 3 observations"):
            calculate_prediction_interval(x, y, x_pred)

    def test_prediction_interval_mismatched_length(self):
        """Test that mismatched x and y lengths raise error."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.0, 4.0])
        x_pred = np.array([3.0])

        with pytest.raises(ValueError, match="same length"):
            calculate_prediction_interval(x, y, x_pred)

    def test_prediction_interval_scalar_prediction_supported(self):
        """Test that scalar x_pred is accepted and returned as a length-1 array."""
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([3.0, 5.0, 7.0, 9.0])

        y_lower, y_upper = calculate_prediction_interval(x, y, 2.5)

        assert y_lower.shape == (1,)
        assert y_upper.shape == (1,)

    def test_prediction_interval_invalid_confidence_raises(self):
        """Test that invalid confidence levels are rejected."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.0, 4.0, 6.0])

        with pytest.raises(ValueError, match="confidence"):
            calculate_prediction_interval(x, y, np.array([2.0]), confidence=1.0)

    def test_prediction_interval_zero_variance_x_raises(self):
        """Test that constant predictor values are rejected."""
        x = np.array([1.0, 1.0, 1.0, 1.0])
        y = np.array([2.0, 2.5, 3.0, 3.5])

        with pytest.raises(ValueError, match="distinct values"):
            calculate_prediction_interval(x, y, np.array([1.0]))


class TestCorrelationMetrics:
    """Tests for the decoupled correlation metrics helper."""

    def test_correlation_metrics_match_scipy(self):
        """Test that package-owned metrics match SciPy correlations."""
        np.random.seed(42)
        y_true = np.random.randn(25)
        y_pred = y_true + np.random.randn(25) * 0.25

        result = calculate_correlation_metrics(y_true, y_pred)
        pearson_r, pearson_p = stats.pearsonr(y_true, y_pred)
        spearman_r, spearman_p = stats.spearmanr(y_true, y_pred)

        assert result["pearson_r"] == pytest.approx(pearson_r)
        assert result["pearson_p"] == pytest.approx(pearson_p)
        assert result["spearman_r"] == pytest.approx(spearman_r)
        assert result["spearman_p"] == pytest.approx(spearman_p)

    def test_correlation_metrics_mismatched_length_raises(self):
        """Test that mismatched arrays are rejected."""
        with pytest.raises(ValueError, match="same length"):
            calculate_correlation_metrics(np.array([1.0, 2.0]), np.array([1.0]))


class TestCorrelationWithDiagnostics:
    """Tests for comprehensive correlation diagnostics."""

    def test_correlation_positive(self):
        """Test positive correlation detection."""
        np.random.seed(42)
        x = np.random.randn(50)
        y = 2 * x + np.random.randn(50) * 0.5  # Strong positive correlation

        result = correlation_with_diagnostics(x, y)

        assert result["n"] == 50
        assert result["pearson_r"] > 0.5  # Strong positive
        assert result["spearman_r"] > 0.5
        assert result["pearson_p"] < 0.05  # Significant

    def test_correlation_negative(self):
        """Test negative correlation detection."""
        np.random.seed(42)
        x = np.random.randn(50)
        y = -2 * x + np.random.randn(50) * 0.5  # Strong negative correlation

        result = correlation_with_diagnostics(x, y)

        assert result["pearson_r"] < -0.5  # Strong negative
        assert result["spearman_r"] < -0.5

    def test_correlation_no_correlation(self):
        """Test with uncorrelated data."""
        np.random.seed(42)
        x = np.random.randn(50)
        y = np.random.randn(50)  # Independent

        result = correlation_with_diagnostics(x, y)

        # Correlation should be near zero
        assert abs(result["pearson_r"]) < 0.3
        # p-value should be high
        assert result["pearson_p"] > 0.05

    def test_correlation_handles_nan(self):
        """Test that NaN values are handled correctly."""
        np.random.seed(42)
        x = np.concatenate([np.random.randn(45), [np.nan] * 5])
        y = np.random.randn(50)

        result = correlation_with_diagnostics(x, y)

        # Should use only 45 valid observations
        assert result["n"] == 45

    def test_correlation_reports_dropped_values(self):
        """Test that pairwise-dropped observations are reported."""
        x = np.array([1.0, 2.0, np.nan, 4.0])
        y = np.array([1.0, 2.0, 3.0, 4.0])

        result = correlation_with_diagnostics(x, y)

        assert result["n"] == 3
        assert result["n_dropped"] == 1

    def test_correlation_insufficient_data_raises(self):
        """Test that insufficient data raises error."""
        x = np.array([1.0, 2.0])
        y = np.array([2.0, 4.0])

        with pytest.raises(ValueError, match="at least 3 valid observations"):
            correlation_with_diagnostics(x, y)

    def test_correlation_normality_checks(self):
        """Test that normality checks are performed."""
        np.random.seed(42)
        x = np.random.randn(100)
        y = np.random.randn(100)

        result = correlation_with_diagnostics(x, y)

        assert "normality_x" in result
        assert "normality_y" in result
        assert isinstance(result["normality_x"], bool)
        assert isinstance(result["normality_y"], bool)

    def test_correlation_perfect_correlation(self):
        """Test that perfect correlation is preserved through diagnostics."""
        x = np.arange(1.0, 11.0)
        y = 3 * x

        result = correlation_with_diagnostics(x, y)

        assert result["pearson_r"] == pytest.approx(1.0)
        assert result["spearman_r"] == pytest.approx(1.0)

    def test_correlation_outlier_detection(self):
        """Test that outlier detection is performed."""
        np.random.seed(42)
        x = np.concatenate([np.random.randn(100), [10.0]])  # One outlier
        y = np.random.randn(101)

        result = correlation_with_diagnostics(x, y)

        assert "n_outliers_x" in result
        assert "n_outliers_y" in result
        assert result["n_outliers_x"] >= 1  # Should detect the outlier

    def test_correlation_invalid_threshold_raises(self):
        """Test that invalid outlier thresholds are rejected."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 3.0])

        with pytest.raises(ValueError, match="outlier_threshold"):
            correlation_with_diagnostics(x, y, outlier_threshold=0.0)
