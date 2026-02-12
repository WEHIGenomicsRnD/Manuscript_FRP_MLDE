"""Statistical utilities for correlation analysis and multiple testing correction.

This module provides functions for:
- Multiple testing correction (Bonferroni, Benjamini-Hochberg)
- Normality testing (Shapiro-Wilk, Anderson-Darling)
- Outlier detection (z-score method)
- Prediction intervals for linear regression
- Comprehensive correlation diagnostics

Author: Generated for Manuscript FRP MLDE Project
Date: 2026-02-09
"""

from typing import Dict, List, Tuple, Union

import numpy as np
from scipy import stats


def apply_bonferroni_correction(
    p_values: List[float], alpha: float = 0.05
) -> Dict[str, Union[float, List[bool], int]]:
    """Apply Bonferroni multiple testing correction.

    The Bonferroni correction controls the family-wise error rate (FWER) by
    dividing the significance threshold by the number of comparisons.

    Parameters
    ----------
    p_values : List[float]
        List of p-values from multiple hypothesis tests.
    alpha : float, optional
        Uncorrected significance threshold (default: 0.05).

    Returns
    -------
    Dict[str, Union[float, List[bool], int]]
        Dictionary containing:
        - 'adjusted_alpha': Bonferroni-corrected significance threshold
        - 'significant': Boolean array indicating which tests pass correction
        - 'n_comparisons': Number of comparisons performed

    Examples
    --------
    >>> p_values = [0.01, 0.02, 0.03]
    >>> result = apply_bonferroni_correction(p_values, alpha=0.05)
    >>> result['adjusted_alpha']
    0.016666666666666666
    >>> result['significant']
    [True, False, False]

    Notes
    -----
    The Bonferroni correction is conservative and may have low power when
    testing many hypotheses. Consider Benjamini-Hochberg for less conservative
    control of false discovery rate.
    """
    if not p_values:
        raise ValueError("p_values list cannot be empty")

    n_comparisons = len(p_values)
    adjusted_alpha = alpha / n_comparisons
    significant = [p < adjusted_alpha for p in p_values]

    return {
        "adjusted_alpha": adjusted_alpha,
        "significant": significant,
        "n_comparisons": n_comparisons,
    }


def apply_benjamini_hochberg(
    p_values: List[float], alpha: float = 0.05
) -> Dict[str, Union[List[float], List[bool], int]]:
    """Apply Benjamini-Hochberg false discovery rate (FDR) correction.

    The BH procedure controls the expected proportion of false discoveries
    among rejected hypotheses. Less conservative than Bonferroni.

    Parameters
    ----------
    p_values : List[float]
        List of p-values from multiple hypothesis tests.
    alpha : float, optional
        FDR threshold (default: 0.05).

    Returns
    -------
    Dict[str, Union[List[float], List[bool], int]]
        Dictionary containing:
        - 'adjusted_p_values': BH-adjusted p-values
        - 'significant': Boolean array indicating which tests are significant
        - 'n_comparisons': Number of comparisons performed

    Examples
    --------
    >>> p_values = [0.01, 0.04, 0.03, 0.05]
    >>> result = apply_benjamini_hochberg(p_values, alpha=0.05)
    >>> result['significant']
    [True, True, True, False]
    """
    if not p_values:
        raise ValueError("p_values list cannot be empty")

    n_comparisons = len(p_values)
    # Sort p-values and track original indices
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    # Calculate BH critical values: (i/m) * alpha
    bh_critical = np.arange(1, n_comparisons + 1) / n_comparisons * alpha

    # Find largest i where p(i) <= (i/m)*alpha
    significant_sorted = sorted_p <= bh_critical
    if np.any(significant_sorted):
        max_significant_idx = np.where(significant_sorted)[0][-1]
        # All hypotheses up to this index are rejected
        significant_sorted[: max_significant_idx + 1] = True
    else:
        significant_sorted = np.zeros(n_comparisons, dtype=bool)

    # Restore original order
    significant = np.empty(n_comparisons, dtype=bool)
    significant[sorted_indices] = significant_sorted

    # Calculate adjusted p-values
    adjusted_p = np.minimum.accumulate(
        (sorted_p / np.arange(1, n_comparisons + 1) * n_comparisons)[::-1]
    )[::-1]
    adjusted_p = np.minimum(adjusted_p, 1.0)  # Cap at 1.0

    # Restore original order for adjusted p-values
    adjusted_p_original = np.empty(n_comparisons)
    adjusted_p_original[sorted_indices] = adjusted_p

    return {
        "adjusted_p_values": adjusted_p_original.tolist(),
        "significant": significant.tolist(),
        "n_comparisons": n_comparisons,
    }


def test_normality(
    data: np.ndarray, test: str = "shapiro"
) -> Dict[str, Union[float, bool]]:
    """Test normality of data distribution.

    Parameters
    ----------
    data : np.ndarray
        1D array of data to test for normality.
    test : str, optional
        Statistical test to use: 'shapiro' (Shapiro-Wilk) or 'anderson'
        (Anderson-Darling). Default: 'shapiro'.

    Returns
    -------
    Dict[str, Union[float, bool]]
        Dictionary containing:
        - 'statistic': Test statistic value
        - 'p_value': p-value (None for Anderson-Darling)
        - 'is_normal': Boolean indicating normality at alpha=0.05

    Raises
    ------
    ValueError
        If data contains NaN/inf values or test name is invalid.

    Examples
    --------
    >>> data = np.random.randn(100)  # Normal data
    >>> result = test_normality(data, test='shapiro')
    >>> result['is_normal']
    True

    Notes
    -----
    Shapiro-Wilk is more powerful for small samples (n<50). Anderson-Darling
    gives more weight to tail deviations and is distribution-free.
    """
    if not np.all(np.isfinite(data)):
        raise ValueError("Data contains NaN or infinite values")

    if test == "shapiro":
        statistic, p_value = stats.shapiro(data)
        is_normal = p_value > 0.05
        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "is_normal": bool(is_normal),
        }
    elif test == "anderson":
        result = stats.anderson(data, dist="norm")
        # Anderson-Darling critical values at 5% significance
        critical_5pct = result.critical_values[2]  # Index 2 = 5% level
        is_normal = result.statistic < critical_5pct
        return {
            "statistic": float(result.statistic),
            "p_value": None,  # Anderson-Darling doesn't return p-value
            "is_normal": bool(is_normal),
        }
    else:
        raise ValueError(f"Unknown test: {test}. Use 'shapiro' or 'anderson'.")


def detect_outliers_zscore(
    data: np.ndarray, threshold: float = 3.0
) -> Dict[str, Union[np.ndarray, int]]:
    """Detect outliers using z-score method.

    An observation is considered an outlier if its z-score exceeds the
    threshold. The z-score measures how many standard deviations a point
    is from the mean.

    Parameters
    ----------
    data : np.ndarray
        1D array of data to check for outliers.
    threshold : float, optional
        Z-score threshold for outlier detection (default: 3.0).
        Common values: 2.5 (99%), 3.0 (99.7%), 3.5 (99.95%).

    Returns
    -------
    Dict[str, Union[np.ndarray, int]]
        Dictionary containing:
        - 'outlier_indices': Indices of outlier observations
        - 'z_scores': Z-scores for all observations
        - 'n_outliers': Number of outliers detected

    Examples
    --------
    >>> data = np.concatenate([np.random.randn(100), [10.0, -10.0]])
    >>> result = detect_outliers_zscore(data, threshold=3.0)
    >>> result['n_outliers']
    2

    Notes
    -----
    This method assumes data is approximately normal. For skewed distributions,
    consider using IQR-based outlier detection or robust z-scores (median
    absolute deviation).
    """
    if not np.all(np.isfinite(data)):
        raise ValueError("Data contains NaN or infinite values")

    if len(data) == 0:
        return {"outlier_indices": np.array([]), "z_scores": np.array([]), "n_outliers": 0}

    mean = np.mean(data)
    std = np.std(data, ddof=1)

    # Handle zero variance case
    if std == 0:
        return {
            "outlier_indices": np.array([]),
            "z_scores": np.zeros_like(data),
            "n_outliers": 0,
        }

    z_scores = (data - mean) / std
    outlier_mask = np.abs(z_scores) > threshold
    outlier_indices = np.where(outlier_mask)[0]

    return {
        "outlier_indices": outlier_indices,
        "z_scores": z_scores,
        "n_outliers": int(np.sum(outlier_mask)),
    }


def calculate_prediction_interval(
    x: np.ndarray, y: np.ndarray, x_pred: np.ndarray, confidence: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate prediction interval for linear regression.

    Prediction intervals estimate where future individual observations will
    fall, accounting for both model uncertainty and intrinsic variability.
    They are wider than confidence intervals for the mean.

    Parameters
    ----------
    x : np.ndarray
        Training data predictor values (1D array).
    y : np.ndarray
        Training data outcome values (1D array).
    x_pred : np.ndarray
        Predictor values for which to calculate prediction intervals.
    confidence : float, optional
        Confidence level (default: 0.95 for 95% interval).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (y_lower, y_upper) - Lower and upper bounds of prediction interval.

    Examples
    --------
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> y = 2 * x + 1 + np.random.randn(5) * 0.1
    >>> x_pred = np.array([3.5])
    >>> y_lower, y_upper = calculate_prediction_interval(x, y, x_pred)

    Notes
    -----
    Formula: y_pred ± t(α/2, n-2) * s * sqrt(1 + 1/n + (x-x_mean)²/Σ(x-x_mean)²)

    where:
    - t(α/2, n-2): Critical value from t-distribution
    - s: Residual standard error
    - n: Number of training observations

    Assumes:
    - Linear relationship between x and y
    - Normally distributed residuals with constant variance
    - Independent observations
    """
    if len(x) != len(y):
        raise ValueError("x and y must have same length")

    if len(x) < 3:
        raise ValueError("Need at least 3 observations for prediction interval")

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x or y contains NaN/infinite values")

    # Fit linear regression
    slope, intercept = np.polyfit(x, y, 1)
    y_fit = slope * x + intercept
    residuals = y - y_fit

    # Calculate residual standard error
    n = len(x)
    dof = n - 2  # Degrees of freedom
    s = np.sqrt(np.sum(residuals**2) / dof)

    # Calculate prediction for new x values
    y_pred = slope * x_pred + intercept

    # Calculate standard error for prediction
    x_mean = np.mean(x)
    sxx = np.sum((x - x_mean) ** 2)

    # Standard error for individual prediction (not mean prediction)
    se_pred = s * np.sqrt(1 + 1 / n + (x_pred - x_mean) ** 2 / sxx)

    # t critical value for two-tailed test
    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, dof)

    # Prediction interval bounds
    y_lower = y_pred - t_crit * se_pred
    y_upper = y_pred + t_crit * se_pred

    return y_lower, y_upper


def correlation_with_diagnostics(
    x: np.ndarray, y: np.ndarray
) -> Dict[str, Union[float, int, bool]]:
    """Comprehensive correlation analysis with diagnostic checks.

    Computes Pearson and Spearman correlations, tests normality assumptions,
    and detects outliers. Wraps existing evaluate_predictions() utility and
    adds diagnostic information.

    Parameters
    ----------
    x : np.ndarray
        First variable (1D array).
    y : np.ndarray
        Second variable (1D array).

    Returns
    -------
    Dict[str, Union[float, int, bool]]
        Dictionary containing:
        - 'n': Number of observations (after removing NaN)
        - 'pearson_r': Pearson correlation coefficient
        - 'pearson_p': p-value for Pearson correlation
        - 'spearman_r': Spearman rank correlation coefficient
        - 'spearman_p': p-value for Spearman correlation
        - 'normality_x': Boolean indicating if x is normally distributed
        - 'normality_y': Boolean indicating if y is normally distributed
        - 'n_outliers_x': Number of outliers in x (z-score > 3)
        - 'n_outliers_y': Number of outliers in y (z-score > 3)

    Examples
    --------
    >>> x = np.random.randn(100)
    >>> y = 2 * x + np.random.randn(100)
    >>> result = correlation_with_diagnostics(x, y)
    >>> result['pearson_r'] > 0.5
    True
    >>> result['normality_x']
    True

    Notes
    -----
    This function provides a comprehensive diagnostic suite for correlation
    analysis. Use it to verify assumptions before interpreting Pearson r.
    """
    # Import here to avoid circular dependency
    from .interpret_model_utils import evaluate_predictions

    # Remove NaN values
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean = x[mask]
    y_clean = y[mask]

    if len(x_clean) < 3:
        raise ValueError("Need at least 3 valid observations for correlation")

    # Calculate correlations using existing utility
    corr_results = evaluate_predictions(y_clean, x_clean)  # (y_true, y_pred)

    # Test normality
    norm_x = test_normality(x_clean, test="shapiro")
    norm_y = test_normality(y_clean, test="shapiro")

    # Detect outliers
    outliers_x = detect_outliers_zscore(x_clean, threshold=3.0)
    outliers_y = detect_outliers_zscore(y_clean, threshold=3.0)

    return {
        "n": len(x_clean),
        "pearson_r": corr_results["pearson_r"],
        "pearson_p": corr_results["pearson_p"],
        "spearman_r": corr_results["spearman_r"],
        "spearman_p": corr_results["spearman_p"],
        "normality_x": norm_x["is_normal"],
        "normality_y": norm_y["is_normal"],
        "n_outliers_x": outliers_x["n_outliers"],
        "n_outliers_y": outliers_y["n_outliers"],
    }
