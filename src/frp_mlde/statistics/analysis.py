"""Statistical testing and diagnostics helpers.

This module is the canonical home for reusable statistical utilities in the
repository. It intentionally avoids depending on notebook-specific modeling
helpers so the statistics layer remains self-contained and predictable.
"""

from __future__ import annotations

from typing import Literal, TypedDict

import numpy as np
from scipy import stats


class BonferroniCorrectionResult(TypedDict):
    """Return type for Bonferroni multiple-testing correction."""

    adjusted_alpha: float
    significant: list[bool]
    n_comparisons: int


class BenjaminiHochbergResult(TypedDict):
    """Return type for Benjamini-Hochberg correction."""

    adjusted_p_values: list[float]
    significant: list[bool]
    n_comparisons: int


class HolmResult(TypedDict):
    """Return type for Holm step-down correction."""

    adjusted_p_values: list[float]
    significant: list[bool]
    n_comparisons: int


class NormalityTestResult(TypedDict):
    """Return type for normality testing."""

    statistic: float
    p_value: float | None
    is_normal: bool


class OutlierDetectionResult(TypedDict):
    """Return type for z-score outlier detection."""

    outlier_indices: np.ndarray
    z_scores: np.ndarray
    n_outliers: int


class CorrelationMetricsResult(TypedDict):
    """Return type for pairwise regression and rank metrics."""

    r2: float
    rmse: float
    mae: float
    pearson_r: float
    pearson_p: float
    spearman_r: float
    spearman_p: float


class CorrelationDiagnosticsResult(TypedDict):
    """Return type for correlation diagnostics."""

    n: int
    n_dropped: int
    pearson_r: float
    pearson_p: float
    spearman_r: float
    spearman_p: float
    normality_x: bool
    normality_y: bool
    n_outliers_x: int
    n_outliers_y: int


NormalityTestName = Literal["shapiro", "anderson"]


def _as_1d_float_array(data: np.ndarray, name: str) -> np.ndarray:
    """Coerce input data to a one-dimensional float array."""
    array = np.asarray(data, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    return array


def _validate_fraction(value: float, name: str) -> None:
    """Validate a probability-like value constrained to (0, 1)."""
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not 0 < value < 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _validate_positive(value: float, name: str) -> None:
    """Validate a finite positive scalar."""
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")


def _validate_finite(array: np.ndarray, name: str) -> None:
    """Reject arrays containing NaN or infinite values."""
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")


def _validate_p_values(p_values: list[float]) -> np.ndarray:
    """Validate and coerce p-values for multiple-testing procedures."""
    if not p_values:
        raise ValueError("p_values list cannot be empty")

    values = _as_1d_float_array(np.asarray(p_values, dtype=float), "p_values")
    _validate_finite(values, "p_values")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must be between 0 and 1")
    return values


def apply_bonferroni_correction(
    p_values: list[float], alpha: float = 0.05
) -> BonferroniCorrectionResult:
    """Apply Bonferroni family-wise error-rate correction."""
    _validate_fraction(alpha, "alpha")
    values = _validate_p_values(p_values)

    n_comparisons = int(len(values))
    adjusted_alpha = alpha / n_comparisons
    significant = (values < adjusted_alpha).tolist()

    return {
        "adjusted_alpha": adjusted_alpha,
        "significant": significant,
        "n_comparisons": n_comparisons,
    }


def apply_benjamini_hochberg(
    p_values: list[float], alpha: float = 0.05
) -> BenjaminiHochbergResult:
    """Apply Benjamini-Hochberg false-discovery-rate correction."""
    _validate_fraction(alpha, "alpha")
    values = _validate_p_values(p_values)

    n_comparisons = int(len(values))
    sorted_indices = np.argsort(values)
    sorted_p = values[sorted_indices]

    bh_critical = (
        np.arange(1, n_comparisons + 1, dtype=float) / n_comparisons * alpha
    )
    significant_sorted = sorted_p <= bh_critical
    if np.any(significant_sorted):
        max_significant_idx = int(np.where(significant_sorted)[0][-1])
        significant_sorted[: max_significant_idx + 1] = True
    else:
        significant_sorted = np.zeros(n_comparisons, dtype=bool)

    significant = np.empty(n_comparisons, dtype=bool)
    significant[sorted_indices] = significant_sorted

    adjusted_sorted = np.minimum.accumulate(
        (
            sorted_p
            / np.arange(1, n_comparisons + 1, dtype=float)
            * n_comparisons
        )[::-1]
    )[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    adjusted_original = np.empty(n_comparisons, dtype=float)
    adjusted_original[sorted_indices] = adjusted_sorted

    return {
        "adjusted_p_values": adjusted_original.tolist(),
        "significant": significant.tolist(),
        "n_comparisons": n_comparisons,
    }


def apply_holm(p_values: list[float], alpha: float = 0.05) -> HolmResult:
    """Apply Holm step-down family-wise error-rate correction.

    Controls the probability of *any* false rejection, where
    :func:`apply_benjamini_hochberg` controls the expected proportion of them. Holm is
    the convention when a set of methods is compared against one control method over
    multiple datasets (Demsar 2006, JMLR; Garcia & Herrera 2008, JMLR), so it is the
    correction used for the benchmark notebooks' post-hoc Wilcoxon tests.

    The adjusted p-value of the i-th smallest of ``n`` p-values is ``(n - i) * p``,
    made monotone by a running maximum and capped at 1.
    """
    _validate_fraction(alpha, "alpha")
    values = _validate_p_values(p_values)

    n_comparisons = int(len(values))
    sorted_indices = np.argsort(values)
    sorted_p = values[sorted_indices]

    multipliers = np.arange(n_comparisons, 0, -1, dtype=float)
    adjusted_sorted = np.minimum(
        np.maximum.accumulate(multipliers * sorted_p), 1.0
    )

    adjusted_original = np.empty(n_comparisons, dtype=float)
    adjusted_original[sorted_indices] = adjusted_sorted

    return {
        "adjusted_p_values": adjusted_original.tolist(),
        "significant": (adjusted_original < alpha).tolist(),
        "n_comparisons": n_comparisons,
    }


def test_normality(
    data: np.ndarray, test: NormalityTestName = "shapiro"
) -> NormalityTestResult:
    """Test whether a one-dimensional sample is approximately normal."""
    values = _as_1d_float_array(data, "data")
    _validate_finite(values, "data")

    if len(values) < 3:
        raise ValueError("data must contain at least 3 observations")

    if test == "shapiro":
        statistic, p_value = stats.shapiro(values)
        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "is_normal": bool(p_value > 0.05),
        }

    if test == "anderson":
        result = stats.anderson(values, dist="norm", method="interpolate")
        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "is_normal": bool(result.pvalue > 0.05),
        }

    raise ValueError("Unknown test: use 'shapiro' or 'anderson'.")


def detect_outliers_zscore(
    data: np.ndarray, threshold: float = 3.0
) -> OutlierDetectionResult:
    """Detect outliers using an absolute z-score threshold."""
    _validate_positive(threshold, "threshold")
    values = _as_1d_float_array(data, "data")
    _validate_finite(values, "data")

    if len(values) == 0:
        return {
            "outlier_indices": np.array([], dtype=int),
            "z_scores": np.array([], dtype=float),
            "n_outliers": 0,
        }

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))

    if std == 0:
        return {
            "outlier_indices": np.array([], dtype=int),
            "z_scores": np.zeros_like(values, dtype=float),
            "n_outliers": 0,
        }

    z_scores = (values - mean) / std
    outlier_mask = np.abs(z_scores) > threshold
    outlier_indices = np.where(outlier_mask)[0]

    return {
        "outlier_indices": outlier_indices,
        "z_scores": z_scores,
        "n_outliers": int(np.sum(outlier_mask)),
    }


def calculate_prediction_interval(
    x: np.ndarray,
    y: np.ndarray,
    x_pred: np.ndarray,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate linear-regression prediction intervals for new observations."""
    _validate_fraction(confidence, "confidence")
    x_values = _as_1d_float_array(x, "x")
    y_values = _as_1d_float_array(y, "y")
    x_pred_values = np.atleast_1d(np.asarray(x_pred, dtype=float))

    if len(x_values) != len(y_values):
        raise ValueError("x and y must have same length")
    if len(x_values) < 3:
        raise ValueError("Need at least 3 observations for prediction interval")

    _validate_finite(x_values, "x")
    _validate_finite(y_values, "y")
    _validate_finite(x_pred_values, "x_pred")

    x_mean = float(np.mean(x_values))
    sxx = float(np.sum((x_values - x_mean) ** 2))
    if sxx == 0:
        raise ValueError("x must contain at least two distinct values")

    slope, intercept = np.polyfit(x_values, y_values, 1)
    y_fit = slope * x_values + intercept
    residuals = y_values - y_fit

    n = len(x_values)
    dof = n - 2
    s = np.sqrt(np.sum(residuals ** 2) / dof)

    y_pred = slope * x_pred_values + intercept
    se_pred = s * np.sqrt(
        1 + 1 / n + (x_pred_values - x_mean) ** 2 / sxx
    )

    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, dof)

    y_lower = y_pred - t_crit * se_pred
    y_upper = y_pred + t_crit * se_pred
    return y_lower, y_upper


def calculate_correlation_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> CorrelationMetricsResult:
    """Compute regression and rank-based association metrics."""
    true_values = _as_1d_float_array(y_true, "y_true")
    pred_values = _as_1d_float_array(y_pred, "y_pred")

    if len(true_values) != len(pred_values):
        raise ValueError("y_true and y_pred must have same length")
    if len(true_values) < 2:
        raise ValueError("Need at least 2 observations for correlation metrics")

    _validate_finite(true_values, "y_true")
    _validate_finite(pred_values, "y_pred")

    residuals = true_values - pred_values
    ss_res = float(np.sum(residuals ** 2))
    centered_true = true_values - float(np.mean(true_values))
    ss_tot = float(np.sum(centered_true ** 2))
    r2 = float("nan") if ss_tot == 0 else float(1 - ss_res / ss_tot)

    pearson_r, pearson_p = stats.pearsonr(true_values, pred_values)
    spearman_r, spearman_p = stats.spearmanr(true_values, pred_values)

    return {
        "r2": r2,
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "mae": float(np.mean(np.abs(residuals))),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
    }


def correlation_with_diagnostics(
    x: np.ndarray,
    y: np.ndarray,
    *,
    normality_test: NormalityTestName = "shapiro",
    outlier_threshold: float = 3.0,
) -> CorrelationDiagnosticsResult:
    """Run pairwise correlation analysis with assumption checks.

    NaN and infinite values are removed pairwise before analysis. The return
    value records both the retained sample count and the number of dropped rows
    so callers can see how much data was excluded.
    """
    _validate_positive(outlier_threshold, "outlier_threshold")
    x_values = _as_1d_float_array(x, "x")
    y_values = _as_1d_float_array(y, "y")

    if len(x_values) != len(y_values):
        raise ValueError("x and y must have same length")

    mask = np.isfinite(x_values) & np.isfinite(y_values)
    x_clean = x_values[mask]
    y_clean = y_values[mask]
    n_dropped = int(len(x_values) - len(x_clean))

    if len(x_clean) < 3:
        raise ValueError("Need at least 3 valid observations for correlation")

    corr_results = calculate_correlation_metrics(y_clean, x_clean)
    norm_x = test_normality(x_clean, test=normality_test)
    norm_y = test_normality(y_clean, test=normality_test)
    outliers_x = detect_outliers_zscore(x_clean, threshold=outlier_threshold)
    outliers_y = detect_outliers_zscore(y_clean, threshold=outlier_threshold)

    return {
        "n": int(len(x_clean)),
        "n_dropped": n_dropped,
        "pearson_r": corr_results["pearson_r"],
        "pearson_p": corr_results["pearson_p"],
        "spearman_r": corr_results["spearman_r"],
        "spearman_p": corr_results["spearman_p"],
        "normality_x": norm_x["is_normal"],
        "normality_y": norm_y["is_normal"],
        "n_outliers_x": outliers_x["n_outliers"],
        "n_outliers_y": outliers_y["n_outliers"],
    }


__all__ = [
    "BenjaminiHochbergResult",
    "BonferroniCorrectionResult",
    "CorrelationDiagnosticsResult",
    "CorrelationMetricsResult",
    "NormalityTestResult",
    "OutlierDetectionResult",
    "apply_benjamini_hochberg",
    "apply_bonferroni_correction",
    "calculate_correlation_metrics",
    "calculate_prediction_interval",
    "correlation_with_diagnostics",
    "detect_outliers_zscore",
    "test_normality",
]