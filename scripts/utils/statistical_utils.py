"""Compatibility wrapper for package-owned statistical utilities."""

from pathlib import Path
import sys


_SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if _SRC_ROOT.exists() and str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from frp_mlde.statistics import (
    BenjaminiHochbergResult,
    BonferroniCorrectionResult,
    CorrelationDiagnosticsResult,
    CorrelationMetricsResult,
    HolmResult,
    NormalityTestResult,
    OutlierDetectionResult,
    apply_benjamini_hochberg,
    apply_bonferroni_correction,
    apply_holm,
    calculate_correlation_metrics,
    calculate_prediction_interval,
    correlation_with_diagnostics,
    detect_outliers_zscore,
    test_normality,
)

__all__ = [
    "BenjaminiHochbergResult",
    "BonferroniCorrectionResult",
    "CorrelationDiagnosticsResult",
    "CorrelationMetricsResult",
    "HolmResult",
    "NormalityTestResult",
    "OutlierDetectionResult",
    "apply_benjamini_hochberg",
    "apply_bonferroni_correction",
    "apply_holm",
    "calculate_correlation_metrics",
    "calculate_prediction_interval",
    "correlation_with_diagnostics",
    "detect_outliers_zscore",
    "test_normality",
]
