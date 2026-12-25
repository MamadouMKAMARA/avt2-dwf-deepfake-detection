"""Evaluation metrics and protocol."""

from avt2_dwf.evaluation.evaluator import evaluate, run_evaluation
from avt2_dwf.evaluation.metrics import (
    BootstrapCI,
    accuracy,
    auc,
    auc_eer_ci,
    average_precision,
    bootstrap_ci,
    compute_metrics,
    confusion_matrix,
    eer,
    expected_calibration_error,
)

__all__ = [
    "BootstrapCI",
    "accuracy",
    "auc",
    "auc_eer_ci",
    "average_precision",
    "bootstrap_ci",
    "compute_metrics",
    "confusion_matrix",
    "eer",
    "evaluate",
    "expected_calibration_error",
    "run_evaluation",
]
