"""Evaluation metrics: accuracy and ROC-AUC (paper section III.C), plus EER, AP,
confusion matrix and ECE, and bootstrap confidence intervals on AUC
and EER.

ACC is sensitive to class imbalance (hence the paper's 1:1 test set); AUC is the
robust, headline metric — especially cross-dataset. EER (the error rate where false
alarms equal misses) and AP are the usual deepfake-detection companions; ECE measures
how far the softmax confidence is from the observed accuracy.

Convention: the **positive class is "fake" at index 1**, so the AUC score is
``softmax(logits)[:, 1]`` and labels are ``1 = fake`` / ``0 = real``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of correct predictions from ``(B, num_classes)`` logits."""
    if logits.ndim != 2:
        raise ValueError(f"Expected (B, num_classes) logits, got {tuple(logits.shape)}.")
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()


def auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """ROC-AUC from positive-class scores ``(B,)`` and binary labels ``(B,)``.

    Returns ``nan`` if only one class is present (AUC is undefined), so a
    degenerate validation batch does not crash a training loop.
    """
    y_true = labels.detach().cpu().numpy()
    y_score = scores.detach().cpu().numpy()
    if np.unique(y_true).size < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, y_score))


def _binary_arrays(scores: torch.Tensor, labels: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    return labels.detach().cpu().numpy(), scores.detach().cpu().numpy()


def eer(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Equal error rate: where the false-positive rate equals the false-negative rate.

    Computed on the ROC curve (all thresholds kept); the crossing of FPR and
    FNR = 1 - TPR is linearly interpolated between the two ROC points around it.

    Args:
        scores: ``(B,)`` positive-class ("fake") scores.
        labels: ``(B,)`` binary labels (``1 = fake``).

    Returns:
        EER in ``[0, 1]`` (lower is better), or ``nan`` if only one class is present.
    """
    y_true, y_score = _binary_arrays(scores, labels)
    if np.unique(y_true).size < 2:
        return float("nan")
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
    gap = (1.0 - tpr) - fpr  # FNR - FPR: starts at 1, ends at -1, non-increasing
    i = int(np.argmax(gap <= 0))  # first point where FNR <= FPR (i >= 1 since gap[0] = 1)
    t = gap[i - 1] / (gap[i - 1] - gap[i])
    return float(fpr[i - 1] + t * (fpr[i] - fpr[i - 1]))


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Average precision (area under the precision-recall curve, step-wise).

    Returns ``nan`` if only one class is present.
    """
    y_true, y_score = _binary_arrays(scores, labels)
    if np.unique(y_true).size < 2:
        return float("nan")
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, y_score))


def confusion_matrix(logits: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """Confusion matrix from ``(B, num_classes)`` logits (argmax decision).

    Returns:
        ``(num_classes, num_classes)`` int array; rows = true class, columns =
        predicted class. Binary case: ``[[TN, FP], [FN, TP]]`` with ``1 = fake``.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected (B, num_classes) logits, got {tuple(logits.shape)}.")
    n = logits.shape[1]
    preds = logits.argmax(dim=-1).cpu().numpy()
    y_true = labels.detach().cpu().numpy()
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, preds), 1)
    return cm


def expected_calibration_error(
    logits: torch.Tensor, labels: torch.Tensor, *, n_bins: int = 15
) -> float:
    """Expected calibration error (top-label, equal-width bins; Guo et al., 2017).

    Each sample's confidence ``max softmax`` falls in one of ``n_bins`` bins
    ``(k/n, (k+1)/n]``; ECE = sum over bins of ``|bin| / B * |accuracy - mean confidence|``.

    Args:
        logits: ``(B, num_classes)`` raw logits.
        labels: ``(B,)`` integer labels.
        n_bins: Number of confidence bins.

    Returns:
        ECE in ``[0, 1]`` (0 = perfectly calibrated).
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected (B, num_classes) logits, got {tuple(logits.shape)}.")
    conf_t, preds = logits.softmax(dim=-1).max(dim=-1)
    conf_raw = conf_t.detach().cpu().numpy()
    # Bin edges in the confidences' own precision: a float32 confidence of 0.6 is
    # 0.6000000238, which must still close the bin (0.5, 0.6] and not open (0.6, 0.7].
    edges = np.linspace(0.0, 1.0, n_bins + 1).astype(conf_raw.dtype)
    bins = np.clip(np.searchsorted(edges, conf_raw, side="left") - 1, 0, n_bins - 1)
    conf = conf_raw.astype(np.float64)
    correct = (preds == labels).cpu().numpy().astype(np.float64)
    total = 0.0
    for b in np.unique(bins):
        mask = bins == b
        total += mask.sum() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total / conf.size)


def compute_metrics(
    logits: torch.Tensor, labels: torch.Tensor, *, positive_index: int = 1
) -> dict[str, float]:
    """Return ``{"acc", "auc", "eer", "ap", "ece"}`` from logits and labels.

    The confusion matrix is not a scalar: call :func:`confusion_matrix` for it.

    Args:
        logits: ``(B, num_classes)`` raw logits.
        labels: ``(B,)`` integer labels (``1 = fake`` by convention).
        positive_index: Logit column treated as the positive ("fake") class.
    """
    probs = logits.softmax(dim=-1)[:, positive_index]
    return {
        "acc": accuracy(logits, labels),
        "auc": auc(probs, labels),
        "eer": eer(probs, labels),
        "ap": average_precision(probs, labels),
        "ece": expected_calibration_error(logits, labels),
    }


@dataclass(frozen=True)
class BootstrapCI:
    """A metric with its bootstrap confidence interval.

    Attributes:
        estimate: Metric on the full sample.
        low: Lower bound (percentile ``(1 - confidence) / 2``).
        high: Upper bound (percentile ``(1 + confidence) / 2``).
        confidence: Nominal coverage, e.g. ``0.95``.
        n_resamples: Resamples drawn.
        n_valid: Resamples where the metric was defined (both classes present).
    """

    estimate: float
    low: float
    high: float
    confidence: float
    n_resamples: int
    n_valid: int


def bootstrap_ci(
    scores: torch.Tensor,
    labels: torch.Tensor,
    metric: Callable[[torch.Tensor, torch.Tensor], float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap confidence interval of a score-based metric.

    Draws ``n_resamples`` samples of size ``B`` with replacement (indices from
    ``numpy.random.default_rng(seed)``), evaluates ``metric`` on each and takes the
    percentiles. Resamples where the metric is ``nan`` (a single class drawn) are
    left out; ``n_valid`` says how many remained.

    Args:
        scores: ``(B,)`` positive-class scores.
        labels: ``(B,)`` binary labels.
        metric: e.g. :func:`auc` or :func:`eer`.
        n_resamples: Number of bootstrap resamples.
        confidence: Interval coverage in ``(0, 1)``.
        seed: Seed of the resampling generator (fixed -> reproducible interval).

    Returns:
        A :class:`BootstrapCI`; bounds are ``nan`` if no resample is valid.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    n = int(labels.shape[0])
    rng = np.random.default_rng(seed)
    indices = torch.from_numpy(rng.integers(0, n, size=(n_resamples, n)))
    values = np.array([metric(scores[idx], labels[idx]) for idx in indices], dtype=np.float64)
    valid = values[~np.isnan(values)]
    if valid.size:
        alpha = (1.0 - confidence) / 2.0
        low, high = (float(v) for v in np.percentile(valid, [100 * alpha, 100 * (1 - alpha)]))
    else:
        low = high = float("nan")
    return BootstrapCI(
        estimate=metric(scores, labels),
        low=low,
        high=high,
        confidence=confidence,
        n_resamples=n_resamples,
        n_valid=int(valid.size),
    )


def auc_eer_ci(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, BootstrapCI]:
    """Bootstrap intervals of AUC and EER, with the same resamples for both.

    See :func:`bootstrap_ci` for the arguments.
    """
    kwargs = {"n_resamples": n_resamples, "confidence": confidence, "seed": seed}
    return {
        "auc": bootstrap_ci(scores, labels, auc, **kwargs),
        "eer": bootstrap_ci(scores, labels, eer, **kwargs),
    }
