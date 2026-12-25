"""Unit tests for evaluation metrics (Phase 9)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from avt2_dwf.evaluation.metrics import (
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


def test_accuracy_perfect() -> None:
    """Logits whose argmax matches the labels give accuracy 1.0."""
    logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0]])
    labels = torch.tensor([0, 1])
    assert accuracy(logits, labels) == 1.0


def test_accuracy_half() -> None:
    """One right, one wrong -> 0.5."""
    logits = torch.tensor([[5.0, -5.0], [5.0, -5.0]])
    labels = torch.tensor([0, 1])
    assert accuracy(logits, labels) == 0.5


def test_accuracy_rejects_non_2d() -> None:
    with pytest.raises(ValueError, match="logits"):
        accuracy(torch.tensor([1.0, 2.0]), torch.tensor([0]))


def test_auc_perfect_separation() -> None:
    """Scores monotonic with labels -> AUC 1.0; reversed -> 0.0."""
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
    labels = torch.tensor([0, 0, 1, 1])
    assert auc(scores, labels) == 1.0
    assert auc(1 - scores, labels) == 0.0


def test_auc_random_is_around_half() -> None:
    """Random scores vs random labels give AUC ~ 0.5 (sanity check)."""
    torch.manual_seed(0)
    labels = torch.randint(0, 2, (2000,))
    scores = torch.rand(2000)
    assert 0.45 < auc(scores, labels) < 0.55


def test_auc_single_class_is_nan() -> None:
    """AUC is undefined with a single class -> nan (no crash)."""
    assert math.isnan(auc(torch.rand(4), torch.zeros(4, dtype=torch.long)))


def test_compute_metrics_keys_and_positive_class() -> None:
    """compute_metrics returns acc+auc; AUC uses the positive (fake=1) column."""
    # class 1 ("fake") strongly favoured for the fake samples
    logits = torch.tensor([[5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [-5.0, 5.0]])
    labels = torch.tensor([0, 0, 1, 1])
    out = compute_metrics(logits, labels)
    assert {"acc", "auc"} <= set(out)
    assert out["acc"] == 1.0
    assert out["auc"] == 1.0


# --- Extended metrics ----------------------------------------------------------------
# Hand-worked cases; the expected values are recomputed by brute force in
# _brute_force_eer so the hand arithmetic is checked by program too.

# Classic 2/2 case: ranked 0.8(fake) 0.4(real) 0.35(fake) 0.1(real).
_SCORES = torch.tensor([0.1, 0.4, 0.35, 0.8])
_LABELS = torch.tensor([0, 0, 1, 1])


def _brute_force_eer(scores: list[float], labels: list[int]) -> float:
    """Scan every threshold; return the mean of FPR/FNR where they are closest."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    best = None
    for t in sorted(set(scores)) + [float("inf")]:
        fpr = sum(s >= t for s in neg) / len(neg)
        fnr = sum(s < t for s in pos) / len(pos)
        if best is None or abs(fpr - fnr) < abs(best[0] - best[1]):
            best = (fpr, fnr)
    return (best[0] + best[1]) / 2


def test_eer_hand_cases() -> None:
    """Threshold 0.4: FPR = 1/2 (0.4 flagged), FNR = 1/2 (0.35 missed) -> EER 0.5."""
    assert eer(_SCORES, _LABELS) == pytest.approx(0.5)
    # 3 real (0.1, 0.3, 0.5) vs 3 fake (0.2, 0.4, 0.6): threshold 0.4 ->
    # FPR = 1/3 (0.5), FNR = 1/3 (0.2) -> EER 1/3.
    scores = [0.1, 0.3, 0.5, 0.2, 0.4, 0.6]
    labels = [0, 0, 0, 1, 1, 1]
    assert eer(torch.tensor(scores), torch.tensor(labels)) == pytest.approx(1 / 3)
    assert _brute_force_eer(scores, labels) == pytest.approx(1 / 3)
    assert _brute_force_eer(_SCORES.tolist(), _LABELS.tolist()) == pytest.approx(0.5)


def test_eer_perfect_reversed_and_single_class() -> None:
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
    labels = torch.tensor([0, 0, 1, 1])
    assert eer(scores, labels) == pytest.approx(0.0)
    assert eer(1 - scores, labels) == pytest.approx(1.0)
    assert math.isnan(eer(torch.rand(4), torch.ones(4, dtype=torch.long)))


def test_eer_matches_brute_force_on_random_scores() -> None:
    torch.manual_seed(0)
    labels = torch.randint(0, 2, (200,))
    scores = torch.rand(200) + 0.3 * labels  # partly separable
    assert eer(scores, labels) == pytest.approx(
        _brute_force_eer(scores.tolist(), labels.tolist()), abs=1 / 50
    )


def test_average_precision_hand_case() -> None:
    """Ranked fake hits at rank 1 (P=1, R=1/2) and rank 3 (P=2/3, R=1):
    AP = 1/2 * 1 + 1/2 * 2/3 = 5/6."""
    assert average_precision(_SCORES, _LABELS) == pytest.approx(5 / 6)
    assert math.isnan(average_precision(torch.rand(3), torch.zeros(3, dtype=torch.long)))


def test_confusion_matrix_counts() -> None:
    """Rows = true (real, fake), columns = predicted: [[TN, FP], [FN, TP]]."""
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    labels = torch.tensor([0, 0, 1, 1, 1])
    cm = confusion_matrix(logits, labels)
    assert cm.tolist() == [[1, 1], [1, 2]]
    assert cm.sum() == 5


def test_ece_hand_case() -> None:
    """10 bins. Confidences 0.95 (right), 0.95 (wrong) -> bin (0.9, 1]: |1/2 - 0.95| = 0.45;
    0.65 (right) x2 -> bin (0.6, 0.7]: |1 - 0.65| = 0.35. ECE = 2/4*0.45 + 2/4*0.35 = 0.4."""
    probs = torch.tensor([[0.95, 0.05], [0.05, 0.95], [0.35, 0.65], [0.35, 0.65]])
    labels = torch.tensor([0, 0, 1, 1])
    assert expected_calibration_error(probs.log(), labels, n_bins=10) == pytest.approx(0.4, abs=1e-6)


def test_ece_perfectly_calibrated_is_zero() -> None:
    """Confidence 0.75 everywhere, 3 of 4 right -> ECE 0."""
    probs = torch.tensor([[0.25, 0.75]] * 4)
    labels = torch.tensor([1, 1, 1, 0])
    assert expected_calibration_error(probs.log(), labels) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ece_confidence_on_a_bin_edge(dtype) -> None:
    """In float32, softmax gives 0.6000000238 for 0.6, which fell one bin too high."""
    logits = torch.tensor(
        [[math.log(0.6), math.log(0.4)], [math.log(0.55), math.log(0.45)]], dtype=dtype
    )
    labels = torch.tensor([0, 1])  # 0.6 right, 0.55 wrong: both belong to bin (0.5, 0.6]
    conf = logits.softmax(dim=-1).max(dim=-1).values.double()
    assert conf[0].item() == pytest.approx(0.6, abs=1e-7)
    if dtype == torch.float32:
        assert conf[0].item() > 0.6  # the case that was misbinned
    # Same bin: |mean acc - mean conf| = |0.5 - 0.575|; split bins would give 0.475.
    expected = abs(0.5 - conf.mean().item())
    got = expected_calibration_error(logits, labels, n_bins=10)
    assert got == pytest.approx(expected, abs=1e-9)
    assert got == pytest.approx(0.075, abs=1e-6)


def test_compute_metrics_extended_keys() -> None:
    logits = torch.tensor([[5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [-5.0, 5.0]])
    labels = torch.tensor([0, 0, 1, 1])
    out = compute_metrics(logits, labels)
    assert set(out) == {"acc", "auc", "eer", "ap", "ece"}
    assert out["eer"] == pytest.approx(0.0)
    assert out["ap"] == pytest.approx(1.0)
    assert all(isinstance(v, float) for v in out.values())


# --- Bootstrap confidence intervals --------------------------------------------------


def _separable(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % 2
    scores = torch.rand(n, generator=gen) + 0.5 * labels
    return scores, labels


def test_bootstrap_ci_defaults_and_reproducible() -> None:
    scores, labels = _separable(100)
    ci = bootstrap_ci(scores, labels, auc)
    assert ci.n_resamples == 1000 and ci.n_valid == 1000
    assert ci.estimate == pytest.approx(auc(scores, labels))
    assert ci.low <= ci.estimate <= ci.high
    assert bootstrap_ci(scores, labels, auc) == ci  # same seed -> same interval
    assert bootstrap_ci(scores, labels, auc, seed=1) != ci


def test_bootstrap_ci_matches_percentiles_of_resampled_metric() -> None:
    """Percentile method: the bounds are the 2.5 / 97.5 percentiles of the metric
    over resamples drawn as ``rng.integers(0, n, (n_resamples, n))``."""
    scores, labels = _separable(60)
    ci = bootstrap_ci(scores, labels, eer, n_resamples=200, seed=3)
    idx = np.random.default_rng(3).integers(0, 60, size=(200, 60))
    values = np.array([eer(scores[torch.from_numpy(i)], labels[torch.from_numpy(i)]) for i in idx])
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    assert (ci.low, ci.high) == pytest.approx((lo, hi))


def test_bootstrap_ci_narrows_with_more_data() -> None:
    small = bootstrap_ci(*_separable(40), auc, n_resamples=300)
    large = bootstrap_ci(*_separable(400), auc, n_resamples=300)
    assert large.high - large.low < small.high - small.low


def test_bootstrap_ci_perfect_separation_is_degenerate() -> None:
    scores = torch.tensor([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    ci = bootstrap_ci(scores, labels, auc, n_resamples=100)
    assert (ci.estimate, ci.low, ci.high) == (1.0, 1.0, 1.0)
    # Resamples holding a single class give nan and are dropped, not counted.
    assert 0 < ci.n_valid <= 100


def test_bootstrap_ci_single_class_is_nan() -> None:
    ci = bootstrap_ci(torch.rand(5), torch.zeros(5, dtype=torch.long), auc, n_resamples=10)
    assert math.isnan(ci.estimate) and math.isnan(ci.low) and math.isnan(ci.high)
    assert ci.n_valid == 0


def test_auc_eer_ci_keys() -> None:
    out = auc_eer_ci(*_separable(80), n_resamples=100)
    assert set(out) == {"auc", "eer"}
    assert out["auc"].low <= out["auc"].high and out["eer"].low <= out["eer"].high
