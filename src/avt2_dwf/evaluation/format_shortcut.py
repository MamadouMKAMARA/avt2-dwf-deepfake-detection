"""Same model, same test clips, several encodings (format-shortcut test).

Each condition is a processed directory: the original one, plus those written by
``scripts/preprocess_reencoded.py``. Intervals come from resampling the test
**speakers**, with the same draws for every condition so differences are paired.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from avt2_dwf.data.dataloaders import build_dataloader, group_fn_for_dataset, read_manifest
from avt2_dwf.data.preprocessing.reencode import CONDITIONS, check_condition
from avt2_dwf.utils import ensure_dir, get_logger, resolve_device, set_seed

if TYPE_CHECKING:
    from omegaconf import DictConfig

ORIGINAL = "orig"


def condition_root(processed_root: Path | str, condition: str) -> Path:
    """Processed directory of ``condition`` (``orig`` is ``processed_root`` itself)."""
    base = Path(processed_root)
    if condition == ORIGINAL:
        return base
    check_condition(condition)
    return base.with_name(f"{base.name}_{condition}")


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def speaker_bootstrap(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    speakers: np.ndarray,
    *,
    n_draws: int = 1000,
    seed: int = 0,
) -> dict[str, dict]:
    """AUC and 95% intervals per condition, resampling speakers with replacement.

    Args:
        labels: ``(B,)`` with ``1 = fake``.
        scores: condition -> ``(B,)`` scores, higher meaning "more fake", same clip order.
        speakers: ``(B,)`` speaker of each clip.

    Returns:
        condition -> ``auc``, ``ci95``, median score of real and fake clips and, when
        ``orig`` is present, ``ci95_diff_orig`` (interval of the paired AUC difference).
    """
    unique = np.unique(speakers)
    rng = np.random.default_rng(seed)
    draws = [
        np.concatenate([np.flatnonzero(speakers == s) for s in rng.choice(unique, len(unique))])
        for _ in range(n_draws)
    ]
    sampled = {c: np.array([_auc(labels[d], s[d]) for d in draws]) for c, s in scores.items()}
    results = {}
    for condition, values in scores.items():
        row = {
            "auc": round(_auc(labels, values), 4),
            "ci95": np.nanpercentile(sampled[condition], [2.5, 97.5]).round(3).tolist(),
            "n_valid_draws": int(np.isfinite(sampled[condition]).sum()),
            "median_score_real": round(float(np.median(values[labels == 0])), 2),
            "median_score_fake": round(float(np.median(values[labels == 1])), 2),
        }
        if ORIGINAL in scores:
            diff = sampled[condition] - sampled[ORIGINAL]
            row["ci95_diff_orig"] = np.nanpercentile(diff, [2.5, 97.5]).round(3).tolist()
        results[condition] = row
    return results


MIN_SPEAKERS = 5  # below this, resampling speakers gives an interval that means nothing
MIN_VALID_DRAWS = 0.95  # share of draws holding both classes needed to trust the interval


def speaker_interval(
    labels: np.ndarray,
    scores: np.ndarray,
    speakers: np.ndarray,
    *,
    n_draws: int = 1000,
    seed: int = 0,
    min_speakers: int = MIN_SPEAKERS,
    min_valid: float = MIN_VALID_DRAWS,
) -> dict:
    """95% AUC interval from resampling test speakers, or a refusal with its reason.

    With one speaker every draw is the same sample, so :func:`speaker_bootstrap` would
    return ``[auc, auc]``: a narrow interval that is an artefact. The interval is refused
    (``ci95`` is ``None`` and ``reason`` says why) with fewer than ``min_speakers``
    speakers, with a single class, or when fewer than ``min_valid`` of the draws hold both
    classes (the AUC of the others is undefined, so the interval would describe only the
    lucky draws).

    Returns:
        ``n_speakers``, ``n_draws``, ``n_valid_draws``, ``ci95`` (``[low, high]`` or ``None``)
        and ``reason`` (``None`` when the interval is given).
    """
    n_speakers = int(np.unique(speakers).size)
    refusal = None
    if n_speakers < min_speakers:
        refusal = f"{n_speakers} test speaker(s), fewer than {min_speakers}: interval refused"
    elif np.unique(labels).size < 2:
        refusal = "a single class in the test set: AUC undefined"
    out = {
        "n_speakers": n_speakers,
        "n_draws": n_draws,
        "n_valid_draws": 0,
        "ci95": None,
        "reason": refusal,
    }
    if refusal:
        return out
    row = speaker_bootstrap(labels, {"model": scores}, speakers, n_draws=n_draws, seed=seed)[
        "model"
    ]
    out["n_valid_draws"] = row["n_valid_draws"]
    if row["n_valid_draws"] < min_valid * n_draws:
        out["reason"] = (
            f"only {row['n_valid_draws']} of {n_draws} resamples hold both classes "
            f"(< {min_valid:.0%}): interval refused"
        )
        return out
    out["ci95"] = row["ci95"]
    return out


def check_same_clips(roots: dict[str, Path]) -> None:
    """Refuse to compare directories that do not hold the same clips in the same order.

    The split is computed from the manifest, so one missing clip changes the test set.
    """
    reference = None
    for condition, root in roots.items():
        clips = [(r["id"], r["label"]) for r in read_manifest(root / "metadata.csv")]
        if reference is None:
            reference = clips
        elif clips != reference:
            raise ValueError(
                f"{root} ({condition}) does not list the same clips as {next(iter(roots.values()))}"
                f" ({len(clips)} vs {len(reference)}); see its skipped.csv."
            )


def run_format_shortcut(cfg: DictConfig, *, checkpoint: str = "best.pt") -> dict[str, dict]:
    """Evaluate one checkpoint on the test split of every condition.

    Writes ``results.json`` and ``scores.csv`` under
    ``<paths.output_root>/format_shortcut/<run_name>/``.
    """
    from avt2_dwf.evaluation.evaluator import load_model

    log = get_logger("format_shortcut")
    set_seed(int(cfg.seed), bool(cfg.get("deterministic", False)))
    device = resolve_device(str(cfg.get("device", "cpu")))

    conditions = [str(c) for c in cfg.get("conditions", [ORIGINAL, *CONDITIONS])]
    base = Path(cfg.data.processed_root)
    roots = {c: condition_root(base, c) for c in conditions}
    check_same_clips(roots)

    cfg.model.face_transformer.pretrained = None  # the checkpoint holds every weight
    model, ckpt, _ = load_model(cfg, checkpoint, device)
    model.to(device).eval()

    scores: dict[str, np.ndarray] = {}
    for condition, root in roots.items():
        cfg.data.processed_root = str(root)
        loader = build_dataloader(cfg, "test")
        margins, labels = [], []
        with torch.no_grad():
            for batch in loader:
                logits = model(batch["video"].to(device), batch["audio"].to(device)).float()
                # logit margin fake - real: same ranking as the softmax, without saturation
                margins += (logits[:, 1] - logits[:, 0]).cpu().tolist()
                labels += batch["label"].tolist()
        scores[condition] = np.array(margins)
    cfg.data.processed_root = str(base)

    ids = [str(r["id"]) for r in loader.dataset.records]
    group = group_fn_for_dataset(str(cfg.data.name), read_manifest(base / "metadata.csv"))
    speakers = np.array([str(group(r)) for r in loader.dataset.records])
    log.info("Test: %d clips, %d speakers", len(ids), len(set(speakers)))
    results = speaker_bootstrap(np.array(labels), scores, speakers)
    for condition, row in results.items():
        log.info("[%s] %s", condition, row)

    run_name = str(cfg.get("run_name", cfg.data.name))
    out = ensure_dir(Path(cfg.paths.output_root) / "format_shortcut" / run_name)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    with open(out / "scores.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "id", "label", "margin_fake"])
        for condition, values in scores.items():
            writer.writerows(zip([condition] * len(ids), ids, labels, values.tolist(), strict=True))
    log.info("Checkpoint %s -> %s", ckpt, out)
    return results
