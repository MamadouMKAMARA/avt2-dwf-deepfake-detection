"""Build DataLoaders from a Hydra config (Phase 3 entry point).

``build_dataloader(cfg, split)`` ties together the manifest, the 7:1:2 split,
the 1:1 test balancing and the clip dataset, and returns a ``torch`` DataLoader
yielding batches ``{"video": (B, T, 3, H, W), "audio": (B, n_mfcc, time_steps),
"label": (B,)}``.

Items have fixed shapes (T frames, ``time_steps`` MFCC frames), so the default
collate stacks them directly — no custom collate needed.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from torch.utils.data import DataLoader

from avt2_dwf.data.datasets.base import ClipDataset
from avt2_dwf.data.datasets.dftimit import DFTIMITDataset
from avt2_dwf.data.preprocessing.balance import balance_records
from avt2_dwf.data.preprocessing.clip_source import derive_identities, derive_speaker
from avt2_dwf.data.splits import connected_group_fn, make_grouped_splits, make_splits
from avt2_dwf.utils import get_logger

if TYPE_CHECKING:
    from omegaconf import DictConfig

# Dataset class per ``cfg.data.name`` (fallback: the generic ClipDataset).
_DATASETS: dict[str, type[ClipDataset]] = {"dftimit": DFTIMITDataset}

_SPLITS = ("train", "val", "test")


def read_manifest(csv_path: Path | str) -> list[dict]:
    """Read ``metadata.csv`` into a list of record dicts.

    Raises:
        FileNotFoundError: If the manifest is missing (run preprocessing first).
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}. Run scripts/preprocess.py first."
        )
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def group_fn_for_dataset(name: str, records: Sequence[dict]) -> Callable[[dict], object]:
    """Identity of a record, for grouped splits and per-speaker intervals.

    DF-TIMIT: the speaker code of the clip id. FakeAVCeleb: the connected component of the
    ``idXXXXX`` identities named by the clip ids (needs the whole manifest in ``records``).
    Other datasets: the speaker code, falling back to the clip id.
    """
    if name == "fakeavceleb":
        missing = [str(r["id"]) for r in records if not derive_identities(str(r["id"]))]
        if missing:
            raise ValueError(
                f"{len(missing)} FakeAVCeleb clip(s) name no idXXXXX identity (e.g. {missing[0]}): "
                "they would each be their own group and leak. Check the layout of the corpus."
            )
        group = connected_group_fn(records, lambda r: derive_identities(str(r["id"])))
        sizes = Counter(group(r) for r in records)
        if sizes:
            biggest, size = sizes.most_common(1)[0]
            get_logger("splits").info(
                "FakeAVCeleb identity groups: %d components, largest %s with %d of %d clips",
                len(sizes), biggest, size, len(records),
            )
        return group
    return lambda record: derive_speaker(str(record["id"]))


def build_dataloader(cfg: DictConfig, split: str) -> DataLoader:
    """Build the DataLoader for ``split`` ("train" | "val" | "test").

    Args:
        cfg: Composed Hydra config (uses ``cfg.data``, ``cfg.model.audio_transformer``,
            ``cfg.seed``).
        split: Which split to load.

    Returns:
        A ``torch.utils.data.DataLoader``.

    Raises:
        ValueError: If ``split`` is not one of train/val/test.
    """
    if split not in _SPLITS:
        raise ValueError(f"Unknown split {split!r}. Expected one of {_SPLITS}.")

    data_cfg = cfg.data
    processed_root = Path(data_cfg.processed_root)
    seed = int(cfg.seed)

    records = read_manifest(processed_root / "metadata.csv")
    ratios = (
        float(data_cfg.train_split),
        float(data_cfg.val_split),
        float(data_cfg.test_split),
    )
    # Grouped-by-speaker split (anti-leakage) by default; label-stratified if disabled.
    if bool(data_cfg.get("group_split", True)):
        splits = make_grouped_splits(
            records,
            ratios=ratios,
            seed=seed,
            group_fn=group_fn_for_dataset(str(data_cfg.name), records),
        )
    else:
        splits = make_splits(records, ratios=ratios, seed=seed)
    split_records = splits[split]
    if split == "test" and bool(data_cfg.get("balance_test", False)):
        split_records = balance_records(split_records, ratio=1.0, seed=seed)

    training = split == "train"
    dataset_cls = _DATASETS.get(str(data_cfg.name), ClipDataset)
    dataset = dataset_cls(
        split_records,
        processed_root,
        n_frames=int(data_cfg.n_frames),
        frame_stride=int(data_cfg.frame_stride),
        time_steps=int(cfg.model.audio_transformer.time_steps),
        training=training,
    )

    num_workers = int(data_cfg.num_workers)
    return DataLoader(
        dataset,
        batch_size=int(data_cfg.batch_size),
        shuffle=training and bool(data_cfg.get("shuffle_train", True)),
        num_workers=num_workers,
        pin_memory=bool(data_cfg.get("pin_memory", False)),
        persistent_workers=bool(data_cfg.get("persistent_workers", False)) and num_workers > 0,
        drop_last=training,
    )
