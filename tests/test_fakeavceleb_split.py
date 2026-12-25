"""FakeAVCeleb: identity derivation and identity-grouped split on a synthetic tree.

The tree imitates the corpus layout (4 categories, race / gender / ``idXXXXX`` folders). Files
are empty: discovery and grouping only read paths. Fake files may carry a second identity in
their name (source and target); both layouts are tested because the public README does not say.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from omegaconf import OmegaConf

from avt2_dwf.data.dataloaders import build_dataloader, group_fn_for_dataset
from avt2_dwf.data.preprocessing.clip_source import (
    derive_identities,
    derive_speaker,
    discover_fakeavceleb,
)
from avt2_dwf.data.preprocessing.manifest import write_manifest
from avt2_dwf.data.splits import connected_group_fn, make_grouped_splits

CATEGORIES = (
    "RealVideo-RealAudio",
    "FakeVideo-RealAudio",
    "RealVideo-FakeAudio",
    "FakeVideo-FakeAudio",
)
N_IDS = 40
LINKED = [f"id{n:05d}" for n in range(1, 7)]  # a chain id1-id2-...-id6 through fake file names


def _build_tree(root, *, second_identity: bool) -> None:
    for n in range(1, N_IDS + 1):
        ident = f"id{n:05d}"
        for category in CATEGORIES:
            folder = root / category / "Caucasian" / "men" / ident
            folder.mkdir(parents=True)
            for k in range(2):
                name = (
                    f"{k:05d}.mp4"
                    if category.startswith("RealVideo-Real")
                    else (f"{k:05d}_{ident}_wavtolip.mp4")
                )
                (folder / name).touch()
    if second_identity:  # chain: the fake of id_i is made from id_{i+1}
        for a, b in itertools.pairwise(LINKED):
            folder = root / "FakeVideo-FakeAudio" / "Caucasian" / "men" / a
            (folder / f"00009_{a}_{b}_faceswap.mp4").touch()


@pytest.fixture(params=[False, True], ids=["one_identity", "source_and_target"])
def records(request, tmp_path):
    _build_tree(tmp_path, second_identity=request.param)
    clips = discover_fakeavceleb(tmp_path)
    return [{"id": c.clip_id, "label": c.label, "path": c.rel_path} for c in clips]


def test_discovery_labels_follow_the_category(records) -> None:
    by_category = {}
    for r in records:
        by_category.setdefault(r["id"].split("__")[0], set()).add(r["label"])
    assert by_category == {
        "RealVideo-RealAudio": {"real"},
        "FakeVideo-RealAudio": {"fake"},
        "RealVideo-FakeAudio": {"fake"},
        "FakeVideo-FakeAudio": {"fake"},
    }


def test_identities_come_from_the_folder_and_from_the_file_name() -> None:
    clip = "FakeVideo-FakeAudio__Caucasian__men__id00001__00009_id00001_id00002_faceswap"
    assert derive_identities(clip) == {"id00001", "id00002"}
    assert derive_identities("RealVideo-RealAudio__Asian__women__id00417__00003") == {"id00417"}
    assert derive_identities("no_identity_here") == set()
    assert derive_identities("x__id123456__y") == set()  # not exactly five digits


def test_the_timit_speaker_function_does_not_group_fakeavceleb(records) -> None:
    """Why a specific group function: derive_speaker returns the whole clip id here."""
    assert all(derive_speaker(r["id"]) == r["id"] for r in records)


def test_group_function_keeps_a_chain_of_identities_together(records) -> None:
    group = group_fn_for_dataset("fakeavceleb", records)
    keys = {}
    for r in records:
        for ident in derive_identities(r["id"]):
            keys.setdefault(ident, set()).add(group(r))
    assert all(len(k) == 1 for k in keys.values())  # one group per identity
    linked_groups = {next(iter(keys[i])) for i in LINKED}
    has_second_identity = any(len(derive_identities(r["id"])) > 1 for r in records)
    assert len(linked_groups) == (1 if has_second_identity else len(LINKED))


@pytest.mark.parametrize("seed", range(5))
def test_no_identity_is_in_two_splits(records, seed) -> None:
    splits = make_grouped_splits(
        records, seed=seed, group_fn=group_fn_for_dataset("fakeavceleb", records)
    )
    held = {
        name: set().union(*(derive_identities(r["id"]) for r in recs))
        for name, recs in splits.items()
    }
    for a, b in itertools.combinations(held, 2):
        assert held[a].isdisjoint(held[b]), (a, b, held[a] & held[b])
    assert sum(len(v) for v in splits.values()) == len(records)


def test_connected_components_are_transitive() -> None:
    records = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
    idents = {"a": {"x", "y"}, "b": {"y", "z"}, "c": {"z"}, "d": set()}
    group = connected_group_fn(records, lambda r: idents[r["id"]])
    assert group(records[0]) == group(records[1]) == group(records[2])
    assert group(records[3]) != group(records[0])  # no identity: its own group


def test_dftimit_grouping_is_unchanged() -> None:
    records = [{"id": "real__vidtimit__fadg0__video__sa1"}, {"id": "x__deepfaketimit__mabw0__s"}]
    group = group_fn_for_dataset("dftimit", records)
    assert [group(r) for r in records] == ["fadg0", "mabw0"]


def test_build_dataloader_uses_the_identity_groups(tmp_path) -> None:
    raw = tmp_path / "raw"
    _build_tree(raw, second_identity=True)
    recs = [
        {"id": c.clip_id, "label": c.label, "path": c.rel_path} for c in discover_fakeavceleb(raw)
    ]
    processed = tmp_path / "processed"
    for r in recs:
        (processed / r["id"]).mkdir(parents=True)
        torch.save(torch.zeros(4, 3, 8, 8, dtype=torch.uint8), processed / r["id"] / "frames.pt")
        torch.save(torch.zeros(40, 8), processed / r["id"] / "mfcc.pt")
    write_manifest(recs, processed / "metadata.csv")
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "model": {"audio_transformer": {"time_steps": 8}},
            "data": {
                "name": "fakeavceleb",
                "processed_root": str(processed),
                "train_split": 0.7,
                "val_split": 0.1,
                "test_split": 0.2,
                "balance_test": False,
                "group_split": True,
                "n_frames": 4,
                "frame_stride": 1,
                "batch_size": 4,
                "num_workers": 0,
            },
        }
    )
    held = {
        s: set().union(
            *(derive_identities(str(r["id"])) for r in build_dataloader(cfg, s).dataset.records)
        )
        for s in ("train", "val", "test")
    }
    assert held["train"].isdisjoint(held["val"]) and held["train"].isdisjoint(held["test"])
    assert held["val"].isdisjoint(held["test"])


def test_clips_without_identity_are_refused(records) -> None:
    with pytest.raises(ValueError, match="no idXXXXX identity"):
        group_fn_for_dataset(
            "fakeavceleb", [*records, {"id": "FakeVideo-FakeAudio__x__clip", "label": "fake"}]
        )


def test_components_are_logged(records, monkeypatch) -> None:
    import avt2_dwf.data.dataloaders as dataloaders_mod

    lines = []

    class _Log:
        def info(self, msg, *args):
            lines.append(msg % args)

    monkeypatch.setattr(dataloaders_mod, "get_logger", lambda name: _Log())
    group = group_fn_for_dataset("fakeavceleb", records)
    n_components = len({group(r) for r in records})
    assert len(lines) == 1
    assert f"{n_components} components" in lines[0] and "largest" in lines[0]


def test_run_evaluation_counts_identities_not_clips(tmp_path, monkeypatch) -> None:
    from avt2_dwf.evaluation import evaluator
    from avt2_dwf.evaluation.registry import registry_row  # noqa: F401
    from tests.test_evaluator import _small_model

    raw = tmp_path / "raw"
    _build_tree(raw, second_identity=False)
    recs = [
        {"id": c.clip_id, "label": c.label, "path": c.rel_path} for c in discover_fakeavceleb(raw)
    ]
    processed = tmp_path / "processed"
    for r in recs:
        (processed / r["id"]).mkdir(parents=True)
        torch.save(torch.zeros(4, 3, 8, 8, dtype=torch.uint8), processed / r["id"] / "frames.pt")
        torch.save(torch.randn(40, 50), processed / r["id"] / "mfcc.pt")
    write_manifest(recs, processed / "metadata.csv")
    monkeypatch.setattr(evaluator, "load_model", lambda *a: (_small_model(), tmp_path, {}))
    registry = tmp_path / "registry.csv"
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "device": "cpu",
            "run_name": "fav",
            "model": {"audio_transformer": {"time_steps": 50}},
            "paths": {"output_root": str(tmp_path / "out"), "registry": str(registry)},
            "data": {
                "name": "fakeavceleb",
                "processed_root": str(processed),
                "train_split": 0.5,
                "val_split": 0.1,
                "test_split": 0.4,
                "balance_test": False,
                "group_split": True,
                "n_frames": 3,
                "frame_stride": 1,
                "batch_size": 8,
                "num_workers": 0,
            },
        }
    )

    evaluator.run_evaluation(cfg, split="test")

    from avt2_dwf.evaluation.compare import read_registry

    row = read_registry(registry)[0]
    test_records = build_dataloader(cfg, "test").dataset.records
    identities = {i for r in test_records for i in derive_identities(str(r["id"]))}
    assert len(test_records) > len(identities) >= 5
    assert int(row["n_test_speakers"]) == len(identities)
    assert row["speaker_ci_reason"] == "" and row["auc_ci95_speaker_low"] != ""
