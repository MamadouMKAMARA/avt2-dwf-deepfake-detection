"""The one-command chain: dry-run, synthetic run and the audio-only stop rule."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_all_experiments.py"
_spec = importlib.util.spec_from_file_location("run_all_experiments", _PATH)
chain = importlib.util.module_from_spec(_spec)
sys.modules["run_all_experiments"] = chain
_spec.loader.exec_module(chain)


def _forbid(*args, **kwargs):
    raise AssertionError(f"a command was launched: {args}")


def test_synthetic_chain_produces_final_table(tmp_path, capsys) -> None:
    code = chain.main(["--synthetic", "--workdir", str(tmp_path)])
    assert code == 0
    table = (tmp_path / "compare" / "comparison.md").read_text()
    for variant in ("avt2_dwf", "face_only", "audio_only", "concat"):
        assert variant in table
    assert "E6" in capsys.readouterr().out
    registry = (tmp_path / "registry.csv").read_text()
    assert "robust_redim_x0.25" in registry


def test_audio_only_above_threshold_stops_after_e3(tmp_path, capsys) -> None:
    code = chain.main(["--synthetic", "--workdir", str(tmp_path), "--audio-auc", "0.65"])
    out = capsys.readouterr()
    assert code != 0
    assert "fuite à chercher" in out.out + out.err
    assert "E6" not in out.out  # robustness never started
    assert not (tmp_path / "compare" / "comparison.md").exists()


def test_dry_run_launches_nothing(capsys) -> None:
    code = chain.main(["--dry-run"], runner=_forbid)
    out = capsys.readouterr().out
    assert code == 0
    for word in (
        "check_leaks",
        "evaluate.sbatch",
        "ablation.sbatch",
        "robustness.sbatch",
        "compare_runs",
    ):
        assert word in out


def test_dry_run_rejects_unknown_script(tmp_path) -> None:
    with pytest.raises(SystemExit):
        chain.main(["--dry-run", "--repo", str(tmp_path)], runner=_forbid)


def test_real_path_stops_before_rest_and_e6(tmp_path, monkeypatch, capsys) -> None:
    from avt2_dwf.evaluation.registry import append_to_registry, registry_row

    for seed in (42, 1, 2):
        row = registry_row(
            run_id=chain.run_id("audio_only", seed),
            split="test",
            seed=seed,
            git_sha=None,
            ckpt_git_sha=None,
            checkpoint="x",
            metrics={"auc": 0.65},
        )
        append_to_registry(tmp_path / "registry.csv", row)
    launched: list[list[str]] = []
    code = chain.main(
        ["--run-gele", "g", "--run-finetune", "f", "--registry", str(tmp_path / "registry.csv")],
        runner=lambda argv, **kw: launched.append(argv),
    )
    text = " ".join(" ".join(a) for a in launched)
    assert code == 3
    assert "6-8" in text  # audio only was launched
    assert "3-5,9-11" not in text and "robustness.sbatch" not in text
    assert "DATA=dfdc" not in text  # DFDC is opt-in
    assert "fuite à chercher" in capsys.readouterr().err


def test_real_mode_requires_run_names() -> None:
    with pytest.raises(SystemExit):
        chain.main([], runner=_forbid)
