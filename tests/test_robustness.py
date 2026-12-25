"""Robustness conditions (noise, resize, compression) on small synthetic frames."""

from __future__ import annotations

import numpy as np
import pytest

from avt2_dwf.data.preprocessing.reencode import (
    CONDITIONS,
    PERTURBATIONS,
    add_gaussian_noise,
    check_condition,
    condition_params,
    perturb_frames,
    resize_roundtrip,
)
from tests.test_reencode import _frames, _require_x264, run  # noqa: F401  (pytest fixture)


def test_noise_level_is_a_parameter() -> None:
    frames = _frames(4)
    small = add_gaussian_noise(frames, 4.0, seed=0).astype(float) - frames
    large = add_gaussian_noise(frames, 16.0, seed=0).astype(float) - frames
    assert add_gaussian_noise(frames, 4.0, seed=0).dtype == np.uint8
    assert small.std() < large.std()
    assert 12 < large.std() < 20  # about sigma (a little less where the values clip)
    assert np.array_equal(add_gaussian_noise(frames, 0.0, seed=0), frames)


def test_noise_is_reproducible_and_depends_on_the_seed() -> None:
    frames = _frames(3)
    assert np.array_equal(
        add_gaussian_noise(frames, 8, seed=1), add_gaussian_noise(frames, 8, seed=1)
    )
    assert not np.array_equal(
        add_gaussian_noise(frames, 8, seed=1), add_gaussian_noise(frames, 8, seed=2)
    )


def test_resize_roundtrip_keeps_shape_and_loses_detail() -> None:
    pytest.importorskip("cv2")
    frames = _frames(3)
    out = resize_roundtrip(frames, 0.5)
    assert out.shape == frames.shape and out.dtype == np.uint8
    assert not np.array_equal(out, frames)
    # random noise is mostly high-frequency detail: half-scale smooths it clearly
    assert (
        np.abs(np.diff(out.astype(int), axis=2)).mean()
        < np.abs(np.diff(frames.astype(int), axis=2)).mean()
    )
    assert np.array_equal(resize_roundtrip(frames, 1.0), frames)
    with pytest.raises(ValueError, match="scale"):
        resize_roundtrip(frames, 0.0)


def test_perturbation_names_are_validated_and_do_not_leak_into_conditions() -> None:
    assert set(PERTURBATIONS).isdisjoint(CONDITIONS)  # CONDITIONS stays the H.264 set
    for name in (*PERTURBATIONS, *CONDITIONS):
        check_condition(name)
    with pytest.raises(ValueError, match="Unknown re-encoding condition"):
        check_condition("flou")
    assert condition_params("bruit_gauss_s8")["sigma"] == 8.0
    assert condition_params("redim_x0.5")["scale"] == 0.5


def test_perturb_frames_is_paired_per_clip() -> None:
    frames = _frames(3)
    a = perturb_frames(frames, "bruit_gauss_s8", key="clip_a")
    assert np.array_equal(a, perturb_frames(frames, "bruit_gauss_s8", key="clip_a"))
    assert not np.array_equal(a, perturb_frames(frames, "bruit_gauss_s8", key="clip_b"))
    with pytest.raises(ValueError, match="perturbation"):
        perturb_frames(frames, "tous_crf23", key="x")


def test_compression_condition_is_still_there() -> None:
    _require_x264()
    from avt2_dwf.data.preprocessing.reencode import roundtrip_h264

    decoded, _ = roundtrip_h264(_frames(), CONDITIONS["tous_crf32"]["fake"])
    assert decoded.shape == _frames().shape


@pytest.mark.parametrize("condition", ["bruit_gauss_s8", "redim_x0.5"])
def test_pipeline_perturbs_every_label_and_leaves_sources_alone(
    run,  # noqa: F811
    condition: str,
) -> None:
    from avt2_dwf.data.preprocessing.clip_source import discover_clips, read_clip
    from tests.test_reencode import _digests

    before = _digests(run.raw)
    originals = {c.label: read_clip(c, reader="av") for c in discover_clips(run.raw)}

    seen = run(condition)

    for label, original in originals.items():
        assert seen[label].frames.shape == original.frames.shape
        assert not np.array_equal(seen[label].frames, original.frames)
        assert np.array_equal(seen[label].audio, original.audio)
    assert _digests(run.raw) == before
    assert (run.tmp / f"out_{condition}" / "metadata.csv").is_file()
