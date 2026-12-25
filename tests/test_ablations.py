"""Ablation variants (face only, audio only, concatenation, DWF) built from the Hydra configs."""

from __future__ import annotations

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from avt2_dwf.models import AVT2DWF, DWF, AudioTransformer, Classifier, FaceTransformer
from avt2_dwf.models import pretrained as pretrained_mod
from avt2_dwf.utils import CONFIGS_ROOT

VARIANTS = ("avt2_dwf", "face_only", "audio_only", "concat")
TINY = [
    "model.embed_dim=16",
    "model.face_transformer.image_size=8",
    "model.face_transformer.patch_size=4",
    "model.face_transformer.n_frames=3",
    "model.face_transformer.depth=1",
    "model.face_transformer.num_heads=4",
    "model.face_transformer.dropout=0.0",
    "model.audio_transformer.depth=1",
    "model.audio_transformer.num_heads=4",
    "model.audio_transformer.dropout=0.0",
    "model.dwf.num_heads=4",
    "model.dwf.dropout=0.0",
    "model.classifier.hidden_dim=16",
    "model.classifier.dropout=0.0",
]


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    """Any attempt to load ImageNet weights fails the test."""

    def refuse(*args, **kwargs):
        raise AssertionError("pretrained weights requested")

    monkeypatch.setattr(pretrained_mod, "load_imagenet_vit_b16", refuse)


def _cfg(variant: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_ROOT)):
        return compose(config_name="config", overrides=[f"model={variant}", *TINY]).model


def _build(cfg, seed: int = 0) -> AVT2DWF:
    torch.manual_seed(seed)
    return AVT2DWF.from_config(cfg).eval()


def _inputs(seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, 3, 8, 8, generator=g), torch.randn(2, 40, 300, generator=g)


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_on_random_tensors(variant) -> None:
    cfg = _cfg(variant)
    assert cfg.face_transformer.pretrained is None
    video, audio = _inputs()
    logits, weights = _build(cfg)(video, audio, return_weights=True)
    assert logits.shape == (2, 2) and weights.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_audio_only_ignores_the_face_tensor_bit_for_bit() -> None:
    model = _build(_cfg("audio_only"))
    video, audio = _inputs()
    other_video = torch.randn_like(video) * 5
    with torch.no_grad():
        assert torch.equal(model(video, audio), model(other_video, audio))
        assert not torch.equal(model(video, audio), model(video, torch.randn_like(audio)))


def test_face_only_ignores_the_audio_tensor_bit_for_bit() -> None:
    model = _build(_cfg("face_only"))
    video, audio = _inputs()
    with torch.no_grad():
        assert torch.equal(model(video, audio), model(video, torch.randn_like(audio) * 5))
        assert not torch.equal(model(video, audio), model(torch.randn_like(video), audio))


@pytest.mark.parametrize("variant", ["concat", "avt2_dwf"])
def test_fusing_variants_use_both_modalities(variant) -> None:
    model = _build(_cfg(variant))
    video, audio = _inputs()
    with torch.no_grad():
        base = model(video, audio)
        assert not torch.equal(base, model(torch.randn_like(video), audio))
        assert not torch.equal(base, model(video, torch.randn_like(audio)))


def test_unused_encoder_is_not_built() -> None:
    keys = lambda v: {k.split(".")[0] for k in _build(_cfg(v)).state_dict()}  # noqa: E731
    assert keys("audio_only") == {"audio_encoder", "classifier"}
    assert keys("face_only") == {"face_encoder", "classifier"}
    assert keys("concat") == {"face_encoder", "audio_encoder", "classifier"}
    assert keys("avt2_dwf") == {"face_encoder", "audio_encoder", "dwf", "classifier"}


def test_default_variant_is_unchanged() -> None:
    """Same output and same state dict as the model built by hand, with or without the key."""
    cfg = _cfg("avt2_dwf")
    assert cfg.get("fusion") == "dwf"

    torch.manual_seed(0)
    dim = 16
    by_hand = AVT2DWF(
        FaceTransformer(
            image_size=8,
            patch_size=4,
            n_frames=3,
            embed_dim=dim,
            depth=1,
            num_heads=4,
            mlp_ratio=4.0,
            qkv_bias=True,
            dropout=0.0,
            attn_dropout=0.0,
        ),
        AudioTransformer(
            n_mfcc=40,
            time_steps=300,
            patch_size=(10, 20),
            embed_dim=dim,
            depth=1,
            num_heads=4,
            mlp_ratio=4.0,
            qkv_bias=True,
            dropout=0.0,
            attn_dropout=0.0,
        ),
        DWF(embed_dim=dim, num_heads=4, num_layers=2, dropout=0.0),
        Classifier(in_dim=2 * dim, hidden_dim=16, num_classes=2, dropout=0.0),
    ).eval()
    with_key = _build(cfg)
    without = OmegaConf.create(OmegaConf.to_container(cfg))
    with open_dict(without):
        del without["fusion"]  # a config saved before the key existed
    without_key = _build(without)

    video, audio = _inputs()
    with torch.no_grad():
        expected = by_hand(video, audio)
        assert torch.equal(with_key(video, audio), expected)
        assert torch.equal(without_key(video, audio), expected)
    assert list(with_key.state_dict()) == list(by_hand.state_dict())
    by_hand.load_state_dict(with_key.state_dict())  # strict: an old checkpoint still loads


def test_unknown_fusion_is_refused() -> None:
    cfg = _cfg("avt2_dwf")
    cfg.fusion = "average"
    with pytest.raises(ValueError, match="average"):
        AVT2DWF.from_config(cfg)


def _main_forward(model, video, audio):
    """The forward of ``main``, written out: face and audio encoders, DWF, classifier."""
    f = model.face_encoder(video)
    a = model.audio_encoder(audio)
    return model.classifier(model.dwf(f, a)[0])


def test_default_variant_matches_the_forward_of_main_written_out() -> None:
    model = _build(_cfg("avt2_dwf"))
    video, audio = _inputs()
    with torch.no_grad():
        assert torch.equal(model(video, audio), _main_forward(model, video, audio))


def test_that_comparison_fails_when_the_dwf_arguments_are_swapped() -> None:
    """Mutation check: the test above must notice ``self.dwf(a_class, f_class)``."""
    model = _build(_cfg("avt2_dwf"))
    video, audio = _inputs()
    real_forward = model.dwf.forward
    model.dwf.forward = lambda f, a: real_forward(a, f)  # the mutation
    with torch.no_grad():
        assert not torch.equal(model(video, audio), _main_forward_unmutated(model, video, audio))


def _main_forward_unmutated(model, video, audio):
    model.dwf.forward = type(model.dwf).forward.__get__(model.dwf)  # restore, then write out
    f, a = model.face_encoder(video), model.audio_encoder(audio)
    return model.classifier(model.dwf(f, a)[0])
