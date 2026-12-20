"""Interface and shape checks for B's model. No pretrained weights are downloaded: a tiny
randomly initialised WavLM with the real architecture stands in for wavlm-base-plus."""
import pytest
import torch
from transformers import WavLMConfig, WavLMModel

from src import model


def _tiny():
    cfg = WavLMConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64
    )
    return model.Awaaz(encoder=WavLMModel(cfg).eval()).eval()


def test_encode_decode_exist():
    assert callable(model.encode)
    assert callable(model.decode)


def test_encode_shapes():
    m = _tiny()
    codes = m.encode(torch.randn(16000))
    assert codes["content"].shape == (49,)  # (16000 - 400) // 320 + 1
    assert codes["content"].dtype == torch.long
    assert codes["speaker"].shape == (192,)
    assert codes["style"].shape == (64,)
    assert codes["room"].shape == (64,)
    assert int(codes["content"].min()) >= 0
    assert int(codes["content"].max()) <= len(model.CONTENT_VOCAB)


@pytest.mark.parametrize("n", [3200, 16000, 160000])
def test_decode_shape_matches_content_length(n):
    m = _tiny()
    codes = m.encode(torch.randn(1, n))
    mel = m.decode(codes)
    frames = model.decoder_frames(len(codes["content"]))
    assert mel.shape == (model.N_MELS, frames)
    assert mel.dtype == torch.float32
    assert torch.isfinite(mel).all()
    assert 1 <= model.mel_frames(n) - frames <= 2


def test_shortest_supported_wav():
    m = _tiny()
    codes = m.encode(torch.randn(1, model.ENCODER_FIELD))
    assert codes["content"].shape == (1,)
    assert m.decode(codes).shape == (model.N_MELS, 2)


def test_short_wav_rejected():
    with pytest.raises(ValueError):
        _tiny().encode(torch.randn(399))
