"""Interface and shape checks for B's model. No pretrained weights are downloaded: a tiny
randomly initialised WavLM with the real architecture stands in for wavlm-base-plus."""
import pytest
import torch
from transformers import WavLMConfig, WavLMModel

from src import losses, model, train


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


def test_resample_to_mel_rate():
    feat = torch.randn(80, 49)
    assert model.resample_to_mel_rate(feat).shape == (80, model.decoder_frames(49))
    assert model.resample_to_mel_rate(feat, 100).shape == (80, 100)
    assert torch.equal(model.resample_to_mel_rate(feat, 49), feat)
    with pytest.raises(ValueError):
        model.resample_to_mel_rate(torch.randn(49))


def test_mel_l1_loss():
    a = torch.rand(80, 62)
    assert float(losses.mel_l1_loss(a, a)) == 0.0
    assert float(losses.mel_l1_loss(a, a + 1.0)) == pytest.approx(1.0)
    # decode() is 1-2 frames short of audio.mel(); the loss trims to the shorter one
    assert losses.mel_l1_loss(a, torch.rand(80, 63)).shape == torch.Size([])
    with pytest.raises(ValueError):
        losses.mel_l1_loss(a, torch.rand(64, 62))


def test_checkpoint_roundtrip(tmp_path):
    m = _tiny()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    path = tmp_path / "last.pt"
    train.save_checkpoint(
        path, {"model": m.state_dict(), "optimizer": opt.state_dict(), "epoch": 3}
    )
    state = train.load_checkpoint(path)
    other = _tiny()
    other.load_state_dict(state["model"])
    assert state["epoch"] == 3
    for key, value in m.state_dict().items():
        assert torch.equal(value, other.state_dict()[key]), key


def test_scheduler_warmup_then_cosine():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = train.build_scheduler(opt, {"warmup_steps": 10}, total_steps=110)
    rates = [scheduler.get_last_lr()[0]]
    for _ in range(110):
        scheduler.step()
        rates.append(scheduler.get_last_lr()[0])
    assert rates[0] == pytest.approx(0.1)  # warmup starts small
    assert rates[9] == pytest.approx(1.0)  # reaches lr at the end of warmup
    assert rates[-1] < 0.01  # cosine decays to ~0
    assert rates[9:60] == sorted(rates[9:60], reverse=True)
