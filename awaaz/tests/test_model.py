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
        opt.step()
        scheduler.step()
        rates.append(scheduler.get_last_lr()[0])
    assert rates[0] == pytest.approx(0.1)  # warmup starts small
    assert rates[9] == pytest.approx(1.0)  # reaches lr at the end of warmup
    assert rates[-1] < 0.01  # cosine decays to ~0
    assert rates[9:60] == sorted(rates[9:60], reverse=True)


def test_text_tokenizer():
    ids = model.text_to_ids("Awaaz, it's 2026!")
    assert ids.dtype == torch.long
    assert model.ids_to_text(ids) == "awaaz it's"
    assert model.BLANK not in ids.tolist()
    assert model.text_to_ids("").numel() == 0
    # every id maps back to its character (space is trimmed when it is the whole text)
    for ch, idx in model.CHAR_TO_ID.items():
        if ch == " ":
            ids = model.text_to_ids("a b")
            assert ids.tolist() == [model.CHAR_TO_ID["a"], idx, model.CHAR_TO_ID["b"]]
        else:
            assert model.text_to_ids(ch).tolist() == [idx]
            assert model.ids_to_text([idx]) == ch


def test_greedy_decode_collapses_repeats_and_drops_blank():
    blank = model.BLANK
    seq = [blank, 5, 5, blank, 5, 7, 7, blank]
    logits = torch.full((len(seq), len(model.CONTENT_VOCAB) + 1), -10.0)
    for frame, token in enumerate(seq):
        logits[frame, token] = 10.0
    assert model.greedy_decode(logits) == [5, 5, 7]
    expected = "".join(model.ID_TO_CHAR[i] for i in [5, 5, 7])
    assert model.ids_to_text(model.greedy_decode(logits)) == expected
    # lengths respected per batch item
    batch = logits.unsqueeze(0).repeat(2, 1, 1)
    assert model.greedy_decode(batch, lengths=[2, 8]) == [[5], [5, 5, 7]]


def test_ctc_loss_and_logits_head():
    m = _tiny()
    codes = m.encode(torch.randn(16000), return_logits=True)
    logits = codes["content_logits"]
    assert logits.shape == (49, len(model.CONTENT_VOCAB) + 1)
    assert "content_logits" not in m.encode(torch.randn(16000))

    target = model.text_to_ids("hello")
    loss = losses.ctc_loss(logits, target, logits.shape[0], target.shape[0])
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert m.content_head.weight.grad is not None
    assert float(m.content_head.weight.grad.abs().sum()) > 0

    # a confident, correctly aligned sequence gives a near-zero loss
    v = len(model.CONTENT_VOCAB) + 1
    frames = 3 * target.shape[0]
    confident = torch.full((frames, v), -15.0)
    confident[:, model.BLANK] = 15.0
    for i, idx in enumerate(target.tolist()):
        confident[3 * i + 1, model.BLANK] = -15.0
        confident[3 * i + 1, idx] = 15.0
    assert float(losses.ctc_loss(confident, target, frames, target.shape[0])) < 0.01
    # shorter than the target: zero_infinity keeps it finite
    short = torch.zeros(2, v)
    assert torch.isfinite(losses.ctc_loss(short, target, 2, target.shape[0]))


def test_pair_consistency_loss():
    m = _tiny()
    codes = m.encode(torch.randn(16000), return_logits=True)
    same = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in codes.items()}
    assert float(losses.pair_consistency_loss(codes, same, model.FACTORS).detach()) == 0.0

    moved = dict(same)
    moved["speaker"] = same["speaker"] + 1.0
    # speaker off by 1, style identical -> mean over the shared factors is 0.5
    cons = losses.pair_consistency_loss(codes, moved, ["speaker", "style"])
    assert float(cons.detach()) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        losses.pair_consistency_loss(codes, same, ["gender"])

    # content logits of different frame counts are trimmed to the shorter one
    short = dict(same)
    short["content_logits"] = same["content_logits"][:-2]
    trimmed = losses.pair_consistency_loss(codes, short, ["content"])
    assert torch.isfinite(trimmed.detach())


def test_swap_codes_and_decode():
    m = _tiny()
    a = m.encode(torch.randn(16000), return_logits=True)
    b = m.encode(torch.randn(16000), return_logits=True)

    for factor in model.FACTORS:
        swapped = model.swap_codes(a, b, factor)
        assert set(swapped) == set(model.FACTORS)
        assert "content_logits" not in swapped
        assert torch.equal(swapped[factor], b[factor])
        for other in model.FACTORS:
            if other != factor:
                assert torch.equal(swapped[other], a[other])
        manual = {k: a[k] for k in model.FACTORS}
        manual[factor] = b[factor]
        assert torch.equal(m.decode(swapped), m.decode(manual))
        assert m.decode(swapped).shape == (
            model.N_MELS,
            model.decoder_frames(swapped["content"].shape[0]),
        )
    with pytest.raises(ValueError):
        model.swap_codes(a, b, "gender")
    with pytest.raises(KeyError):
        model.swap_codes(a, {"content": b["content"]}, "style")
