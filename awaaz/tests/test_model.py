"""Interface and shape checks for B's model. No pretrained weights are downloaded: a tiny
randomly initialised WavLM with the real architecture stands in for wavlm-base-plus."""
import json
from pathlib import Path

import numpy as np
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


def test_gradient_reverse_negates_gradients():
    x = torch.ones(2, 3, requires_grad=True)
    y = losses.gradient_reverse(x, 0.25)
    assert torch.equal(y, x)  # identity in the forward pass
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.25))
    assert losses.gradient_reverse(x).shape == x.shape


def test_ramp_weight():
    assert losses.ramp_weight(0, 0.05, 2000) == pytest.approx(0.05 / 2000)
    assert losses.ramp_weight(999, 0.05, 2000) == pytest.approx(0.025)
    assert losses.ramp_weight(1999, 0.05, 2000) == pytest.approx(0.05)
    assert losses.ramp_weight(5000, 0.05, 2000) == pytest.approx(0.05)
    assert losses.ramp_weight(0, 0.05, 0) == pytest.approx(0.05)
    assert losses.ramp_weight(3, 0.0, 100) == 0.0


def test_adversarial_probes():
    torch.manual_seed(0)
    code_dims = {"content": 10, "speaker": 6, "style": 4, "room": 5}
    factor_classes = {"content": 7, "speaker": 3, "style": 2, "room": 2}
    probes = losses.AdversarialProbes(code_dims, factor_classes, hidden=16)
    names = set(probes.probes)
    assert len(names) == 12
    assert "content__speaker" in names and "speaker__content" in names
    assert not any(name.split("__")[0] == name.split("__")[1] for name in names)

    batch = 12
    codes = {f: torch.randn(batch, d) for f, d in code_dims.items()}
    targets = {f: torch.randint(0, n, (batch,)) for f, n in factor_classes.items()}

    # gradient into the code is the negation of the plain probe gradient
    probe = losses.CodeProbe(4, 3, hidden=8)
    x = torch.randn(batch, 4)
    reversed_input = x.clone().requires_grad_(True)
    plain_input = x.clone().requires_grad_(True)
    torch.nn.functional.cross_entropy(
        probe(reversed_input, 1.0), targets["speaker"]
    ).backward()
    torch.nn.functional.cross_entropy(probe.net(plain_input), targets["speaker"]).backward()
    assert torch.allclose(reversed_input.grad, -plain_input.grad, atol=1e-6)

    # optimising the code against the probe makes the plain probe lose accuracy
    raw = torch.randn(batch, 4)
    plain_before = float(
        torch.nn.functional.cross_entropy(probe.net(raw), targets["speaker"]).detach()
    )
    code = raw.clone().requires_grad_(True)
    opt = torch.optim.SGD([code], lr=0.2)
    for _ in range(30):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(probe(code, 1.0), targets["speaker"]).backward()
        opt.step()
    plain_after = float(
        torch.nn.functional.cross_entropy(probe.net(code), targets["speaker"]).detach()
    )
    assert plain_after > plain_before

    # probes train on fixed codes: loss falls without any code moving
    opt = torch.optim.Adam(probes.parameters(), lr=1e-2)
    first = float(probes(codes, targets).detach())
    for _ in range(150):
        opt.zero_grad()
        loss = probes(codes, targets)
        loss.backward()
        opt.step()
    assert float(probes(codes, targets).detach()) < first * 0.5


def test_cross_covariance_loss():
    torch.manual_seed(0)
    batch = 512
    indep = {f: torch.randn(batch, 8) for f in model.FACTORS}
    near_zero = float(losses.cross_covariance_loss(indep).detach())
    assert 0.0 <= near_zero < 0.05

    corr = {f: torch.randn(batch, 8) for f in model.FACTORS}
    corr["style"] = corr["speaker"] + 0.01 * torch.randn(batch, 8)
    # standardised copies have 1 on the diagonal, so (1/D) of the entries are 1
    corr["style"] = corr["speaker"] + 0.01 * torch.randn(batch, 8)
    assert float(losses.cross_covariance_loss(corr).detach()) > near_zero + 0.01

    single = losses.cross_covariance_loss({"speaker": torch.randn(8, 3)})
    assert float(single.detach()) == 0.0

    a = torch.randn(64, 4, requires_grad=True)
    b = (2 * a + torch.randn(64, 4)).detach().requires_grad_()
    loss = losses.cross_covariance_loss({"speaker": a, "style": b})
    loss.backward()
    assert torch.isfinite(a.grad).all()
    assert torch.isfinite(b.grad).all()


def test_build_vocabs_and_clip_rows():
    pairs = [
        (
            "",
            "",
            {
                "a": {"sentence_id": "s2", "speaker": "p1", "style": "sad", "room_id": "r1"},
                "b": {"sentence_id": "s1", "speaker": "p0", "style": "sad", "room_id": "r2"},
            },
        ),
        (
            "",
            "",
            {
                "a": {"sentence_id": "s1", "speaker": "p0", "style": "happy", "room_id": "r1"},
                "b": {"sentence_id": "s2", "speaker": "p1", "style": "happy", "room_id": "r2"},
            },
        ),
    ]
    vocabs = train.build_vocabs(pairs)
    assert vocabs["content"] == {"s1": 0, "s2": 1}
    assert vocabs["speaker"] == {"p0": 0, "p1": 1}
    assert vocabs["style"] == {"happy": 0, "sad": 1}
    assert vocabs["room"] == {"r1": 0, "r2": 1}

    meta = {"sentence_id": "s2", "speaker": "p1", "style": "happy", "room_id": "r2"}
    assert train.clip_targets(meta, vocabs) == {
        "content": 1,
        "speaker": 1,
        "style": 0,
        "room": 1,
    }
    assert train.clip_targets({"speaker": "p0"}, vocabs) == {"speaker": 0}

    m = _tiny()
    code = m.encode(torch.randn(16000), return_logits=True)
    row = train.clip_code_row(code)
    assert set(row) == set(model.FACTORS)
    assert row["content"].shape == (m.content_head.out_features,)
    for factor in ("speaker", "style", "room"):
        assert torch.equal(row[factor], code[factor])


def _tone(freq, seconds=1.0, sr=16000):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    wav = 0.3 * np.sin(2 * np.pi * freq * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return wav.astype("float32")


def _toy_pairs():
    kinds = ("speaker", "style", "room", "content")
    same = {
        "speaker": ["content", "style", "room"],
        "style": ["content", "speaker", "room"],
        "room": ["content", "speaker", "style"],
        "content": ["speaker", "style", "room"],
    }

    def meta(sid, spk, sty, room):
        return {"text": "awaaz", "sentence_id": sid, "speaker": spk, "style": sty, "room_id": room}

    pairs = []
    for i in range(2):
        pairs.append(
            (
                _tone(220 + 110 * i),
                _tone(330 + 110 * i),
                {
                    "kind": kinds[i],
                    "same": same[kinds[i]],
                    "a": meta(f"s{i}", f"p{i}", ("default", "sad")[i], f"r{i}"),
                    "b": meta(f"s{1 - i}", f"p{1 - i}", ("sad", "default")[i], f"r{1 - i}"),
                },
            )
        )
    return pairs


def test_run_epoch_with_real_mel():
    torch.manual_seed(0)
    m = _tiny()
    pairs = _toy_pairs()
    vocabs = train.build_vocabs(pairs)
    code_dims = {
        "content": m.content_head.out_features,
        "speaker": model.SPEAKER_DIM,
        "style": model.STYLE_DIM,
        "room": model.ROOM_DIM,
    }
    probes = losses.AdversarialProbes(
        code_dims, {f: len(v) for f, v in vocabs.items()}, hidden=16
    )
    optimizer = train.build_optimizer([m, probes], {"lr": 1e-3})
    scheduler = train.build_scheduler(optimizer, {"warmup_steps": 2}, total_steps=10)
    before = {name: p.detach().clone() for name, p in probes.named_parameters()}

    stats, epoch_steps, step = train.run_epoch(
        m,
        probes,
        pairs,
        optimizer,
        "cpu",
        ctc_weight=0.5,
        consistency_weight=0.5,
        adv_weight=0.05,
        cov_weight=0.05,
        ramp_steps=2,
        batch_size=2,
        vocabs=vocabs,
        scheduler=scheduler,
    )

    assert (epoch_steps, step) == (1, 1)  # two pairs at batch_size 2 -> one optimizer step
    assert scheduler.last_epoch == 1  # the scheduler advances once per optimizer step
    assert {"l1", "ctc", "cons", "adv", "cov"} <= set(stats)
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert any(not torch.equal(before[n], p.detach()) for n, p in probes.named_parameters())
    assert m.content_head.weight.grad is not None
    assert m.speaker_head[1].weight.grad is not None

    metrics = train.evaluate(m, pairs, "cpu", 0.5, 0.5)
    assert {"l1", "ctc", "cons"} <= set(metrics)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())


def test_main_runs_one_epoch_and_saves_trainable_checkpoint(tmp_path, monkeypatch):
    torch.manual_seed(0)
    tiny = _tiny()
    monkeypatch.setattr(train.model, "Awaaz", lambda *args, **kwargs: tiny)
    pairs = _toy_pairs()
    calls = []

    def fake_collect(split, kinds, max_pairs=None):
        calls.append((split, max_pairs))
        return list(pairs)

    monkeypatch.setattr(train, "collect_pairs", fake_collect)
    cfg = {
        "ckpt_dir": str(tmp_path / "ckpt"),
        "epochs": 1,
        "batch_size": 2,
        "lr": 1e-3,
        "warmup_steps": 2,
        "grad_clip": 1.0,
        "ctc_weight": 0.5,
        "consistency_weight": 0.5,
        "adv_weight": 0.05,
        "cross_cov_weight": 0.05,
        "ramp_steps": 2,
        "seed": 0,
        "max_pairs_per_kind": {"train": 1, "val": 1},
    }
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(json.dumps(cfg))

    train.main(["--config", str(cfg_path), "--run-name", "unit", "--device", "cpu"])

    assert ("train", 1) in calls and ("val", 1) in calls
    run_dir = tmp_path / "ckpt" / "unit"
    assert (run_dir / "last.pt").exists() and (run_dir / "best.pt").exists()
    log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    assert len(log) == 1
    assert log[0]["epoch"] == 0 and log[0]["step"] == 1 and log[0]["lr"] is not None
    state = torch.load(run_dir / "last.pt", weights_only=False)
    assert state["model"] and all(not key.startswith("encoder.") for key in state["model"])
    assert state["scheduler"]["last_epoch"] == 1


def test_checkpoint_weights_load_into_model(tmp_path, monkeypatch):
    trained = _tiny()
    path = tmp_path / "best.pt"
    train.save_checkpoint(path, {"model": model.trainable_state(trained), "epoch": 2})

    heads = model.trainable_state(trained)
    assert heads and all(not key.startswith("encoder.") for key in heads)

    loaded = _tiny()
    with torch.no_grad():
        loaded.content_head.weight.zero_()
        loaded.room_head[1].weight.zero_()
    out = model.load_weights(path, module=loaded)
    assert out is loaded
    assert torch.equal(loaded.content_head.weight, trained.content_head.weight)
    assert torch.equal(loaded.room_head[1].weight, trained.room_head[1].weight)

    # a raw state dict (no "model" wrapper) also loads
    raw = tmp_path / "raw.pt"
    torch.save(heads, raw)
    other = _tiny()
    model.load_weights(raw, other)
    assert torch.equal(other.style_head[1].weight, trained.style_head[1].weight)

    # the checkpoint path comes from AWAZ_CHECKPOINT first, then configs/app.yaml
    monkeypatch.setenv("AWAZ_CHECKPOINT", str(path))
    assert model._resolve_checkpoint() == str(path)
    monkeypatch.delenv("AWAZ_CHECKPOINT")
    resolved = model._resolve_checkpoint()
    assert resolved is None or resolved.endswith("latest.pt")


def test_run_configs_match_ckpt_readme():
    root = Path(__file__).resolve().parent.parent / "configs"
    base = train.load_train_config(root / "train.yaml")
    final = train.load_train_config(root / "train_final.yaml")
    v1 = train.load_train_config(root / "train_v1.yaml")
    baseline = train.load_train_config(root / "train_baseline.yaml")

    assert final == base
    assert baseline["ctc_weight"] == 0.5
    assert baseline["consistency_weight"] == 0.0
    assert baseline["adv_weight"] == 0.0
    assert baseline["cross_cov_weight"] == 0.0
    assert v1["consistency_weight"] == 0.5
    assert v1["adv_weight"] == 0.0 and v1["cross_cov_weight"] == 0.0
    assert final["consistency_weight"] == 0.5
    assert final["adv_weight"] == 0.05 and final["cross_cov_weight"] == 0.05
    for cfg in (baseline, v1, final):
        assert cfg["batch_size"] == 8 and cfg["max_pairs_per_kind"]["train"] == 1000
        assert cfg["ramp_steps"] == 2000
