"""Tests for C's inference helpers, results view and web backend payloads."""
import base64
import io
import json
import re
import threading
import urllib.error
import urllib.request
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import soundfile as sf
import torch

import web_app
from src import infer, model


def _tone(freq=220.0, seconds=1.0, sr=16000, amp=0.3):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _write_wav(path, samples, sr=16000):
    sf.write(str(path), np.asarray(samples, dtype=np.float32), sr)
    return str(path)


def _codes(a=1.0):
    return {
        "content": torch.tensor([2, 3, 2, 4], dtype=torch.long),
        "speaker": torch.full((model.SPEAKER_DIM,), a),
        "style": torch.full((model.STYLE_DIM,), 2.0 * a),
        "room": torch.full((model.ROOM_DIM,), 3.0 * a),
    }


def _fake_encode(codes_by_len=None):
    """Fake encode that writes "awaaz" into the CTC logits and returns fixed codes."""

    def fake(wav, return_logits=False):
        codes = _codes(a=1.0)
        if return_logits:
            ids = model.text_to_ids("awaaz").tolist()
            logits = torch.full((2 * len(ids) + 4, len(model.CONTENT_VOCAB) + 1), -5.0)
            for i, token in enumerate(ids):
                logits[2 + 2 * i, token] = 5.0
            logits[:, model.BLANK] = 0.0
            codes["content_logits"] = logits
        return codes

    return fake


def test_analyse_decodes_content_and_reports_estimates(monkeypatch, tmp_path):
    monkeypatch.setattr(infer, "encode", _fake_encode())
    monkeypatch.setattr(
        infer, "checkpoint_info", lambda: {"path": str(tmp_path / "missing.pt"), "loaded": False}
    )
    info, fig = infer.analyse(torch.from_numpy(_tone(220.0, 1.0)))
    assert info["transcript"] == "awaaz"
    assert info["gender"] in {"male", "female", "unknown"}
    assert info["style"] in {"whispering", "sad", "friendly", "default"}
    assert info["rt60_sec"] is None or 0.05 <= info["rt60_sec"] <= 3.0
    assert info["f0_hz"] is not None and 150 < info["f0_hz"] < 300
    assert "No trained checkpoint" in info["warning"]
    plt.close(fig)

    monkeypatch.setattr(
        infer, "checkpoint_info", lambda: {"path": str(tmp_path / "best.pt"), "loaded": True}
    )
    info2, fig2 = infer.analyse(torch.from_numpy(_tone(120.0, 1.0)))
    assert info2["warning"] == ""
    assert info2["gender"] == "male"
    plt.close(fig2)


def test_rt60_is_none_for_steady_tone_and_found_for_exp_decay():
    steady = torch.from_numpy(_tone(220.0, 1.0))
    assert infer._estimate_rt60(steady) is None
    # an impulse followed by exponential decay (RT60 ~ 0.5 s)
    sr = 16000
    t = np.arange(int(0.8 * sr)) / sr
    decay = (0.8 * np.exp(-6.908 * t / 0.5)).astype(np.float32)
    est = infer._estimate_rt60(torch.from_numpy(decay))
    assert est is not None and 0.2 < est < 1.0


def test_swap_interpolates_continuous_codes_and_switches_tokens(monkeypatch):
    seen = []

    def fake_decode(codes):
        seen.append(codes)
        return codes["speaker"].mean().reshape(1, 1)

    def fake_vocode(mel_spec):
        return np.full(8, float(mel_spec.mean()), dtype=np.float32)

    monkeypatch.setattr(infer, "decode", fake_decode)
    monkeypatch.setattr(infer, "vocode", fake_vocode)
    a, b = _codes(1.0), _codes(5.0)

    infer.swap(a, b, "speaker", alpha=0.25)
    merged = seen[-1]
    assert torch.allclose(merged["speaker"], torch.full_like(merged["speaker"], 2.0))
    assert torch.equal(merged["style"], a["style"]) and torch.equal(merged["room"], a["room"])
    assert torch.equal(merged["content"], a["content"])

    infer.swap(a, b, "style", alpha=0.0)
    assert torch.equal(seen[-1]["style"], a["style"])
    infer.swap(a, b, "style", alpha=1.0)
    assert torch.equal(seen[-1]["style"], b["style"])

    other = dict(b, content=torch.tensor([5, 6, 5, 7]))
    infer.swap(a, other, "content", alpha=0.4)
    assert torch.equal(seen[-1]["content"], a["content"])
    infer.swap(a, other, "content", alpha=0.6)
    assert torch.equal(seen[-1]["content"], other["content"])

    with pytest.raises(ValueError):
        infer.swap(a, b, "pitch", alpha=1.0)
    with pytest.raises(KeyError):
        infer.swap(a, {"speaker": b["speaker"]}, "style", alpha=1.0)


def test_swap_clips_requires_clip_b_and_returns_audio(monkeypatch, tmp_path):
    monkeypatch.setattr(infer, "encode", _fake_encode())
    monkeypatch.setattr(infer, "decode", lambda codes: torch.zeros(80, 8))
    monkeypatch.setattr(infer, "vocode", lambda mel_spec: _tone(330.0, 0.5))
    a = _write_wav(tmp_path / "a.wav", _tone(220.0, 0.5))
    b = _write_wav(tmp_path / "b.wav", _tone(440.0, 0.5))

    with pytest.raises(ValueError):
        infer.swap_clips(a, None, "speaker")
    (sr, wav), fig_before, fig_after = infer.swap_clips(a, b, "speaker", 0.5)
    assert sr == 16000 and wav.ndim == 1 and wav.size > 0
    assert np.all(np.isfinite(wav))
    plt.close(fig_before)
    plt.close(fig_after)


def test_change_room_uses_preset_rir(monkeypatch, tmp_path):
    rir_path = tmp_path / "rir_test.wav"
    rir = np.zeros(800, dtype=np.float32)
    rir[80] = 1.0
    rir[81:] = 0.3 * np.exp(-np.arange(1, 720) / 80.0)
    _write_wav(rir_path, rir)
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    (proc / "room_presets.json").write_text(
        json.dumps(
            {
                "small_room": {"room_id": "rir_test", "rir_path": str(rir_path), "rt60": 0.25},
                "classroom": {"room_id": "rir_missing", "rir_path": "/nope.wav", "rt60": 0.55},
            }
        )
    )
    monkeypatch.setattr(infer, "APP_DIR", tmp_path)
    speech = _tone(220.0, 0.5)

    sr, out = infer.change_room((16000, speech), "small room")
    assert sr == 16000 and out.shape == speech.shape
    assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 1.0
    assert not np.allclose(out, speech)
    details = infer.room_preset_details("Recording Studio")
    assert details["key"] == "small_room" and details["rt60"] == 0.25

    with pytest.raises(ValueError):
        infer.change_room((16000, speech), "space station")
    with pytest.raises(RuntimeError):
        infer.change_room((16000, speech), "classroom")


def test_results_view_without_and_with_report(tmp_path):
    runs, rows, summary = infer.results_view(results_dir=tmp_path / "missing")
    assert runs == [] and "No evaluation results yet" in rows[0][0]
    assert "no results/" in summary.lower()

    report = {
        "prefix": "final",
        "split": "test",
        "n_clips": 50,
        "speaker_eer": {"eer": 0.125},
        "audio_quality": {"stoi": 0.81, "pesq": 2.5},
        "probes": {
            "matrix": {
                "content": {"content": 0.9, "speaker": 0.1, "style": 0.2, "room": 0.05},
                "speaker": {"content": 0.1, "speaker": 0.8, "style": 0.15, "room": 0.1},
                "style": {"content": 0.2, "speaker": 0.1, "style": 0.7, "room": 0.1},
                "room": {"content": 0.05, "speaker": 0.1, "style": 0.1, "room": 0.85},
            },
            "checks": {"diagonal_dominates": True},
        },
    }
    (tmp_path / "final_report.json").write_text(json.dumps(report))
    (tmp_path / "baseline_report.json").write_text(json.dumps({**report, "prefix": "baseline"}))
    (tmp_path / "comparison_summary.md").write_text("final beats baseline on leakage")
    runs, rows, summary = infer.results_view(results_dir=tmp_path)
    assert runs == ["baseline", "final"]
    assert rows[0] == ["content", "0.900", "0.100", "0.200", "0.050"]
    assert "Run: final" in summary and "0.125" in summary and "stoi=0.810" in summary
    assert "final beats baseline" in summary
    payload = infer.results_payload(tmp_path)
    assert set(payload["reports"]) == {"baseline", "final"}
    assert payload["comparison_markdown"].startswith("final beats")


def test_web_app_payloads_and_http(monkeypatch):
    monkeypatch.setattr(infer, "checkpoint_info", lambda: {"path": "x", "loaded": False})
    fig = plt.figure()
    monkeypatch.setattr(web_app.plt, "close", lambda _fig: None)
    monkeypatch.setattr(
        infer,
        "analyse",
        lambda wav: (
            {"transcript": "hi", "gender": "female", "style": "default", "rt60_sec": 0.3},
            fig,
        ),
    )
    monkeypatch.setattr(
        infer,
        "swap_clips",
        lambda a, b, factor, alpha: ((16000, _tone(300.0, 0.2)), fig, fig),
    )

    def fake_change_room(wav, preset):
        return 16000, _tone(240.0, 0.2)

    monkeypatch.setattr(infer, "change_room", fake_change_room)
    monkeypatch.setattr(
        infer,
        "room_preset_details",
        lambda preset: {"preset": preset, "key": "small_room", "room_id": "r", "rt60": 0.25},
    )

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((_tone(220.0, 0.2) * 32767).astype("<i2").tobytes())
    audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    info = web_app.analyse_payload({"audio_b64": audio_b64, "filename": "clip.wav"})
    assert info["transcript"] == "hi"
    swapped = web_app.swap_payload(
        {"audio_a_b64": audio_b64, "audio_b_b64": audio_b64, "factor": "speaker", "alpha": 0.5}
    )
    assert swapped["factor"] == "speaker" and swapped["sample_rate"] == 16000
    assert base64.b64decode(swapped["audio_b64"]).startswith(b"RIFF")
    room = web_app.room_payload({"audio_b64": audio_b64, "preset": "small room"})
    assert room["details"]["rt60"] == 0.25
    with pytest.raises(ValueError):
        web_app.analyse_payload({"audio_b64": "not-base64!!"})

    server = web_app.make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/api/health") as resp:
            health = json.loads(resp.read())
        assert health["status"] == "ok" and "presets" in health
        with urllib.request.urlopen(base + "/home/Home.html") as resp:
            assert b"<title>AWAAZ" in resp.read()
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/api/nope")
        assert err.value.code == 404
        req = urllib.request.Request(
            base + "/api/analyse",
            data=json.dumps({"audio_b64": audio_b64, "filename": "clip.wav"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert json.loads(resp.read())["transcript"] == "hi"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_ui_pages_local_assets_and_api_hooks():
    root = Path(__file__).resolve().parent.parent / "ui"
    pages = sorted(root.glob("*/*.html"))
    assert len(pages) == 9
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert not re.search(r'data-stitch-original-src="[0-9a-f]+===\.\./images/', text), (
            f"stale stitch prefix on an image in {page}"
        )
        for val in re.findall(r'<img[^>]+src="([^"]+)"', text):
            if val.startswith(("http://", "https://", "data:")):
                continue
            target = (page.parent / val).resolve()
            assert target.exists(), f"{page} references missing image {val}"
    js = (root / "awaaz-api.js").read_text(encoding="utf-8")
    for rel in (
        "analyse/Analyse.html",
        "swap-lab/SwapLab.html",
        "room-changer/RoomChanger.html",
        "results/Results.html",
    ):
        assert "awaaz-api.js" in (root / rel).read_text(encoding="utf-8")
    for endpoint in ("/api/analyse", "/api/swap", "/api/room", "/api/results"):
        assert endpoint in js
    results_html = (root / "results/Results.html").read_text(encoding="utf-8")
    assert 'id="results-status-badge"' in results_html
    assert ">1.0<" not in results_html
    assert "metricsSection.classList.add('hidden')" in js
