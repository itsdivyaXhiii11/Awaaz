"""Interface and contract checks for src.audio. Owner: C."""
import numpy as np
import pytest
import soundfile as sf
import torch

from src import audio


def _make_tone(sr: int = 16000, seconds: float = 1.0, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    return 0.2 * np.sin(2.0 * np.pi * freq * t)


def test_audio_functions_exist():
    for name in ("load_wav", "mel", "vocode"):
        assert callable(getattr(audio, name))


def test_load_wav_file_and_mel_shape(tmp_path):
    tone = _make_tone(sr=audio.SAMPLE_RATE, seconds=1.0)
    wav_path = tmp_path / "tone_16k.wav"
    sf.write(str(wav_path), tone, audio.SAMPLE_RATE)

    wav = audio.load_wav(wav_path)
    assert isinstance(wav, torch.Tensor)
    assert wav.ndim == 1
    assert wav.dtype == torch.float32
    assert wav.shape[0] == audio.SAMPLE_RATE

    spec = audio.mel(wav)
    expected_frames = wav.shape[0] // 256 + 1
    assert spec.ndim == 2
    assert spec.shape == (80, expected_frames)


def test_load_wav_tuple_resample_and_stereo():
    tone_8k = _make_tone(sr=8000, seconds=0.5)
    resampled = audio.load_wav((8000, tone_8k))
    assert resampled.ndim == 1
    assert abs(resampled.shape[0] - 8000) <= 16

    tone_16k = _make_tone(sr=audio.SAMPLE_RATE, seconds=0.5)
    stereo = np.stack([tone_16k, tone_16k], axis=1)
    mono = audio.load_wav((audio.SAMPLE_RATE, stereo))
    assert mono.ndim == 1
    assert mono.shape[0] == 8000


def test_load_wav_rejects_silence():
    silent = np.zeros(audio.SAMPLE_RATE, dtype=np.float32)
    with pytest.raises(ValueError, match="silent"):
        audio.load_wav((audio.SAMPLE_RATE, silent))