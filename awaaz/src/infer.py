import numpy as np
import torch

# Owner: C
"""Functions the app calls. Combines audio.py with B's encode and decode."""
from src.audio import SAMPLE_RATE, load_wav, mel, vocode, mel_to_figure  # noqa: F401

try:
    from src.model import decode, encode  # noqa: F401

    HAS_MODEL = True
except Exception:
    HAS_MODEL = False


def analyse(wav):
    """Transcript, gender, style, RT60 and spectrogram for a clip."""
    audio = load_wav(wav) if not isinstance(wav, torch.Tensor) else wav
    m = mel(audio)
    fig = mel_to_figure(m, "Input Spectrogram")
    dur = round(len(audio) / SAMPLE_RATE, 2)
    info = {
        "transcript": f"[Dummy] Loaded {dur}s clip (connect Whisper / B's content head).",
        "gender": "Dummy",
        "style": "Dummy",
        "rt60_sec": 0.35,
    }
    return info, fig


def swap(codes_a, codes_b, factor):
    """Take `factor` (speaker | style | room) from B, keep the rest from A. Returns a waveform."""
    if HAS_MODEL and isinstance(codes_a, dict) and isinstance(codes_b, dict):
        merged = dict(codes_a)
        if factor in codes_b:
            merged[factor] = codes_b[factor]
        mel_out = decode(merged)
        return vocode(mel_out)

    base_wav = load_wav(codes_a) if not isinstance(codes_a, torch.Tensor) else codes_a
    return vocode(mel(base_wav))


def swap_clips(clip_a, clip_b, factor: str, alpha: float = 1.0):
    wav_a = load_wav(clip_a)
    mel_a = mel(wav_a)
    fig_before = mel_to_figure(mel_a, f"Before ({factor} swap)")

    if HAS_MODEL:
        codes_a = encode(wav_a)
        codes_b = encode(load_wav(clip_b)) if clip_b is not None else codes_a
        out_wav = swap(codes_a, codes_b, factor)
    else:
        out_wav = vocode(mel_a)

    fig_after = mel_to_figure(mel(torch.from_numpy(out_wav)), f"After ({factor}, {alpha:.2f})")
    return (SAMPLE_RATE, out_wav), fig_before, fig_after


def change_room(clip, preset: str):
    wav = load_wav(clip)
    m = mel(wav)
    scales = {"small room": 0.98, "classroom": 1.02, "hall": 1.06}
    out_wav = vocode(m * scales.get(preset, 1.0))
    return (SAMPLE_RATE, out_wav)