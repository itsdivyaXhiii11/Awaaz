# Owner: B
"""Frozen WavLM encoder, four heads and mel decoder."""
from src.audio import SAMPLE_RATE  # noqa: F401  (inputs are 16 kHz mono)


def encode(wav):
    """Waveform to a dict of four codes: content, speaker, style, room."""
    raise NotImplementedError


def decode(codes):
    """Dict of four codes to a mel-spectrogram."""
    raise NotImplementedError
