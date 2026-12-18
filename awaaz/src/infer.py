# Owner: C
"""Functions the app calls. Combines audio.py with B's encode and decode."""
from src.audio import load_wav, mel, vocode  # noqa: F401
from src.model import decode, encode  # noqa: F401


def analyse(wav):
    """Transcript, gender, style, RT60 and spectrogram for a clip."""
    raise NotImplementedError


def swap(codes_a, codes_b, factor):
    """Take `factor` (speaker | style | room) from B, keep the rest from A. Returns a waveform."""
    raise NotImplementedError
