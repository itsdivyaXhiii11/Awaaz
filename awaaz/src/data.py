# Owner: A
"""Dataset loading, splits, pair building and room effects."""
from src.audio import MAX_SECONDS, SAMPLE_RATE, load_wav  # noqa: F401


def get_pairs(split, kind):
    """split: train | val | test. kind: speaker | style | room | content.
    Returns pairs of (wav_a, wav_b, labels) that differ in one factor."""
    raise NotImplementedError
