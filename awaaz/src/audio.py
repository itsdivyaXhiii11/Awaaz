# Owner: C
"""Audio input/output and vocoder. Shared constants live here; other modules import them."""

SAMPLE_RATE = 16000
MAX_SECONDS = 10


def load_wav(path):
    """Load a file as 16 kHz mono, at most MAX_SECONDS long."""
    raise NotImplementedError


def mel(wav):
    """Waveform to mel-spectrogram, using the vocoder's settings."""
    raise NotImplementedError


def vocode(mel_spec):
    """Mel-spectrogram to waveform, using the pretrained vocoder."""
    raise NotImplementedError
