"""Interface check. Owner: C."""
from src import audio


def test_audio_functions_exist():
    for name in ("load_wav", "mel", "vocode"):
        assert callable(getattr(audio, name))
