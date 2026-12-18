"""Interface check. Owner: B."""
from src import model


def test_encode_decode_exist():
    assert callable(model.encode)
    assert callable(model.decode)
