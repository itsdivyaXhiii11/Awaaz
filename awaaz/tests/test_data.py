"""Interface check. Owner: A."""
from src import data


def test_get_pairs_exists():
    assert callable(data.get_pairs)
