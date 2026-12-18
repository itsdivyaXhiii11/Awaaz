# Owner: A
"""Leakage probes: train a probe for every factor on every code."""
from src.model import encode  # noqa: F401


def run_probes(codes, labels):
    """Returns the probe matrix (factor by code)."""
    raise NotImplementedError
