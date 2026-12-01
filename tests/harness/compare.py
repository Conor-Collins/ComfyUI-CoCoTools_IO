"""Comparisons that report where values differ."""

from __future__ import annotations

import numpy as np


def _numpy(values) -> np.ndarray:
    if hasattr(values, "detach"):  # torch tensor
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def assert_bit_exact(actual, expected, what: str = "values") -> None:
    """Assert two float32 arrays (or tensors) hold the same bits: NaN, -0.0 and denormals included."""
    actual, expected = _numpy(actual), _numpy(expected)
    assert actual.dtype == np.float32, f"{what}: dtype is {actual.dtype}, expected float32"
    assert expected.dtype == np.float32, f"{what}: expected values must be float32, got {expected.dtype}"
    assert actual.shape == expected.shape, f"{what}: shape is {actual.shape}, expected {expected.shape}"
    differ = np.argwhere(actual.view(np.uint32) != expected.view(np.uint32))
    if differ.size:
        first = tuple(int(i) for i in differ[0])
        raise AssertionError(
            f"{what}: {len(differ)} of {actual.size} values differ bit for bit; "
            f"first at {first}: got {actual[first]!r}, expected {expected[first]!r}"
        )
