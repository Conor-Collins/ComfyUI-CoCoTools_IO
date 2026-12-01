"""The Saver's EXR output, read back with OpenImageIO (T21 audit, "Verified correct").

- At its default settings (only ``file_type="exr"`` given) it stores float32
  bit for bit.
- With ``bit_depth="16"`` it stores exactly ``np.float16`` rounding of the
  input, for inputs within +-65504. Larger values overflow to Inf without a
  warning, which is defect E13, so they are not tested here.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from harness import assert_bit_exact, import_pack, read_exr, special_values

HALF_MAX = 65504.0


def _save_and_read(tmp_path, source: np.ndarray, **settings):
    SaverNode = import_pack("modules.saver").SaverNode
    result = SaverNode().save_images(
        images=torch.from_numpy(source[None]), file_path=str(tmp_path), filename="saved", file_type="exr", **settings
    )
    (saved,) = result["ui"]["saved_files"]
    return read_exr(saved["fullPath"])


def _within_half_range() -> np.ndarray:
    """special_values("float") with NaN, +-Inf and |x| > 65504 replaced, plus half rounding cases in row 2."""
    image = special_values("float")
    image[~np.isfinite(image) | (np.abs(image) > HALF_MAX)] = 0.25
    cases = [
        1 + 2**-11, 1 + 3 * 2**-11, 2049.0, 2051.0, -2051.0,  # ties: to even
        2**-25, 3 * 2**-25, -(2**-25), 1e-40,  # half denormals, and below them
        HALF_MAX, -HALF_MAX, 65503.99, 0.1, 1 / 3,
    ]  # fmt: skip
    image[2, : len(cases), 0] = cases
    return image


@pytest.mark.parametrize("channels", ["RGB", "RGBA"])
def test_default_exr_round_trips_float32(tmp_path, channels):
    source = special_values("float")[..., : len(channels)].copy()
    pixels, names = _save_and_read(tmp_path, source)
    assert names == tuple(channels)
    assert_bit_exact(pixels, source, "saved EXR read back")


@pytest.mark.parametrize("channels", ["RGB", "RGBA"])
def test_half_exr_equals_float16_rounding(tmp_path, channels):
    source = _within_half_range()[..., : len(channels)].copy()
    pixels, names = _save_and_read(tmp_path, source, bit_depth="16")
    assert names == tuple(channels)
    assert_bit_exact(pixels, source.astype(np.float16).astype(np.float32), "saved half EXR read back")
