"""LoadExr returns half and float channels bit for bit (T21 audit, "Verified correct").

The fixture is ``special_values``: NaN, +Inf, -Inf, -0.0, negatives, +-65504,
denormals, and alpha 0 and above 1, in a 40x24 RGBA image. Lossy compressions
are left out: what they store differs from what was written.
"""

from __future__ import annotations

import pytest
from harness import (
    LOSSLESS_COMPRESSIONS,
    PIXEL_TYPES,
    assert_bit_exact,
    import_pack,
    node_outputs,
    rgba_exr,
    special_values,
)

LOSSLESS_CASES = [
    (pixel_type, compression) for pixel_type in PIXEL_TYPES for compression in LOSSLESS_COMPRESSIONS[pixel_type]
]


def _assert_loads_exactly(path, pixel_type: str) -> None:
    LoadExr = import_pack("modules.load_exr").LoadExr
    image, alpha, *_ = node_outputs(LoadExr().load_image(str(path)))
    expected = special_values(pixel_type)
    assert_bit_exact(image[0], expected[..., :3], "image (RGB)")
    assert_bit_exact(alpha[0], expected[..., 3], "alpha")


@pytest.mark.parametrize(("pixel_type", "compression"), LOSSLESS_CASES)
def test_lossless_exr_loads_bit_exact(tmp_path, pixel_type, compression):
    _assert_loads_exactly(rgba_exr(tmp_path, pixel_type, compression), pixel_type)


@pytest.mark.parametrize("pixel_type", PIXEL_TYPES)
def test_tiled_exr_loads_bit_exact(tmp_path, pixel_type):
    _assert_loads_exactly(rgba_exr(tmp_path, pixel_type, tile=(16, 16)), pixel_type)
