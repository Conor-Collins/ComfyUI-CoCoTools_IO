"""LoadExr returns half and float channels bit for bit (T21 audit, "Verified correct").

The fixture is ``special_values``: NaN, +Inf, -Inf, -0.0, negatives, +-65504,
denormals, and alpha 0 and above 1, in a 40x24 RGBA image. Where the
compression is lossless the loader must return exactly what was written; where
it is lossy, exactly what OpenImageIO reads from the same file.
"""

from __future__ import annotations

import numpy as np
import pytest
from harness import (
    COMPRESSIONS,
    LOSSLESS_COMPRESSIONS,
    PIXEL_TYPES,
    ExrPart,
    assert_bit_exact,
    import_pack,
    named_layers_values,
    node_outputs,
    read_exr,
    rgba_exr,
    special_values,
    write_exr,
)

LOSSLESS_CASES = [
    (pixel_type, compression) for pixel_type in PIXEL_TYPES for compression in LOSSLESS_COMPRESSIONS[pixel_type]
]
LOSSY_CASES = [
    (pixel_type, compression)
    for pixel_type in PIXEL_TYPES
    for compression in COMPRESSIONS
    if compression not in LOSSLESS_COMPRESSIONS[pixel_type]
]


def _load(path):
    LoadExr = import_pack("modules.load_exr").LoadExr
    image, alpha, *_ = node_outputs(LoadExr().load_image(str(path)))
    return image[0], alpha[0]


def _assert_loads(path, expected_rgba) -> None:
    image, alpha = _load(path)
    assert_bit_exact(image, expected_rgba[..., :3], "image (RGB)")
    assert_bit_exact(alpha, expected_rgba[..., 3], "alpha")


@pytest.mark.parametrize(("pixel_type", "compression"), LOSSLESS_CASES)
def test_lossless_exr_loads_bit_exact(tmp_path, pixel_type, compression):
    _assert_loads(rgba_exr(tmp_path, pixel_type, compression), special_values(pixel_type))


@pytest.mark.parametrize(("pixel_type", "compression"), LOSSY_CASES)
def test_lossy_exr_loads_as_openimageio_reads_it(tmp_path, pixel_type, compression):
    path = rgba_exr(tmp_path, pixel_type, compression)
    _assert_loads(path, read_exr(path)[0])


@pytest.mark.parametrize("pixel_type", PIXEL_TYPES)
def test_tiled_exr_loads_bit_exact(tmp_path, pixel_type):
    _assert_loads(rgba_exr(tmp_path, pixel_type, tile=(16, 16)), special_values(pixel_type))


@pytest.mark.parametrize(
    "channels",
    [("B", "G", "R", "A"), ("A", "B", "G", "R"), ("Z", "B", "A", "R", "G"), ("depth.Z", "G", "diffuse.R", "B", "A", "R")],
    ids=lambda channels: ",".join(channels),
)
def test_rgb_and_alpha_are_picked_by_name(tmp_path, channels):
    # OpenImageIO itself moves R, G, B, A to the front when it reads an EXR, so
    # this pins what LoadExr returns, not which of the two does the reordering.
    pixels = named_layers_values()[..., : len(channels)]
    path = write_exr(tmp_path / "order.exr", ExrPart(pixels, channels, "float"))
    expected = np.stack([pixels[..., channels.index(name)] for name in "RGBA"], axis=-1)
    _assert_loads(path, expected)
