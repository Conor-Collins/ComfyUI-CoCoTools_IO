"""Checks of the test harness itself: stubs, colour reference, EXR builders, the gate switch."""

from __future__ import annotations

import numpy as np
import pytest
from harness import (
    COLOURSPACES,
    COMPRESSIONS,
    LOSSLESS_COMPRESSIONS,
    NAMED_LAYER_CHANNELS,
    PIXEL_TYPES,
    ExrPart,
    assert_bit_exact,
    compression_exrs,
    import_pack,
    import_reference,
    named_layers_exr,
    named_layers_values,
    read_exr,
    reference_convert,
    rgba_exr,
    special_values,
    write_exr,
)
from harness.comfy import REPO_ROOT
from harness.refs import REQUIRE_REFS_ENV

PACK_MODULES = sorted(
    f"{folder}.{path.stem}"
    for folder in ("modules", "utils")
    for path in (REPO_ROOT / folder).glob("*.py")
    if path.stem != "__init__"
)


@pytest.mark.parametrize("name", PACK_MODULES)
def test_pack_module_imports_without_comfyui(name):
    assert import_pack(name).__name__ == f"cocotools.{name}"


def test_reference_table_covers_every_node_option():
    ColorspaceNode = import_pack("modules.colorspace").ColorspaceNode
    assert list(COLOURSPACES) == ColorspaceNode.available_colorspaces


KNOWN_VALUES = [
    # Values the T21 audit quotes from OCIO (REPORT.md C2, C5).
    ("ACEScg", "sRGB Linear", (0.0, 1.0, 0.0), (-0.622, 1.141, -0.129)),
    ("Rec.2020 Linear", "Rec.2020", (0.18, 0.18, 0.18), (0.4088, 0.4088, 0.4088)),
    # Published curve values: sRGB, ACEScct and ACEScc encodings of 0.18.
    ("sRGB Linear", "sRGB", (0.18, 0.18, 0.18), (0.46135613,) * 3),
    ("ACEScg", "ACEScct", (0.18, 0.18, 0.18), (0.41358840,) * 3),
    ("ACEScg", "ACEScc", (0.18, 0.18, 0.18), (0.41358840,) * 3),
    ("ACES2065-1", "Raw", (0.5, -1.0, 100.0), (0.5, -1.0, 100.0)),
]


@pytest.mark.parametrize(
    ("src", "dst", "rgb", "expected"), KNOWN_VALUES, ids=[f"{src} -> {dst}" for src, dst, *_ in KNOWN_VALUES]
)
def test_reference_convert_known_values(src, dst, rgb, expected):
    got = reference_convert(src, dst, np.array([rgb], dtype=np.float32))[0]
    np.testing.assert_allclose(got, expected, atol=5e-4)


@pytest.mark.parametrize(
    ("pixel_type", "compression"),
    [(pixel_type, compression) for pixel_type in PIXEL_TYPES for compression in LOSSLESS_COMPRESSIONS[pixel_type]],
)
def test_lossless_fixture_reads_back_exactly(tmp_path, pixel_type, compression):
    pixels, channels = read_exr(rgba_exr(tmp_path, pixel_type, compression))
    assert channels == ("R", "G", "B", "A")
    assert_bit_exact(pixels, special_values(pixel_type))


@pytest.mark.parametrize("pixel_type", PIXEL_TYPES)
def test_compression_fixtures_cover_every_compression(tmp_path, pixel_type):
    # write_exr checks each file's header holds the compression asked for.
    paths = compression_exrs(tmp_path, pixel_type)
    assert sorted(paths) == sorted(COMPRESSIONS)
    for path in paths.values():
        assert read_exr(path)[0].shape == special_values(pixel_type).shape


def test_named_layers_fixture_reads_back_exactly(tmp_path):
    pixels, channels = read_exr(named_layers_exr(tmp_path))
    order = [channels.index(name) for name in NAMED_LAYER_CHANNELS]
    assert sorted(channels) == sorted(NAMED_LAYER_CHANNELS)
    assert_bit_exact(pixels[..., order], named_layers_values())


def test_multipart_fixture_reads_back_exactly(tmp_path):
    beauty = special_values("half")
    depth = named_layers_values(12, 16)[..., :1]  # smaller data window, placed inside the beauty's
    path = write_exr(
        tmp_path / "multipart.exr",
        ExrPart(beauty, name="beauty"),
        ExrPart(depth, ("Z",), "float", name="depth", origin=(8, 4), display_window=(0, 0, *beauty.shape[1::-1])),
    )
    assert_bit_exact(read_exr(path, 0)[0], beauty)
    assert_bit_exact(read_exr(path, 1)[0], depth)


def test_missing_reference_skips_by_default(monkeypatch):
    monkeypatch.delenv(REQUIRE_REFS_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception):
        import_reference("cocotools_no_such_reference_library")


def test_missing_reference_fails_when_required(monkeypatch):
    monkeypatch.setenv(REQUIRE_REFS_ENV, "1")
    with pytest.raises(pytest.fail.Exception):
        import_reference("cocotools_no_such_reference_library")
