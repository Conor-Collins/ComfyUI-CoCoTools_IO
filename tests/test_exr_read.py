"""The audit's EXR layouts as the harness writes them, and utils/exr_read.py (T27).

The fixture generators in harness/exr_fixtures.py port the T21 audit's
make_fixtures.py and seq_audit.py. The headers pinned here are what
OpenImageIO 3.2.3 read from the audit's own files (parts, part names, data and
display windows, channels with their types in OpenImageIO's order, compression,
``cryptomatte/*`` attributes). When T27 was written the generated pixels were
the audit's bit for bit too, except where harness/exr_fixtures.py changes them
on purpose (``seq`` and ``seq_sameres`` values, the ``CryptoObject`` preview).

utils/exr_read.py is checked against OpenImageIO read directly (``read_exr``):
native channel types, both window modes, and placement of every part of every
file in the T23 design's Appendix A, plus the design's §2 E3 placement
assertions at the plane level.
"""

from __future__ import annotations

import dataclasses
import json
import struct
import tracemalloc

import numpy as np
import pytest
from harness import (
    EXR_FIXTURES,
    ExrPart,
    as_pixel_type,
    assert_bit_exact,
    beauty_values,
    crypto_object_exr,
    crypto_object_truth,
    crypto_seq_exrs,
    deep_exr,
    depth_values,
    dw_offset_exr,
    dw_overscan_exr,
    import_pack,
    import_reference,
    layers_dotted_exr,
    mixed_types_exr,
    multipart_exr,
    multipart_nobeautyfirst_exr,
    murmurhash3_32,
    object_ids,
    pattern_values,
    read_exr,
    read_exr_header,
    rgba_exr,
    seq_exrs,
    seq_sameres_exrs,
    special_values,
    uint32_only_exr,
    write_exr,
)
from harness.comfy import REPO_ROOT

DISPLAY = (0, 0, 64, 48)


def _typed(pixel_type, *names):
    return tuple((name, pixel_type) for name in names)


def _part(channels, name=None, data_window=DISPLAY, display_window=DISPLAY, cryptomatte=None):
    return {
        "name": name,
        "data_window": data_window,
        "display_window": display_window,
        "channels": channels,
        "compression": "zip",
        "deep": False,
        "cryptomatte": cryptomatte or {},
    }


RGBA_HALF = _typed("half", "R", "G", "B", "A")
RGBA_FLOAT = _typed("float", "R", "G", "B", "A")
UV = _part(_typed("float", "uv.u", "uv.v"), "uv")
BEAUTY = _part(RGBA_HALF, "beauty")
CRYPTO_MANIFEST = (
    '{"bg": "0b31652c", "obj_10": "c72d5b24", "obj_21": "c5565602", "obj_25": "493cefd6", '
    '"obj_26": "c14263f5", "obj_0": "2256ef90", "obj_4": "200a86c5", "obj_11": "1f13a7c1"}'
)
CRYPTO_OBJECT = _part(
    RGBA_FLOAT
    + _typed("float", "CryptoObject.R", "CryptoObject.G", "CryptoObject.B")
    + _typed("float", *(f"CryptoObject{level:02d}.{c}" for level in range(3) for c in "RGBA")),
    cryptomatte={
        "cryptomatte/3ae39a5/conversion": "uint32_to_float32",
        "cryptomatte/3ae39a5/hash": "MurmurHash3_32",
        "cryptomatte/3ae39a5/manifest": CRYPTO_MANIFEST,
        "cryptomatte/3ae39a5/name": "CryptoObject",
    },
)

AUDIT_HEADERS = {
    "multipart.exr": (
        BEAUTY,
        _part(_typed("float", "diffuse.R", "diffuse.G", "diffuse.B"), "diffuse", (8, 4, 32, 24)),
        _part(_typed("float", "coat.R", "coat.G", "coat.B", "spec.R", "spec.G", "spec.B"), "specular"),
        UV,
        _part(_typed("float", "Z"), "depth"),
        _part(_typed("float", "N.X", "N.Y", "N.Z", "N.W"), "normals"),
        _part(_typed("float", "R", "G", "B"), "overscan_rgb", (-8, -6, 80, 60)),
    ),
    "multipart_nobeautyfirst.exr": (UV, BEAUTY),
    "layers_dotted.exr": (
        _part(
            RGBA_FLOAT
            + _typed("float", "Z", "horizon", "width")
            + _typed("float", "CITY SCENE.AO.R", "CITY SCENE.AO.G", "CITY SCENE.AO.B")
            + _typed("float", "N.X", "N.Y", "N.Z", "P.x", "P.y", "P.z", "a.b.c.R", "a.b.c.G", "a.b.c.B", "depth.Z")
            + _typed("float", "diffuse.R", "diffuse.G", "diffuse.B", "emission.R", "emission.G", "emission.B")
            + _typed("float", "light01.R", "light01.G", "light01.B", "light02.R", "light02.G", "light02.B")
            + _typed("float", "mask.r", "mask.g", "mask.b", "motion.x", "motion.y", "motion.z", "motion.w")
            + _typed("float", "specular.R", "specular.G", "specular.B", "specular.A", "uv.u", "uv.v")
        ),
    ),
    "dw_offset.exr": (_part(RGBA_FLOAT, data_window=(10, 5, 32, 24)),),
    "dw_overscan.exr": (_part(RGBA_FLOAT, data_window=(-8, -8, 80, 64)),),
    "mixed_types.exr": (_part(RGBA_HALF + _typed("float", "Z") + _typed("uint", "objectId")),),
    "uint32_only.exr": (_part(_typed("uint", "id")),),
    "crypto_object.exr": (CRYPTO_OBJECT,),
}

SHOT = RGBA_FLOAT + _typed("float", "diffuse.R", "diffuse.G", "diffuse.B")
SPEC = _typed("float", "spec.R", "spec.G", "spec.B")


def test_every_layout_has_a_pinned_header():
    assert sorted(EXR_FIXTURES) == sorted(AUDIT_HEADERS)


@pytest.mark.parametrize("name", sorted(AUDIT_HEADERS))
def test_fixture_header_matches_the_audit_file(tmp_path, name):
    path = EXR_FIXTURES[name](tmp_path)
    assert path.name == name
    assert read_exr_header(path) == AUDIT_HEADERS[name]


def test_seq_frames_sizes_gap_and_truncated_frame(tmp_path):
    oiio = import_reference("OpenImageIO")
    sequence = seq_exrs(tmp_path)
    assert sequence.pattern == str(tmp_path / "seq" / "shot.####.exr")
    assert sorted(p.name for p in (tmp_path / "seq").iterdir()) == [f"shot.{f:04d}.exr" for f in (1, 2, 3, 4, 5, 7)]
    assert sorted(sequence.frames) == [1, 2, 3, 4, 5, 7]
    for frame in (1, 5, 7):
        assert read_exr_header(sequence.frames[frame]) == (_part(SHOT + SPEC),)
    assert read_exr_header(sequence.frames[2]) == (_part(SHOT),)
    small = (0, 0, 32, 24)
    assert read_exr_header(sequence.frames[4]) == (_part(SHOT + SPEC, data_window=small, display_window=small),)
    truncated = sequence.frames[3]
    assert truncated.stat().st_size == 400
    assert oiio.ImageInput.open(str(truncated)) is None
    oiio.geterror()  # clear OIIO's error message for the next caller


def _shot_values(frame, channel, height=48, width=64):
    """The value the seq generators write: base + 0.25 * (index in its layer) + a ramp that is 0 at (0, 0)."""
    if channel == "A":
        base, index = 1.0, 0
    else:
        layer, _, short = channel.rpartition(".")
        base, index = {"": 10.0, "diffuse": 100.0, "spec": 200.0}[layer] + frame, "RGB".index(short)
    yy, xx = np.mgrid[0:height, 0:width]
    return (base + 0.25 * index + 0.25 * (yy * width + xx) / (width * height)).astype(np.float32)


@pytest.mark.parametrize("generator", [seq_exrs, seq_sameres_exrs])
def test_seq_frame_values(tmp_path, generator):
    for frame, path in generator(tmp_path).frames.items():
        if frame == 3 and generator is seq_exrs:
            continue  # cut to 400 bytes
        pixels, channels = read_exr(path)
        height, width = pixels.shape[:2]
        for k, channel in enumerate(channels):
            assert_bit_exact(pixels[..., k], _shot_values(frame, channel, height, width), f"frame {frame} {channel}")
        # The audit's seq_audit.py measured pixel (0, 0) of R and of each layer's first channel.
        assert [pixels[0, 0, channels.index(c)] for c in ("R", "diffuse.R")] == [10 + frame, 100 + frame]
        # Every channel differs from every other, and a flip or a shift changes the image.
        assert len({pixels[0, 0, k] for k in range(len(channels))}) == len(channels)
        assert not np.any(pixels == pixels[:, ::-1])
        assert not np.any(pixels == pixels[::-1])


def test_seq_sameres_frame_2_lacks_spec(tmp_path):
    sequence = seq_sameres_exrs(tmp_path)
    assert sequence.pattern.endswith("seq_sameres/shot.####.exr")
    assert sorted(sequence.frames) == [1, 2, 3, 4, 5]
    for frame, path in sequence.frames.items():
        assert read_exr_header(path) == (_part(SHOT if frame == 2 else SHOT + SPEC),)


def test_crypto_seq_second_frame_is_the_first_shifted_right_by_5(tmp_path):
    sequence = crypto_seq_exrs(tmp_path)
    assert sequence.pattern.endswith("crypto_seq/crypto.####.exr")
    assert sorted(sequence.frames) == [1, 2]
    for path in sequence.frames.values():
        assert read_exr_header(path) == (CRYPTO_OBJECT,)
    first, second = read_exr(sequence.frames[1])[0], read_exr(sequence.frames[2])[0]
    assert_bit_exact(second, np.roll(first, 5, axis=1))
    assert_bit_exact(first, read_exr(crypto_object_exr(tmp_path))[0])


def test_mixed_types_values_are_exact(tmp_path):
    path = mixed_types_exr(tmp_path)
    as_float, channels = read_exr(path)
    as_uint, _ = read_exr(path, pixel_type="uint")
    ids = as_uint[..., channels.index("objectId")]
    assert np.array_equal(ids, object_ids())
    assert ids[0, 0] == 123456789
    assert {7, 16777217, 4294967295} <= set(np.unique(ids).tolist())
    assert_bit_exact(as_float[..., channels.index("Z")], depth_values(), "Z")
    assert_bit_exact(as_float[..., :4], as_pixel_type(beauty_values(), "half"), "RGBA")


def test_uint32_only_values_are_exact(tmp_path):
    pixels, channels = read_exr(uint32_only_exr(tmp_path), pixel_type="uint")
    assert channels == ("id",)
    assert np.array_equal(pixels[..., 0], object_ids())


def test_crypto_object_manifest_names_every_object_by_its_hash(tmp_path):
    header = read_exr_header(crypto_object_exr(tmp_path))[0]
    manifest = json.loads(header["cryptomatte"]["cryptomatte/3ae39a5/manifest"])
    truth = crypto_object_truth()
    assert manifest == {name: f"{h:08x}" for name, h in zip(truth.names, truth.hashes)}
    assert murmurhash3_32(b"hello") == 0x248BFA47  # MurmurHash3 x86_32 reference value
    assert f"{murmurhash3_32(b'CryptoObject'):08x}".startswith("3ae39a5")


def test_crypto_object_preview_is_a_pattern(tmp_path):
    pixels, channels = read_exr(crypto_object_exr(tmp_path))
    preview = pixels[..., [channels.index(f"CryptoObject.{c}") for c in "RGB"]]
    assert_bit_exact(preview, pattern_values(3))


def test_crypto_object_ranks_hold_the_truth(tmp_path):
    pixels, channels = read_exr(crypto_object_exr(tmp_path))
    truth = crypto_object_truth()
    # Each object's coverage is the sum of the coverages of the ranks holding its ID.
    plane = {name: pixels[..., k] for k, name in enumerate(channels)}
    for index, object_id in enumerate(truth.ids):
        covered = np.zeros(pixels.shape[:2], np.float32)
        for level in range(3):
            for id_channel, coverage_channel in (("R", "G"), ("B", "A")):
                ids = plane[f"CryptoObject{level:02d}.{id_channel}"]
                coverage = plane[f"CryptoObject{level:02d}.{coverage_channel}"]
                covered += np.where(ids.view(np.uint32) == object_id.view(np.uint32), coverage, 0)
        np.testing.assert_array_equal(covered, truth.coverage[index], err_msg=truth.names[index])
    # The audit measured 232 covered pixels for obj_10 in frame 1 (design §2, E10).
    assert int((truth.coverage[truth.names.index("obj_10")] > 0).sum()) == 232


def test_deep_fixture_is_deep(tmp_path):
    (header,) = read_exr_header(deep_exr(tmp_path))
    assert header["deep"]
    assert header["channels"] == _typed("float", "R", "G", "B", "A", "Z")
    assert (header["data_window"], header["display_window"], header["compression"]) == (
        (0, 0, 8, 4),
        (0, 0, 8, 4),
        "zips",
    )


# ---------------------------------------------------------------- ExrPart pixel types

MIXED_IDS = np.array([[0, 7, 16777216, 16777217], [123456789, 2**31, 4294967294, 4294967295]], np.float64)


@pytest.mark.parametrize("compression", ["zip", "none"])
def test_part_mixing_uint_with_half_and_float_keeps_every_value(tmp_path, compression):
    values = np.array([[0.5, -2.0, np.nan, np.inf], [65504.0, 1e-7, -0.0, 3.0]])
    pixels = np.dstack([values, values * 3, MIXED_IDS])
    path = write_exr(
        tmp_path / "mixed.exr",
        ExrPart(pixels, ("R", "Z", "id"), ("half", "float", "uint"), compression, origin=(-1, 2)),
    )
    (header,) = read_exr_header(path)
    assert header["channels"] == (("R", "half"), ("Z", "float"), ("id", "uint"))
    assert (header["data_window"], header["compression"]) == ((-1, 2, 4, 2), compression)
    as_float, _ = read_exr(path)
    as_uint, _ = read_exr(path, pixel_type="uint")
    assert_bit_exact(as_float[..., 0], as_pixel_type(values, "half"))
    assert_bit_exact(as_float[..., 1], (values * 3).astype(np.float32))
    assert np.array_equal(as_uint[..., 2], MIXED_IDS.astype(np.uint32))


def test_uint_part_keeps_values_above_2_to_the_24(tmp_path):
    path = write_exr(tmp_path / "ids.exr", ExrPart(MIXED_IDS[..., None].astype(np.uint32), ("id",), "uint"))
    assert np.array_equal(read_exr(path, pixel_type="uint")[0][..., 0], MIXED_IDS.astype(np.uint32))


def test_per_channel_half_and_float(tmp_path):
    pixels = beauty_values(4, 6)
    path = write_exr(tmp_path / "hf.exr", ExrPart(pixels, ("R", "G", "B", "A"), ("half", "float", "half", "float")))
    assert read_exr_header(path)[0]["channels"] == (("R", "half"), ("G", "float"), ("B", "half"), ("A", "float"))
    got = read_exr(path)[0]
    for channel, pixel_type in enumerate(("half", "float", "half", "float")):
        assert_bit_exact(got[..., channel], as_pixel_type(pixels[..., channel], pixel_type), str(channel))


@pytest.mark.parametrize("value", [-1.0, 2.0**32, 0.5, np.nan])
def test_uint_channel_rejects_values_it_cannot_hold(tmp_path, value):
    pixels = np.full((2, 2, 2), value)
    with pytest.raises(ValueError, match="uint channel"):
        write_exr(tmp_path / "bad.exr", ExrPart(pixels, ("Z", "id"), ("float", "uint")))


def test_mixed_uint_part_must_be_the_only_part(tmp_path):
    mixed = ExrPart(np.zeros((2, 2, 2)), ("Z", "id"), ("float", "uint"), name="ids")
    with pytest.raises(ValueError, match="single-part"):
        write_exr(tmp_path / "bad.exr", ExrPart(np.zeros((2, 2, 4)), name="beauty"), mixed)


def test_pixel_types_must_match_the_channels():
    with pytest.raises(ValueError, match="2 pixel types for 3 channels"):
        _ = ExrPart(np.zeros((1, 1, 3)), ("R", "G", "B"), ("half", "uint")).channel_types
    with pytest.raises(ValueError, match="unknown pixel type"):
        _ = ExrPart(np.zeros((1, 1, 1)), ("Z",), "double").channel_types


# ---------------------------------------------------------------- utils/exr_read.py


@pytest.fixture
def exr_read():
    return import_pack("utils.exr_read")


# Every file in the design's Appendix A, plus dw_offset and uint32_only: (file, union window, display window).
# A generated file is named by its generator, a committed one by its path in the repo.
PLACEMENT_FILES = {
    "multipart.exr": (multipart_exr, (-8, -6, 80, 60), DISPLAY),
    "multipart_nobeautyfirst.exr": (multipart_nobeautyfirst_exr, DISPLAY, DISPLAY),
    "layers_dotted.exr": (layers_dotted_exr, DISPLAY, DISPLAY),
    "mixed_types.exr": (mixed_types_exr, DISPLAY, DISPLAY),
    "dw_overscan.exr": (dw_overscan_exr, (-8, -8, 80, 64), DISPLAY),
    "crypto_object.exr": (crypto_object_exr, DISPLAY, DISPLAY),
    "dw_offset.exr": (dw_offset_exr, DISPLAY, DISPLAY),
    "uint32_only.exr": (uint32_only_exr, DISPLAY, DISPLAY),
    "cocotools_rhino_demo.exr": ("img/exr/cocotools_rhino_demo.exr", (0, 0, 256, 144), (0, 0, 256, 144)),
    "multichannel.exr": ("img/exr/multichannel.exr", (0, 0, 128, 128), (0, 0, 128, 128)),
    "multipart.0001.exr": ("img/exr/multipart.0001.exr", (0, 0, 2048, 1556), (0, 0, 2048, 1556)),
    "singlepart.0001.exr": ("img/exr/singlepart.0001.exr", (0, 0, 2048, 1556), (0, 0, 2048, 1556)),
    "bunny_CryptoAsset.exr": ("img/cryptomatte/bunny_CryptoAsset.exr", (0, 0, 1280, 720), (0, 0, 1280, 720)),
    "cornellBox_CryptoWildcard.0001.exr": (
        "img/cryptomatte/cornellBox_CryptoWildcard.0001.exr",
        (0, 0, 960, 540),
        (0, 0, 960, 540),
    ),
    "cornellBox_CryptoWildcard.0002.exr": (
        "img/cryptomatte/cornellBox_CryptoWildcard.0002.exr",
        (0, 0, 960, 540),
        (0, 0, 960, 540),
    ),
    "multichannel_beauty.exr": ("img/cryptomatte/multichannel_beauty.exr", (0, 0, 128, 128), (0, 0, 128, 128)),
}


def _path(source, tmp_path):
    return REPO_ROOT / source if isinstance(source, str) else source(tmp_path)


def _reference_planes(path, part_index):
    """{channel: plane over the data window} read with OpenImageIO directly: int64 for uint, float32 otherwise."""
    as_float, names = read_exr(path, part_index)
    header = read_exr_header(path)[part_index]
    as_uint = read_exr(path, part_index, "uint")[0] if any(t == "uint" for _, t in header["channels"]) else None
    return {
        name: as_uint[..., k].astype(np.int64) if pixel_type == "uint" else as_float[..., k]
        for k, (name, pixel_type) in enumerate(header["channels"])
    }


def _assert_same(actual, expected, what):
    assert actual.dtype == expected.dtype, f"{what}: dtype {actual.dtype}, expected {expected.dtype}"
    if actual.dtype == np.float32:
        assert_bit_exact(actual, expected, what)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=what)


@pytest.mark.parametrize("name", sorted(PLACEMENT_FILES))
def test_read_parts_matches_openimageio(tmp_path, exr_read, name):
    source, _, _ = PLACEMENT_FILES[name]
    path = _path(source, tmp_path)
    parts = exr_read.read_parts(path)
    for index, (part, header) in enumerate(zip(parts, read_exr_header(path), strict=True)):
        assert part.index == index
        assert part.name == header["name"]
        assert part.data_window == exr_read.Window(*header["data_window"])
        assert part.display_window == exr_read.Window(*header["display_window"])
        assert tuple((c.name, c.type) for c in part.channels) == header["channels"]
        assert {k: v for k, v in part.attributes.items() if k.startswith("cryptomatte/")} == header["cryptomatte"]


@pytest.mark.parametrize("name", sorted(PLACEMENT_FILES))
def test_union_placement_is_bit_exact(tmp_path, exr_read, name):
    """data+display: each plane is the part's data window, unchanged, at its offset in W, with 0 around it."""
    source, union, display = PLACEMENT_FILES[name]
    path = _path(source, tmp_path)
    parts = exr_read.read_parts(path)
    assert exr_read.frame_window(parts, "data+display") == exr_read.Window(*union)
    assert exr_read.frame_window(parts, "display") == exr_read.Window(*display)
    placed = exr_read.read_placed(path, "data+display")
    assert placed.window == exr_read.Window(*union)
    assert set(placed.planes) == {(part.index, channel.name) for part in parts for channel in part.channels}
    window = placed.window
    for part in parts:
        x, y = part.data_window.x - window.x, part.data_window.y - window.y
        height, width = part.data_window.height, part.data_window.width
        for channel, data in _reference_planes(path, part.index).items():
            expected = np.zeros((window.height, window.width), data.dtype)
            expected[y : y + height, x : x + width] = data
            _assert_same(placed.planes[(part.index, channel)], expected, f"part {part.index} {channel}")


@pytest.mark.parametrize("name", [name for name, (source, _, _) in PLACEMENT_FILES.items() if callable(source)])
def test_display_placement_is_the_union_cropped_to_the_display_window(tmp_path, exr_read, name):
    path = PLACEMENT_FILES[name][0](tmp_path)
    union = exr_read.read_placed(path, "data+display")
    display = exr_read.read_placed(path)  # "display" is the default
    window = display.window
    assert window == exr_read.Window(*DISPLAY)
    x, y = window.x - union.window.x, window.y - union.window.y
    assert display.planes.keys() == union.planes.keys()
    for key, plane in display.planes.items():
        _assert_same(plane, union.planes[key][y : y + window.height, x : x + window.width], str(key))


def test_native_types_mixed_part(tmp_path, exr_read):
    path = mixed_types_exr(tmp_path)
    (part,) = exr_read.read_parts(path)
    expected_types = [*((c, "half") for c in "RGBA"), ("Z", "float"), ("objectId", "uint")]
    assert [(c.name, c.type) for c in part.channels] == expected_types
    planes = exr_read.read_part(path, part)
    assert {name: str(plane.dtype) for name, plane in planes.items()} == {
        **{c: "float32" for c in "RGBAZ"},
        "objectId": "int64",
    }
    ids = planes["objectId"]
    np.testing.assert_array_equal(ids, object_ids().astype(np.int64))
    assert ids[0, 0] == 123456789
    assert {0, 7, 16777217, 4294967295} <= set(np.unique(ids).tolist())
    assert_bit_exact(planes["Z"], depth_values(), "Z")
    beauty = as_pixel_type(beauty_values(), "half")
    for k, c in enumerate("RGBA"):
        assert_bit_exact(planes[c], beauty[..., k], c)


def test_native_types_uint_only(tmp_path, exr_read):
    path = uint32_only_exr(tmp_path)
    (part,) = exr_read.read_parts(path)
    planes = exr_read.read_part(path, part)
    assert planes["id"].dtype == np.int64
    np.testing.assert_array_equal(planes["id"], object_ids().astype(np.int64))


def test_alternating_channel_types_read_in_runs(tmp_path, exr_read):
    values = np.arange(4 * 3 * 4, dtype=np.float64).reshape(4, 3, 4) * 1000003 + 0.5
    values[..., 1::2] = np.floor(values[..., 1::2]) + 16777217
    path = write_exr(tmp_path / "abcd.exr", ExrPart(values, ("a", "b", "c", "d"), ("float", "uint", "float", "uint")))
    planes = exr_read.read_part(path, exr_read.read_parts(path)[0])
    for k, name in enumerate("abcd"):
        expected = values[..., k].astype(np.int64 if k % 2 else np.float32)
        _assert_same(planes[name], expected, name)


def test_uint_plane_is_integer_zero_outside_its_data_window(tmp_path, exr_read):
    ids = np.array([[1, 16777217, 4294967295], [7, 0, 123456789]], np.uint32)[..., None]
    path = write_exr(tmp_path / "ids.exr", ExrPart(ids, ("id",), "uint", origin=(2, 1), display_window=(0, 0, 6, 4)))
    plane = exr_read.read_placed(path).planes[(0, "id")]
    expected = np.zeros((4, 6), np.int64)
    expected[1:3, 2:5] = ids[..., 0]
    _assert_same(plane, expected, "id")


def test_mip_mapped_file_reads_level_0(tmp_path, exr_read):
    oiio = import_reference("OpenImageIO")
    source = rgba_exr(tmp_path, "float")
    path = tmp_path / "mip.exr"
    assert oiio.ImageBufAlgo.make_texture(oiio.MakeTxTexture, oiio.ImageBuf(str(source)), str(path), oiio.ImageSpec())
    (part,) = exr_read.read_parts(path)
    assert part.data_window == exr_read.Window(0, 0, 40, 24)
    planes = exr_read.read_placed(path).planes
    for k, c in enumerate("RGBA"):
        assert_bit_exact(planes[(0, c)], special_values("float")[..., k], c)


# The design's §2 E3 assertions, on exr_read's planes rather than the node.


def _rgba(placed, part_index=0, channels="RGBA"):
    return np.stack([placed.planes[(part_index, c)] for c in channels], -1)


def test_e3_dw_offset_is_placed_in_the_display_window(tmp_path, exr_read):
    path = dw_offset_exr(tmp_path)
    data = read_exr(path)[0]
    placed = exr_read.read_placed(path)
    image, alpha = _rgba(placed, channels="RGB"), placed.planes[(0, "A")]
    assert image.shape == (48, 64, 3)
    assert_bit_exact(image[5, 10], data[0, 0, :3], "image[5, 10]")
    assert_bit_exact(image[0, 0], np.zeros(3, np.float32), "image[0, 0]")
    assert alpha[0, 0] == 0
    assert placed.window.as_dict() == {"x": 0, "y": 0, "width": 64, "height": 48}


def test_e3_dw_overscan_display_and_union(tmp_path, exr_read):
    path = dw_overscan_exr(tmp_path)
    data = read_exr(path)[0]
    display = _rgba(exr_read.read_placed(path, "display"), channels="RGB")
    assert display.shape == (48, 64, 3)
    assert_bit_exact(display[0, 0], data[8, 8, :3], "display[0, 0]")
    union = exr_read.read_placed(path, "data+display")
    assert union.window.as_dict() == {"x": -8, "y": -8, "width": 80, "height": 64}
    assert_bit_exact(_rgba(union), data, "union")


def test_e3_multipart_0001_views_are_placed_at_their_offsets(exr_read):
    path = REPO_ROOT / "img" / "exr" / "multipart.0001.exr"
    parts = {part.name: part for part in exr_read.read_parts(path)}
    window = exr_read.frame_window(tuple(parts.values()))
    for name, (y, x) in (("rgba_left", (245, 688)), ("rgba_right", (245, 654))):
        part = parts[name]
        planes = exr_read.read_part(path, part, window)
        layer = np.stack([planes[c] for c in "RGBA"], -1)
        assert layer.shape == (1556, 2048, 4)
        assert_bit_exact(layer[y, x], read_exr(path, part.index)[0][0, 0], f"{name}[{y}, {x}]")
    assert (parts["rgba_left"].view, parts["rgba_right"].view, parts["disparityL"].view) == ("left", "right", None)


def test_sequence_union_window_holds_a_smaller_frame(tmp_path, exr_read):
    """Frames 4 (32x24) and 5 (64x48) of seq: different display windows, one union frame (E9 at the plane level)."""
    sequence = seq_exrs(tmp_path)
    frames = [exr_read.read_parts(sequence.frames[f]) for f in (4, 5)]
    displays = [exr_read.frame_window(parts) for parts in frames]
    assert displays == [exr_read.Window(0, 0, 32, 24), exr_read.Window(0, 0, 64, 48)]
    union = exr_read.Window.union(*(exr_read.frame_window(parts, "data+display") for parts in frames))
    assert union == exr_read.Window(0, 0, 64, 48)
    placed = exr_read.read_placed(sequence.frames[4], union)
    data, channels = read_exr(sequence.frames[4])
    image = _rgba(placed, channels=channels)
    assert image.shape == (48, 64, 10)
    assert_bit_exact(image[:24, :32], data, "frame 4")
    assert not image[24:].any() and not image[:, 32:].any()


def test_deep_file_raises_an_error_naming_deep_data(tmp_path, exr_read):
    path = deep_exr(tmp_path)
    for read in (exr_read.read_parts, exr_read.read_placed):
        with pytest.raises(exr_read.DeepExrError, match="deep data") as raised:
            read(path)
        assert isinstance(raised.value, ValueError)
        assert str(path) in str(raised.value)


def test_unreadable_file_raises_os_error_naming_it(tmp_path, exr_read):
    path = seq_exrs(tmp_path).frames[3]  # cut to 400 bytes
    with pytest.raises(OSError, match="shot.0003.exr"):
        exr_read.read_parts(path)


def test_file_cut_inside_its_pixel_data_raises_os_error(tmp_path, exr_read):
    path = multipart_exr(tmp_path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) * 9 // 10])
    assert len(exr_read.read_parts(path)) == 7  # the headers are intact
    with pytest.raises(OSError, match="cannot read part"):
        exr_read.read_placed(path)


class _RecordingInput:
    """An OpenImageIO ImageInput that records (part, first row, end row, first channel, end channel) of every read.

    The rows are None for a read of the whole part.
    """

    def __init__(self, inp):
        self._inp = inp
        self.reads = []

    def __getattr__(self, name):
        return getattr(self._inp, name)

    def read_image(self, subimage, miplevel, chbegin, chend, *args):
        self.reads.append((subimage, None, None, chbegin, chend))
        return self._inp.read_image(subimage, miplevel, chbegin, chend, *args)

    def read_scanlines(self, subimage, miplevel, ybegin, yend, z, chbegin, chend, *args):
        self.reads.append((subimage, ybegin, yend, chbegin, chend))
        return self._inp.read_scanlines(subimage, miplevel, ybegin, yend, z, chbegin, chend, *args)

    def read_tiles(self, subimage, miplevel, xbegin, xend, ybegin, yend, zbegin, zend, chbegin, chend, *args):
        self.reads.append((subimage, ybegin, yend, chbegin, chend))
        return self._inp.read_tiles(subimage, miplevel, xbegin, xend, ybegin, yend, zbegin, zend, chbegin, chend, *args)


def _recorded_reads(exr_read, monkeypatch, read):
    """``read()``'s result and the reads it made, each band one row of chunks (16 rows of zip; 16x16 tiles)."""
    monkeypatch.setattr(exr_read, "READ_BYTES", 1, raising=False)  # not raising: a reader without bands fails below
    opened = []
    real_open = exr_read._open
    monkeypatch.setattr(exr_read, "_open", lambda path: opened.append(_RecordingInput(real_open(path))) or opened[-1])
    result = read()
    return result, [entry for inp in opened for entry in inp.reads]


@pytest.mark.parametrize("tile", [None, (16, 16)], ids=["scan lines", "tiles"])
@pytest.mark.parametrize("window", ["display", "data+display"])
def test_each_part_is_read_once_with_all_its_channels(tmp_path, exr_read, monkeypatch, tile, window):
    """A read decodes the chunks it touches with all the part's channels, however few it asks for (T41: one read
    per 4 channels made img/exr/multichannel.exr 10 times slower). So each read takes every channel, and every row
    is read once: bands of whole chunks, top to bottom, from the top of the data window to the last chunk holding
    rows of the window."""
    names = tuple(f"c{k:02d}" for k in range(10))
    parts = [
        ExrPart(pattern_values(10, 100, 40), names, "half", tile=tile, origin=(3, -5), display_window=(0, 0, 40, 90)),
        ExrPart(pattern_values(2, 90, 40) + 7, ("R", "G"), "float", tile=tile, display_window=(0, 0, 40, 90)),
    ]
    path = write_exr(tmp_path / "wide.exr", *parts)
    placed, reads = _recorded_reads(exr_read, monkeypatch, lambda: exr_read.read_placed(path, window))
    # Part 0's rows 91 to 94 are a chunk of their own (its chunks start at row -5), below the display window.
    part_0_bottom = 91 if window == "display" else 95
    for index, (top, bottom, channels) in enumerate([(-5, part_0_bottom, 10), (0, 90, 2)]):
        part_reads = [read[1:] for read in reads if read[0] == index]
        bands = [(begin, min(begin + 16, bottom)) for begin in range(top, bottom, 16)]
        assert part_reads == [(*band, 0, channels) for band in bands], f"part {index}"
    frame = (0, -5, 43, 100) if window == "data+display" else (0, 0, 40, 90)
    for index, part in enumerate(parts):
        for name, plane in _reference_planes(path, index).items():
            expected = _by_hand(plane, part.origin, frame)
            _assert_same(placed.planes[(index, name)], expected, f"part {index} {name}")


def _by_hand(plane, origin, frame):
    """``plane``, its top-left at file pixel ``origin``, as ``frame`` (x, y, width, height) shows it; 0 elsewhere."""
    (x, y), (fx, fy, fw, fh) = origin, frame
    rows, columns = np.arange(plane.shape[0]) + y - fy, np.arange(plane.shape[1]) + x - fx  # in the frame
    inside_rows, inside_columns = (rows >= 0) & (rows < fh), (columns >= 0) & (columns < fw)
    out = np.zeros((fh, fw), plane.dtype)
    out[np.ix_(rows[inside_rows], columns[inside_columns])] = plane[np.ix_(inside_rows, inside_columns)]
    return out


def test_part_mixing_kinds_is_read_once_per_run_of_one_kind(tmp_path, exr_read, monkeypatch):
    """uint channels are read as uint32 and the others as float32: one read per run of neighbouring channels."""
    values = np.arange(40 * 24 * 5, dtype=np.float64).reshape(40, 24, 5) * 3 + 0.5
    values[..., 3] = np.arange(40 * 24).reshape(40, 24) * 1003 + 16777217
    names, types = ("R", "G", "Z", "id", "zz"), ("half", "float", "float", "uint", "half")  # in OpenImageIO's order
    path = write_exr(tmp_path / "mixed.exr", ExrPart(values, names, types, origin=(0, 2)))
    (part,) = exr_read.read_parts(path)
    assert part.channel_names == names
    planes, reads = _recorded_reads(exr_read, monkeypatch, lambda: exr_read.read_part(path, part))
    bands = [(2, 18), (18, 34), (34, 42)]
    assert reads == [(0, *band, *run) for band in bands for run in ((0, 3), (3, 4), (4, 5))]
    for k, (name, pixel_type) in enumerate(zip(names, types)):
        stored = values[..., k].astype(np.int64) if pixel_type == "uint" else as_pixel_type(values[..., k], pixel_type)
        _assert_same(planes[name], stored.astype(np.int64 if pixel_type == "uint" else np.float32), name)


@pytest.mark.parametrize(
    ("origin", "display_window", "tile", "compression", "band_rows"),
    [
        ((0, 0), (0, 0, 128, 96), None, "zip", 16),
        ((3, -2), (0, 0, 128, 96), None, "zip", 16),
        ((-32, -24), (0, 0, 64, 48), None, "zip", 16),
        ((3, -2), (0, 0, 128, 96), (16, 16), "zip", 16),
        ((0, 0), (0, 0, 128, 96), None, "zips", 8),
        ((3, -2), (0, 0, 128, 96), None, "piz", 32),
    ],
    ids=["data window = display", "placed", "cropped to the display window", "tiled", "zips", "piz"],
)
def test_read_peak_is_the_output_plus_one_band(
    tmp_path, exr_read, monkeypatch, origin, display_window, tile, compression, band_rows
):
    """Each band's buffer is freed before the next read, so the peak is the output plus one band of about
    READ_BYTES, in whole chunks (16 scan lines of zip, 1 of zips, 32 of piz, or a row of tiles).

    Cropping makes each placed plane smaller than its share of the band; that
    is the case where a buffer kept alive during the next read raises the peak.
    Bands of a multiple of 256 scan lines, whatever the compression (T41 round
    1), held the whole part here: 12 times READ_BYTES for zips.
    """
    height, width, nchannels = 96, 128, 24
    pixels = pattern_values(nchannels, height, width)
    names = tuple(f"c{k:02d}" for k in range(nchannels))
    part = ExrPart(pixels, names, "float", compression, tile=tile, origin=origin, display_window=display_window)
    path = write_exr(tmp_path / "wide.exr", part)
    one_band = band_rows * width * nchannels * 4
    monkeypatch.setattr(exr_read, "READ_BYTES", one_band)
    # Measure from here even if tracemalloc is already on (PYTHONTRACEMALLOC, -X tracemalloc),
    # and leave the caller's tracing as it was.
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    try:
        placed = exr_read.read_placed(path)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        if not was_tracing:
            tracemalloc.stop()
    output = sum(plane.nbytes for plane in placed.planes.values())
    assert output == nchannels * display_window[2] * display_window[3] * 4
    assert peak - output <= 1.5 * one_band, f"peak {peak} = output {output} + {peak - output}; one band is {one_band}"


def _lines_per_chunk(path):
    """(chunks, scan lines per chunk) of a one-part scan-line EXR file, from its chunk table."""
    data = path.read_bytes()
    position = 8  # magic number and version
    while data[position] != 0:  # attributes: name, type, size, value; a 0 byte ends the header
        name_end = data.index(b"\0", position)
        type_end = data.index(b"\0", name_end + 1)
        (size,) = struct.unpack_from("<i", data, type_end + 1)
        position = type_end + 5 + size
    table = position + 1
    (first_chunk,) = struct.unpack_from("<Q", data, table)
    chunks = (first_chunk - table) // 8
    offsets = struct.unpack_from(f"<{chunks}Q", data, table)
    first_rows = [struct.unpack_from("<i", data, offset)[0] for offset in offsets[:2]]
    return chunks, first_rows[1] - first_rows[0]


COMPRESSIONS = tuple("none rle zips zstd zip pxr24 piz b44 b44a dwaa htj2k32 dwab htj2k256".split())


@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_scanlines_per_chunk_are_the_files_own(tmp_path, exr_read, compression):
    """The table holds the scan lines per chunk of the files OpenImageIO writes, each compression's."""
    assert sorted(exr_read.SCANLINES_PER_CHUNK) == sorted(COMPRESSIONS)
    path = write_exr(tmp_path / f"{compression}.exr", ExrPart(pattern_values(1, 600, 8), ("Y",), "half", compression))
    assert read_exr_header(path)[0]["compression"] == compression
    lines = exr_read.SCANLINES_PER_CHUNK[compression]
    assert _lines_per_chunk(path) == (-(-600 // lines), lines)
    assert exr_read.UNKNOWN_SCANLINES_PER_CHUNK % lines == 0


@pytest.mark.parametrize(
    ("compression", "rows"),
    [
        ("none", 78),
        ("zips", 78),
        ("zstd", 78),
        ("zip", 64),
        ("pxr24", 64),
        ("piz", 64),
        ("dwaa", 64),
        ("dwab", 256),
        ("htj2k256", 256),
        ("no such compression", 256),
    ],
)
def test_bands_of_a_wide_part_hold_about_read_bytes(exr_read, compression, rows):
    """A 3840-wide part of 56 channels: 78 rows of 860160 bytes are just under READ_BYTES (64 MiB). Bands are a
    multiple of the compression's scan lines per chunk, or of 256 when it is unknown; 256 rows hold 220 MB."""
    channels = tuple(exr_read.Channel(f"c{k:02d}", "half") for k in range(56))
    data = exr_read.Window(0, -7, 3840, 2160)
    part = exr_read.Part(0, None, None, data, data, channels, {"compression": compression})
    bands = list(exr_read._bands(part, 56, data))
    assert [(band.x, band.width) for band in bands] == [(0, 3840)] * len(bands)
    assert [band.y for band in bands] == list(range(-7, 2153, rows))
    assert [band.height for band in bands] == [rows] * (len(bands) - 1) + [2160 - rows * (len(bands) - 1)]
    assert rows * 3840 * 56 * 4 <= exr_read.READ_BYTES or rows == 256


@pytest.mark.parametrize("tile", [None, (16, 16)], ids=["scan lines", "tiles"])
def test_chunks_outside_the_window_are_not_read(tmp_path, exr_read, monkeypatch, tile):
    """Only the chunks holding rows of the window are read (whole chunks, counted from the top of the data window);
    a part whose data window lies outside the window is not read at all. The pixels are the same."""
    parts = [
        ExrPart(pattern_values(3, 200, 32), ("R", "G", "B"), "half", tile=tile, origin=(0, -40)),
        ExrPart(pattern_values(2, 20, 32) + 3, ("u", "v"), "float", tile=tile, origin=(0, 70)),
        ExrPart(pattern_values(2, 20, 32) + 5, ("s", "t"), "float", tile=tile, origin=(40, 10)),
    ]
    parts = [dataclasses.replace(part, display_window=(0, 0, 32, 64)) for part in parts]
    path = write_exr(tmp_path / "overscan.exr", *parts)
    placed, reads = _recorded_reads(exr_read, monkeypatch, lambda: exr_read.read_placed(path))
    assert reads == [(0, top, top + 16, 0, 3) for top in range(-8, 72, 16)]  # rows 0 to 63 lie in chunks -8 to 71
    for index, part in enumerate(parts):
        for name, plane in _reference_planes(path, index).items():
            _assert_same(placed.planes[(index, name)], _by_hand(plane, part.origin, (0, 0, 32, 64)), name)
    union, all_reads = _recorded_reads(exr_read, monkeypatch, lambda: exr_read.read_placed(path, "data+display"))
    assert {read[0] for read in all_reads} == {0, 1, 2}
    assert union.window == exr_read.Window(0, -40, 72, 200)


def test_damage_outside_the_window_is_not_read(tmp_path, exr_read):
    """A file cut inside chunks that hold no row of the window loads; read with a window holding them, it raises."""
    pixels = pattern_values(3, 200, 32)
    part = ExrPart(pixels, ("R", "G", "B"), "half", "none", display_window=(0, 0, 32, 64))
    path = write_exr(tmp_path / "cut.exr", part)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - 100 * (8 + 32 * 3 * 2)])  # rows 100 to 199 are cut
    placed = exr_read.read_placed(path)
    _assert_same(placed.planes[(0, "G")], as_pixel_type(pixels[:64, :, 1], "half").astype(np.float32), "G")
    with pytest.raises(OSError, match="cannot read part 0"):
        exr_read.read_placed(path, "data+display")


def test_damaged_tiled_part_names_the_damage(tmp_path, exr_read):
    """Reading many channels of a damaged tiled part, OpenImageIO 3.2 says only "Some tiles were missing or
    corrupted"; the error carries OpenEXR's own account, as a read of one channel gives it."""
    oiio = import_reference("OpenImageIO")
    names = tuple(f"c{k:02d}" for k in range(34))
    path = write_exr(tmp_path / "tiled.exr", ExrPart(pattern_values(34, 96, 64), names, "half", "piz", tile=(16, 16)))
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    inp = oiio.ImageInput.open(str(path))
    try:
        assert inp.read_image(0, 0, 0, 1, oiio.FLOAT) is None
        damage = inp.geterror()
    finally:
        inp.close()
    with pytest.raises(OSError, match="cannot read part 0") as raised:
        exr_read.read_placed(path)
    assert damage and damage in str(raised.value)


def test_failed_seek_raises_os_error_naming_the_file(tmp_path, exr_read, monkeypatch):
    oiio = import_reference("OpenImageIO")
    path = multipart_exr(tmp_path)

    class SecondSeekFails:
        """An ImageInput whose seek to part 1 fails with an error, as on a damaged file."""

        has_error = True

        def __init__(self):
            self._inp = oiio.ImageInput.open(str(path))

        def seek_subimage(self, subimage, miplevel):
            return subimage != 1 and self._inp.seek_subimage(subimage, miplevel)

        def spec(self):
            return self._inp.spec()

        def geterror(self):
            return "simulated seek failure"

        def close(self):
            self._inp.close()

    monkeypatch.setattr(exr_read, "_open", lambda _: SecondSeekFails())
    with pytest.raises(OSError, match="cannot read part 1 of EXR file .*multipart.exr: simulated seek failure"):
        exr_read.read_parts(path)


def test_window_mode_must_be_known(tmp_path, exr_read):
    parts = exr_read.read_parts(dw_offset_exr(tmp_path))
    with pytest.raises(ValueError, match="data\\+display"):
        exr_read.frame_window(parts, "data")
    assert exr_read.WINDOW_MODES == ("display", "data+display")
    assert exr_read.DEFAULT_WINDOW_MODE == "display"


def test_parts_with_different_display_windows_are_refused(exr_read):
    Window, Part = exr_read.Window, exr_read.Part
    parts = [Part(i, None, None, Window(0, 0, 4, 4), Window(0, 0, 4 + i, 4), ()) for i in range(2)]
    with pytest.raises(ValueError, match="different display windows"):
        exr_read.frame_window(parts)


@pytest.mark.parametrize(
    ("data_window", "rows", "columns", "source_rows", "source_columns"),
    [
        ((1, 2, 3, 2), slice(2, 4), slice(1, 4), slice(0, 2), slice(0, 3)),  # inside
        ((-2, -1, 4, 3), slice(0, 2), slice(0, 2), slice(1, 3), slice(2, 4)),  # over the top-left corner
        ((3, 3, 4, 4), slice(3, 5), slice(3, 5), slice(0, 2), slice(0, 2)),  # over the bottom-right corner
        ((-1, -1, 7, 7), slice(0, 5), slice(0, 5), slice(1, 6), slice(1, 6)),  # all around
        ((5, 0, 2, 2), slice(0, 0), slice(0, 0), slice(0, 0), slice(0, 0)),  # right of it
        ((0, -3, 2, 3), slice(0, 0), slice(0, 0), slice(0, 0), slice(0, 0)),  # above it
    ],
)
def test_place_clips_to_the_window(exr_read, data_window, rows, columns, source_rows, source_columns):
    Window = exr_read.Window
    data_window = Window(*data_window)
    plane = np.arange(1, data_window.width * data_window.height + 1, dtype=np.int64).reshape(
        data_window.height, data_window.width
    )
    out = exr_read.place(plane, data_window, Window(0, 0, 5, 5))
    expected = np.zeros((5, 5), np.int64)
    expected[rows, columns] = plane[source_rows, source_columns]
    _assert_same(out, expected, str(data_window))


def test_place_keeps_dtype_and_trailing_axes_and_copies(exr_read):
    Window = exr_read.Window
    plane = np.full((2, 2, 3), np.nan, np.float32)
    out = exr_read.place(plane, Window(1, 1, 2, 2), Window(1, 1, 2, 2))
    assert out.shape == (2, 2, 3) and out.dtype == np.float32
    assert not np.shares_memory(out, plane)
    assert_bit_exact(out, plane)
    with pytest.raises(ValueError, match="does not cover"):
        exr_read.place(plane, Window(0, 0, 3, 2), Window(0, 0, 4, 4))
