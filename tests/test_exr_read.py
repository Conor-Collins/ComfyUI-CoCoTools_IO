"""The audit's EXR layouts as the harness writes them (T27).

The fixture generators in harness/exr_fixtures.py port the T21 audit's
make_fixtures.py and seq_audit.py. The headers pinned here are what
OpenImageIO 3.2.3 read from the audit's own files (parts, part names, data and
display windows, channels with their types in OpenImageIO's order, compression,
``cryptomatte/*`` attributes). When T27 was written the generated pixels were
the audit's bit for bit too, except where harness/exr_fixtures.py changes them
on purpose (``seq`` and ``seq_sameres`` values, the ``CryptoObject`` preview).
"""

from __future__ import annotations

import json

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
    import_reference,
    mixed_types_exr,
    murmurhash3_32,
    object_ids,
    pattern_values,
    read_exr,
    read_exr_header,
    seq_exrs,
    seq_sameres_exrs,
    uint32_only_exr,
    write_exr,
)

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
