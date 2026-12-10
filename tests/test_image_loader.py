"""ImageLoader ("CoCo Loader") returns the samples stored in PNG and TIFF files (T26; audit C15-C18).

With ``normalize`` off, an integer sample loads as value / the maximum of its
type (a signed type: its positive maximum) and a float sample loads as stored,
bit for bit. Colour is never multiplied or divided by alpha; the mask is alpha.

Fixtures are written into ``tmp_path``. TIFFs come from tifffile. PNGs come
from ``write_png`` below, which writes the samples' bytes unfiltered into one
IDAT chunk and then checks that OpenCV reads back exactly those samples.
TIFFs of 10, 12, 14 and 24 bits come from ``write_packed_tiff``, which
tifffile cannot write without imagecodecs; ``test_packed_tiff_fixture_*``
checks it against tifffile and Pillow. The node reads 16-bit PNGs and TIFFs
that are not 8-bit unsigned with OpenImageIO (64-bit float TIFFs with
tifffile), and every other file with Pillow. Where the node and the fixture
use the same library, it only writes or only reads.

A file the node cannot read exactly must raise ValueError naming the file,
never load other samples.
"""

from __future__ import annotations

import importlib.util
import struct
import zlib
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
import torch
from harness import assert_bit_exact, import_pack, import_reference, node_outputs, special_values
from PIL import Image, ImageOps

REPO_IMG = Path(__file__).resolve().parents[1] / "img"
RNG = np.random.default_rng(26)


def loader():
    return import_pack("modules.image_loader").ImageLoader()


def load(path, **kwargs):
    """(image [H, W, 3], mask [H, W], metadata) for one file, batch dimension checked and removed."""
    image, mask, metadata = node_outputs(loader().load_regular_image(str(path), **kwargs))
    assert image.ndim == 4 and image.shape[0] == 1 and image.shape[-1] == 3, image.shape
    assert mask.shape == (1, *image.shape[1:3]), (mask.shape, image.shape)
    return image[0], mask[0], metadata


# ---- expected values -------------------------------------------------------


def _nearest_float32(value: Fraction) -> np.float32:
    """The float32 nearest to an exact rational."""
    guess = np.float32(float(value))
    candidates = (np.nextafter(guess, np.float32(-np.inf)), guess, np.nextafter(guess, np.float32(np.inf)))
    return min(candidates, key=lambda c: abs(Fraction(float(c)) - value))


def expected_float(stored: np.ndarray) -> np.ndarray:
    """What the node must return for stored samples: value / type maximum as the nearest float32; floats as stored."""
    if stored.dtype.kind == "f":
        return stored.astype(np.float32)
    maximum = np.iinfo(stored.dtype).max
    if stored.dtype.itemsize <= 2:
        # Both operands are exact in float32, so IEEE division rounds the true quotient once.
        return stored.astype(np.float32) / np.float32(maximum)
    codes, where = np.unique(stored, return_inverse=True)
    table = np.array([_nearest_float32(Fraction(int(code), maximum)) for code in codes], dtype=np.float32)
    return table[where].reshape(stored.shape)


def expected_rgb_and_mask(stored: np.ndarray, has_alpha: bool):
    """Split stored (H, W, C) samples into the node's image (grey repeated to RGB) and mask."""
    values = expected_float(stored)
    colour = values[..., :-1] if has_alpha else values
    if colour.shape[-1] == 1:
        colour = np.repeat(colour, 3, axis=-1)
    mask = values[..., -1] if has_alpha else np.ones(values.shape[:2], dtype=np.float32)
    return colour, mask


def assert_loads_stored(path, stored: np.ndarray, has_alpha: bool) -> None:
    image, mask, _ = load(path, normalize=False)
    colour, alpha = expected_rgb_and_mask(stored, has_alpha)
    assert_bit_exact(image, colour, "image")
    assert_bit_exact(mask, alpha, "mask")


def every_code(dtype, channels: int) -> np.ndarray:
    """(H, W, channels) samples where each channel holds every code of an 8- or 16-bit type once, shuffled."""
    count = np.iinfo(dtype).max + 1
    side = int(np.sqrt(count))
    planes = [RNG.permutation(count).astype(dtype).reshape(side, side) for _ in range(channels)]
    return np.stack(planes, axis=-1)


# ---- writers ---------------------------------------------------------------

PNG_COLOUR_TYPES = {1: 0, 2: 4, 3: 2, 4: 6}  # channels -> grey, grey+alpha, RGB, RGBA


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _read_png_with_opencv(path: Path, channels: int) -> np.ndarray:
    samples = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    samples = samples.reshape(samples.shape[0], samples.shape[1], -1)
    if samples.shape[-1] >= 3:
        samples = np.concatenate([samples[..., 2::-1], samples[..., 3:]], axis=-1)  # BGR(A) -> RGB(A)
    if channels == 2:  # OpenCV expands grey+alpha to four channels
        assert np.array_equal(samples[..., 0], samples[..., 1]) and np.array_equal(samples[..., 0], samples[..., 2])
        return samples[..., [0, 3]]
    return samples[..., :channels]  # OpenCV adds alpha for a tRNS chunk


def write_png(path: Path, stored: np.ndarray, extra_chunks=(), trailing_chunks=()) -> Path:
    """Write (H, W, C) uint8 or uint16 samples as a PNG holding exactly those samples.

    ``extra_chunks`` go before IDAT and ``trailing_chunks`` after it, as (type, data) pairs.
    """
    stored = stored.reshape(stored.shape[0], stored.shape[1], -1)
    height, width, channels = stored.shape
    bit_depth = {np.dtype(np.uint8): 8, np.dtype(np.uint16): 16}[stored.dtype]
    rows = stored.astype(">u2" if bit_depth == 16 else "u1").reshape(height, width * channels)
    raw = b"".join(b"\x00" + row.tobytes() for row in rows)  # filter type 0: the bytes as they are
    header = struct.pack(">IIBBBBB", width, height, bit_depth, PNG_COLOUR_TYPES[channels], 0, 0, 0)
    chunks = [
        _png_chunk(b"IHDR", header),
        *(_png_chunk(kind, data) for kind, data in extra_chunks),
        _png_chunk(b"IDAT", zlib.compress(raw)),
        *(_png_chunk(kind, data) for kind, data in trailing_chunks),
        _png_chunk(b"IEND", b""),
    ]
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(chunks))
    read_back = _read_png_with_opencv(path, channels)
    assert read_back.dtype == stored.dtype and np.array_equal(read_back, stored), "PNG writer: OpenCV reads other samples"
    return path


def write_tiff(path: Path, stored: np.ndarray, orientation: int | None = None, **options) -> Path:
    """Write (H, W) or (H, W, C) samples as a TIFF; a second or fourth channel is unassociated alpha.

    ``options`` go to tifffile.imwrite (tile, byteorder, compression, planarconfig).
    """
    channels = 1 if stored.ndim == 2 else stored.shape[-1]
    photometric = "rgb" if channels >= 3 else "minisblack"
    extrasamples = ["unassalpha"] if channels in (2, 4) else None
    extratags = [(274, "H", 1, orientation, True)] if orientation else []
    if options.get("planarconfig") == "separate":
        stored = np.moveaxis(stored, -1, 0)
    tifffile.imwrite(
        path, stored, photometric=photometric, extrasamples=extrasamples, extratags=extratags, **options
    )
    return path


def write_packed_tiff(
    path: Path,
    codes: np.ndarray,
    bits: int,
    sampleformat: int = 1,
    byteorder: str = "<",
    photometric: int = 1,
    compression: int = 1,
    strip: bytes | None = None,
    samples_per_pixel: int = 1,
) -> Path:
    """A greyscale TIFF with one strip of (H, W) codes packed MSB first at ``bits`` bits.

    Each row starts on a byte, as TIFF requires. ``sampleformat`` 1 is unsigned, 2 signed (codes are
    two's complement bit patterns), 3 float (codes are the float's bits). ``byteorder`` "<" writes an
    II file and ">" an MM file; the strip is the same bytes in both. ``strip`` replaces the packed codes
    for another ``compression``, and may hold ``samples_per_pixel`` samples a pixel.
    """
    codes = np.asarray(codes, dtype=np.uint64)
    height, width = codes.shape
    if strip is None:
        shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
        strip = b"".join(
            np.packbits(((row[:, None] >> shifts) & np.uint64(1)).astype(np.uint8).ravel()).tobytes() for row in codes
        )
    tags = [  # (tag, type 3 SHORT or 4 LONG, value); one value each
        (256, 4, width), (257, 4, height), (258, 3, bits), (259, 3, compression), (262, 3, photometric),
        (273, 4, None), (277, 3, samples_per_pixel), (278, 4, height), (279, 4, len(strip)), (284, 3, 1), (339, 3, sampleformat),
    ]  # fmt: skip
    strip_offset = 8 + 2 + 12 * len(tags) + 4
    ifd = struct.pack(byteorder + "H", len(tags))
    for tag, kind, value in tags:
        value = strip_offset if value is None else value
        field = struct.pack(byteorder + "HH", value, 0) if kind == 3 else struct.pack(byteorder + "I", value)
        ifd += struct.pack(byteorder + "HHI", tag, kind, 1) + field
    magic = b"II*\x00" if byteorder == "<" else b"MM\x00*"
    path.write_bytes(magic + struct.pack(byteorder + "I", 8) + ifd + struct.pack(byteorder + "I", 0) + strip)
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        assert tiff.byteorder == byteorder
        assert (page.imagelength, page.imagewidth, page.samplesperpixel) == (height, width, samples_per_pixel)
        assert (page.bitspersample, int(page.sampleformat)) == (bits, sampleformat)
        assert (int(page.photometric), int(page.compression)) == (photometric, compression)
    return path


def exif_chunk(orientation: int) -> tuple[bytes, bytes]:
    exif = Image.Exif()
    exif[0x0112] = orientation
    payload = exif.tobytes()
    return b"eXIf", payload.removeprefix(b"Exif\x00\x00")


# ---- C15, and 8-bit unchanged: integer PNG and TIFF ------------------------

LAYOUTS = {"grey": (1, False), "grey_alpha": (2, True), "rgb": (3, False), "rgba": (4, True)}


@pytest.mark.parametrize("layout", ["grey", "grey_alpha", "rgb", "rgba"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
def test_png_loads_every_code_exactly(tmp_path, dtype, layout):
    channels, has_alpha = LAYOUTS[layout]
    stored = every_code(dtype, channels)
    assert_loads_stored(write_png(tmp_path / f"{layout}.png", stored), stored, has_alpha)


@pytest.mark.parametrize("layout", ["grey", "grey_alpha", "rgb", "rgba"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
def test_tiff_loads_every_code_exactly(tmp_path, dtype, layout):
    channels, has_alpha = LAYOUTS[layout]
    stored = every_code(dtype, channels)
    path = write_tiff(tmp_path / f"{layout}.tif", stored if channels > 1 else stored[..., 0])
    assert_loads_stored(path, stored, has_alpha)


# ---- C17: 32-bit and signed integer TIFF -----------------------------------

INTEGER_TIFF_CODES = {
    # 2**24 + 1 and its neighbours are not exact in float32: a float32 division of them is off by one step.
    np.uint32: [0, 1, 2, 251, 2**24 - 1, 2**24 + 1, 2**24 + 3, 123456789, 2**31 - 1, 2**31, 2**31 + 1, 2**32 - 2, 2**32 - 1],
    np.int32: [-(2**31), -(2**31) + 1, -(2**24) - 1, -1, 0, 1, 251, 2**24 + 1, 2**24 + 3, 987654321, 2**31 - 2, 2**31 - 1],
    np.int16: [-32768, -32767, -1, 0, 1, 251, 16384, 32766, 32767],
    np.int8: [-128, -127, -1, 0, 1, 25, 64, 126, 127],
}  # fmt: skip


@pytest.mark.parametrize("dtype", list(INTEGER_TIFF_CODES), ids=lambda d: np.dtype(d).name)
def test_integer_tiff_loads_over_its_type_maximum(tmp_path, dtype):
    codes = np.array(INTEGER_TIFF_CODES[dtype], dtype=dtype)
    grey = np.stack([codes, codes[::-1]])  # (2, N)
    assert_loads_stored(write_tiff(tmp_path / "grey.tif", grey), grey[..., None], has_alpha=False)
    rgb = np.stack([np.roll(grey, shift, axis=1) for shift in range(3)], axis=-1)
    assert_loads_stored(write_tiff(tmp_path / "rgb.tif", rgb), rgb, has_alpha=False)


def test_repo_int32_tiff_loads_by_its_sample_format():
    """img/tiff/pencils_32bit_gray.tiff holds signed 32-bit samples 2..251: it loads as value / (2**31 - 1)."""
    path = REPO_IMG / "tiff" / "pencils_32bit_gray.tiff"
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        assert (page.dtype, page.bitspersample, int(page.sampleformat)) == (np.dtype(np.int32), 32, 2)
        stored = page.asarray()
    assert (stored.min(), stored.max()) == (2, 251)
    assert_loads_stored(path, stored[..., None], has_alpha=False)


# ---- C18: float TIFF -------------------------------------------------------


@pytest.mark.parametrize("layout", ["grey", "rgb", "rgba"])
def test_float_tiff_loads_bit_exact(tmp_path, layout):
    """Values above 1, below 0, NaN, +-Inf, -0.0 and float32 denormals come back as stored."""
    values = special_values("float")
    stored = {"grey": values[..., 0], "rgb": values[..., :3], "rgba": values}[layout]
    assert np.isnan(stored).any() and (stored > 1).any() and (stored < 0).any()
    path = write_tiff(tmp_path / f"{layout}.tif", stored)
    assert_loads_stored(path, stored.reshape(*stored.shape[:2], -1), has_alpha=layout == "rgba")


def test_half_tiff_loads_as_stored(tmp_path):
    stored = special_values("half")[..., :3].astype(np.float16)
    assert_loads_stored(write_tiff(tmp_path / "half.tif", stored), stored, has_alpha=False)


FLOAT64_VALUES = [0.1, 3.0, -2.0, np.nan, 1e10, -1e-3, 65504.5, 1 / 3]  # above 1, below 0, NaN; none denormal

FLOAT64_LAYOUTS = {
    # OpenImageIO 3.2.3 reads one-row and tiled float64 TIFFs as zeros or denormals.
    "grey_one_row": ((1, 8), {}),
    "rgb_one_row": ((1, 8, 3), {}),
    "grey_tiled": ((5, 7), {"tile": (16, 16)}),
    "rgb_tiled_big_endian": ((5, 7, 3), {"tile": (16, 16), "byteorder": ">"}),
    "rgb_planar_zlib": ((5, 7, 3), {"planarconfig": "separate", "compression": "zlib"}),
    "grey_strips": ((6, 8), {"rowsperstrip": 2}),
}


@pytest.mark.parametrize("layout", list(FLOAT64_LAYOUTS))
def test_float64_tiff_loads_as_nearest_float32(tmp_path, layout):
    shape, options = FLOAT64_LAYOUTS[layout]
    stored = np.resize(np.array(FLOAT64_VALUES), int(np.prod(shape))).reshape(shape)
    path = write_tiff(tmp_path / f"{layout}.tif", stored, **options)
    written = tifffile.imread(path)
    if options.get("planarconfig") == "separate":
        written = np.moveaxis(written, 0, -1)
    assert np.array_equal(written, stored, equal_nan=True)
    assert_loads_stored(path, stored.reshape(*shape[:2], -1), has_alpha=False)


def test_float64_tiff_that_tifffile_cannot_decode_raises(tmp_path):
    """LZW needs imagecodecs, which requirements.txt does not list: without it the load fails, naming the file."""
    oiio = import_reference("OpenImageIO")
    stored = np.array([FLOAT64_VALUES])
    path = tmp_path / "lzw_float64.tif"
    spec = oiio.ImageSpec(stored.shape[1], 1, 1, oiio.DOUBLE)
    spec.attribute("compression", "lzw")
    out = oiio.ImageOutput.create(str(path))
    assert out.open(str(path), spec) and out.write_image(stored), out.geterror()
    out.close()
    if importlib.util.find_spec("imagecodecs") is not None:
        assert_loads_stored(path, stored[..., None], has_alpha=False)
        return
    with pytest.raises(ValueError, match="imagecodecs") as error:
        load(path, normalize=False)
    assert str(path) in str(error.value)


# ---- packed integer TIFF (10, 12, 14, 24 bits) -----------------------------


def test_packed_tiff_fixture_holds_its_codes(tmp_path):
    """write_packed_tiff is right at 8 bits (tifffile reads it) and at 12 bits (Pillow reads 12-bit codes raw)."""
    codes8 = RNG.integers(0, 256, (3, 7))
    assert np.array_equal(tifffile.imread(write_packed_tiff(tmp_path / "p8.tif", codes8, 8)), codes8)
    codes12 = RNG.integers(0, 4096, (3, 7))
    with Image.open(write_packed_tiff(tmp_path / "p12.tif", codes12, 12)) as image:
        assert np.array_equal(np.asarray(image), codes12)


@pytest.mark.parametrize("byteorder", ["<", ">"], ids=["II", "MM"])
@pytest.mark.parametrize("bits", [10, 12, 14])
def test_packed_unsigned_tiff_loads_code_over_its_maximum(tmp_path, bits, byteorder):
    """OpenImageIO widens the codes to 16 bits; the node returns code / (2**bits - 1) all the same.

    Packed codes are a bit stream, so the same strip bytes give the same codes in II and MM files.
    """
    maximum = 2**bits - 1
    codes = RNG.permutation(maximum + 1).reshape(-1, 256)
    path = write_packed_tiff(tmp_path / f"p{bits}.tif", codes, bits, byteorder=byteorder)
    image, _, metadata = load(path, normalize=False)
    # Codes and maximum are exact in float32, so float32 division gives the nearest float32.
    expected = codes.astype(np.float32) / np.float32(maximum)
    assert_bit_exact(image, np.repeat(expected[..., None], 3, axis=-1), "image")
    assert f"'bit_depth': {bits}" in metadata


PACKED_TIFFS_THAT_RAISE = {
    # OpenImageIO 3.2.3 reads 12-bit signed -1 as -1/32767 of full scale and 24-bit float 1.0 as 2.000015.
    "12bit_signed": (12, 2, "<", "12-bit signed"),
    "24bit_float": (24, 3, "<", "24-bit float"),
    # The same strip bytes 01 02 03 give code 66051 in an II file and 197121 in an MM file.
    "24bit_unsigned_II": (24, 1, "<", "24-bit integer samples as different codes"),
    "24bit_unsigned_MM": (24, 1, ">", "24-bit integer samples as different codes"),
}


@pytest.mark.parametrize("case", list(PACKED_TIFFS_THAT_RAISE))
def test_packed_tiff_openimageio_misreads_raises(tmp_path, case):
    bits, sampleformat, byteorder, what = PACKED_TIFFS_THAT_RAISE[case]
    codes = np.array([[0, 1, 2**(bits - 1) - 1, 2**(bits - 1), 2**bits - 1]])
    path = write_packed_tiff(tmp_path / "packed.tif", codes, bits, sampleformat, byteorder)
    with pytest.raises(ValueError, match=what) as error:
        load(path, normalize=False)
    assert str(path) in str(error.value)


def _sgilog_strip(words, word_bytes: int) -> bytes:
    """SGILOG compression of one row: byte planes from high to low, each as literal runs of up to 127 bytes."""
    strip = b""
    for row in words:
        for shift in range(8 * (word_bytes - 1), -1, -8):
            plane = bytes((int(word) >> shift) & 0xFF for word in row)
            strip += b"".join(bytes([len(plane[i : i + 127])]) + plane[i : i + 127] for i in range(0, len(plane), 127))
    return strip


SGILOG_TIFFS = {
    # OpenImageIO 3.2.3 opens the 16-bit ones as tone-mapped 8-bit (left to Pillow, which refuses them)
    # and refuses the 32-bit one.
    "LogL_16bit": (32844, 16, 2, [[0x4000, 0x4080, 0x3F00, 0x5000]]),
    "LogL_32bit_float": (32844, 32, 3, [[0x4000, 0x4080, 0x3F00, 0x5000]]),
    "LogLuv_16bit": (32845, 16, 2, [[(0x4000 << 16) | (88 << 8) | 192, (0x4400 << 16) | (70 << 8) | 180]]),
}


@pytest.mark.parametrize("case", list(SGILOG_TIFFS))
def test_sgilog_tiff_raises_saying_what_it_is(tmp_path, case):
    photometric, bits, sampleformat, words = SGILOG_TIFFS[case]
    word_bytes, samples = (2, 1) if photometric == 32844 else (4, 3)  # LogLuv: one 32-bit word for X, Y, Z
    path = write_packed_tiff(
        tmp_path / "sgilog.tif", np.zeros((1, len(words[0]))), bits, sampleformat, photometric=photometric,
        compression=34676, strip=_sgilog_strip(words, word_bytes), samples_per_pixel=samples,
    )  # fmt: skip
    with pytest.raises(ValueError, match=f"SGILOG {case.split('_')[0]} TIFF") as error:
        load(path, normalize=False)
    assert str(path) in str(error.value)


# ---- files OpenImageIO rejects ---------------------------------------------


def _assert_rejected_naming_openimageio(path, reason: str) -> None:
    oiio = import_reference("OpenImageIO")
    oiio.geterror()  # start with no pending error
    with pytest.raises(ValueError, match="OpenImageIO cannot read") as error:
        load(path, normalize=False)
    assert str(path) in str(error.value) and reason in str(error.value)
    assert oiio.geterror() == "", "the node left an OpenImageIO error pending"


def test_16bit_png_openimageio_rejects_is_not_cut_to_8_bits(tmp_path):
    """A 16-bit PNG with an unknown critical chunk: libpng refuses it, Pillow reads it as 8-bit RGB."""
    path = write_png(tmp_path / "critical.png", RNG.integers(0, 65536, (2, 3, 3)).astype(np.uint16))
    data = path.read_bytes()
    path.write_bytes(data[:33] + _png_chunk(b"ABCD", b"xyz") + data[33:])  # after the 8-byte signature and IHDR
    with Image.open(path) as image:
        image.load()
        assert image.mode == "RGB"  # what the node would have loaded
    _assert_rejected_naming_openimageio(path, "unhandled critical chunk")


def _png_with_exif_and_bad_ancillary_crc(path: Path, stored: np.ndarray, orientation: int) -> Path:
    """A 16-bit PNG with an eXIf chunk and a tEXt chunk whose CRC is wrong: libpng reads it, Pillow refuses it."""
    write_png(path, stored, [exif_chunk(orientation)])
    data = path.read_bytes()
    bad = _png_chunk(b"tEXt", b"note\x00x")[:-4] + b"\x00\x00\x00\x00"
    path.write_bytes(data[:33] + bad + data[33:])  # after the 8-byte signature and IHDR
    return path


def test_16bit_png_pillow_refuses_takes_openimageio_orientation(tmp_path):
    stored = RNG.integers(0, 65536, (3, 5, 3)).astype(np.uint16)
    path = _png_with_exif_and_bad_ancillary_crc(tmp_path / "bad_crc.png", stored, 6)
    with pytest.raises(Image.UnidentifiedImageError):
        Image.open(path)
    image, _, _ = load(path, normalize=False)
    assert_bit_exact(image, exif_oriented(expected_float(stored), 6), "image")


def test_16bit_png_over_pillow_bomb_limit_takes_openimageio_orientation(tmp_path, monkeypatch):
    stored = RNG.integers(0, 65536, (3, 5, 3)).astype(np.uint16)
    path = write_png(tmp_path / "big.png", stored, [exif_chunk(6)])
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 5)  # 15 pixels is over twice the limit: Pillow raises
    with pytest.raises(Image.DecompressionBombError):
        Image.open(path)
    image, _, _ = load(path, normalize=False)
    assert_bit_exact(image, exif_oriented(expected_float(stored), 6), "image")


@pytest.mark.parametrize(("placement", "decodes"), [("before_idat", 0), ("after_idat", 1), ("none", 1)])
def test_16bit_png_decoded_by_pillow_only_to_find_exif_after_idat(tmp_path, monkeypatch, placement, decodes):
    from PIL import PngImagePlugin

    calls = []
    real_load = PngImagePlugin.PngImageFile.load
    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", lambda self: calls.append(1) or real_load(self))
    stored = RNG.integers(0, 65536, (3, 5, 3)).astype(np.uint16)
    chunks = {"before_idat": ([exif_chunk(6)], []), "after_idat": ([], [exif_chunk(6)]), "none": ([], [])}[placement]
    path = write_png(tmp_path / "exif.png", stored, *chunks)
    calls.clear()  # write_png does not use Pillow, but be sure
    image, _, _ = load(path, normalize=False)
    assert len(calls) == decodes
    assert_bit_exact(image, exif_oriented(expected_float(stored), 1 if placement == "none" else 6), "image")


@pytest.mark.parametrize("case", ["uint64", "int64", "9bit"])
def test_wide_tiff_openimageio_rejects_raises(tmp_path, case):
    path = tmp_path / f"{case}.tif"
    if case == "9bit":
        write_packed_tiff(path, np.array([[0, 1, 255, 256, 511]]), 9)
        reason = "Invalid bits per sample (9)"
    else:
        info = np.iinfo(case)
        write_tiff(path, np.array([[info.min, 0, 251, info.max]], dtype=case))
        reason = "64 bits per sample"
    _assert_rejected_naming_openimageio(path, reason)


# ---- straight alpha --------------------------------------------------------

STRAIGHT_ALPHA_CASES = {
    # (writer, dtype): colour 0.6, 0.3, 0.9 with alpha one half, zero and one.
    "png_8bit": (write_png, np.uint8),
    "png_16bit": (write_png, np.uint16),
    "tiff_8bit": (write_tiff, np.uint8),
    "tiff_16bit": (write_tiff, np.uint16),
    "tiff_float32": (write_tiff, np.float32),
}


@pytest.mark.parametrize("case", list(STRAIGHT_ALPHA_CASES))
def test_colour_is_not_multiplied_or_divided_by_alpha(tmp_path, case):
    writer, dtype = STRAIGHT_ALPHA_CASES[case]
    top = np.iinfo(dtype).max if np.dtype(dtype).kind == "u" else 1.0
    half = (top + 1) // 2 if np.dtype(dtype).kind == "u" else 0.5
    colour = np.array([0.6, 0.3, 0.9]) * top
    stored = np.array(
        [[[*colour, half], [*colour, 0], [*colour, top]]],
        dtype=np.float64,
    )
    stored = (stored.round() if np.dtype(dtype).kind == "u" else stored).astype(dtype)
    image, mask, _ = load(writer(tmp_path / f"{case}.{'png' if writer is write_png else 'tif'}", stored), normalize=False)
    expected = expected_float(stored)
    for x, label in enumerate(("alpha one half", "alpha 0", "alpha 1")):
        assert_bit_exact(image[0, x], expected[0, x, :3], f"colour at {label}")
        assert_bit_exact(mask[0, x], expected[0, x, 3], f"mask at {label}")
    assert float(mask[0, 0]) == pytest.approx(0.5, abs=1 / 255) and float(mask[0, 1]) == 0.0


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
def test_png_transparent_colour_is_not_read_as_alpha(tmp_path, dtype):
    """A tRNS chunk (one RGB colour marked transparent) leaves the mask opaque, as the Pillow path always has."""
    stored = RNG.integers(0, np.iinfo(dtype).max + 1, (4, 6, 3)).astype(dtype)
    trns = struct.pack(">HHH", *(int(v) for v in stored[0, 0]))
    path = write_png(tmp_path / "trns.png", stored, [(b"tRNS", trns)])
    assert_loads_stored(path, stored, has_alpha=False)


# ---- EXIF orientation ------------------------------------------------------


def exif_oriented(values: np.ndarray, orientation: int) -> np.ndarray:
    """``values`` (H, W, ...) turned as Pillow's ImageOps.exif_transpose turns an image with this orientation."""
    height, width = values.shape[:2]
    index = Image.fromarray(np.arange(height * width, dtype=np.int32).reshape(height, width))
    index.getexif()[0x0112] = orientation
    turned = np.asarray(ImageOps.exif_transpose(index))
    assert (orientation == 1) == (turned.shape == (height, width) and (turned == np.asarray(index)).all())
    return values.reshape(height * width, *values.shape[2:])[turned]


# 8-bit TIFF is left out: Pillow 13 itself scrambles 8-bit RGBA and greyscale
# TIFFs with orientations 5 to 8 on load, and that path is unchanged by T26.
ORIENTATION_CASES = {
    "png_8bit": ("png", np.uint8),
    "png_16bit": ("png", np.uint16),
    "png_8bit_exif_after_idat": ("png_trailing_exif", np.uint8),
    "png_16bit_exif_after_idat": ("png_trailing_exif", np.uint16),  # OpenImageIO misses it; Pillow does not
    "tiff_16bit": ("tiff", np.uint16),
    "tiff_float32": ("tiff", np.float32),  # Pillow cannot open it, so OpenImageIO gives the orientation
    "tiff_float64": ("tiff", np.float64),  # pixels from tifffile, orientation from OpenImageIO
}


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("case", list(ORIENTATION_CASES))
def test_exif_orientation_is_applied(tmp_path, case, orientation):
    container, dtype = ORIENTATION_CASES[case]
    shape = (3, 5, 4)  # not square, so a transpose shows
    if np.dtype(dtype).kind == "u":
        stored = RNG.integers(0, np.iinfo(dtype).max + 1, shape).astype(dtype)
    else:
        stored = RNG.standard_normal(shape).astype(dtype)
    if container == "png":
        path = write_png(tmp_path / "turned.png", stored, [exif_chunk(orientation)])
    elif container == "png_trailing_exif":
        path = write_png(tmp_path / "turned.png", stored, trailing_chunks=[exif_chunk(orientation)])
    else:
        path = write_tiff(tmp_path / "turned.tif", stored, orientation)
    image, mask, _ = load(path, normalize=False)
    expected = exif_oriented(expected_float(stored), orientation)
    assert_bit_exact(image, expected[..., :3], "image")
    assert_bit_exact(mask, expected[..., 3], "mask")


# ---- C16: normalize --------------------------------------------------------

def _codes_40_to_200() -> np.ndarray:
    """8-bit RGB from 40 to 200, each channel over a different part of that range."""
    ramp = np.linspace(0.0, 1.0, 16 * 16).reshape(16, 16)
    stored = np.stack([40 + 160 * ramp, 60 + 60 * ramp, 100 + 80 * ramp[::-1]], axis=-1).round().astype(np.uint8)
    assert (stored.min(), stored.max()) == (40, 200)
    return stored


def test_node_interface_is_unchanged():
    ImageLoader = type(loader())
    inputs = ImageLoader.INPUT_TYPES()
    assert list(inputs["required"]) == ["image_path", "normalize"]
    assert inputs["hidden"] == {"node_id": "UNIQUE_ID"}
    assert (ImageLoader.RETURN_TYPES, ImageLoader.RETURN_NAMES) == (("IMAGE", "MASK", "STRING"), ("image", "mask", "metadata"))
    assert ImageLoader.FUNCTION == "load_regular_image"


def test_normalize_defaults_to_off(tmp_path):
    kind, options = type(loader()).INPUT_TYPES()["required"]["normalize"]
    assert (kind, options["default"]) == ("BOOLEAN", False)
    stored = _codes_40_to_200()
    image, _, _ = node_outputs(loader().load_regular_image(str(write_png(tmp_path / "mid.png", stored))))
    assert_bit_exact(image[0], expected_float(stored), "image loaded without a normalize argument")


def test_normalize_on_still_stretches_min_to_max(tmp_path):
    stored = _codes_40_to_200()
    image, mask, _ = load(write_png(tmp_path / "mid.png", stored), normalize=True)
    values = expected_float(stored)
    stretched = (values - values.min()) / (values.max() - values.min())
    assert_bit_exact(image, stretched, "normalized image")
    assert (float(image.min()), float(image.max())) == (0.0, 1.0)
    assert_bit_exact(mask, np.ones(stored.shape[:2], np.float32), "mask")


# ---- the repository's own images -------------------------------------------

# Every non-EXR file under img/, with the image shape the loader returned before T26.
REPO_IMAGE_SHAPES = {
    "jpg/chameleon.jpg": (512, 512),
    "jpg/pencils.jpg": (512, 512),
    "png/Astronaut.png": (512, 512),
    "png/Chameleon.png": (512, 512),
    "png/Pencils.png": (512, 512),
    "png/wallpaper_dark_rgba.png": (1080, 1920),
    "test/gradient_8bit.png": (256, 256),
    "test/grayscale_8bit.png": (256, 256),
    "test/rgb_palette_chart_public_domain.png": (200, 258),
    "tiff/gradient_16bit.tiff": (512, 512),
    "tiff/pencils_16bit_gray.tiff": (512, 512),
    "tiff/pencils_32bit_gray.tiff": (512, 512),
    "tiff/pencils_8bit.tiff": (512, 512),
    "webp/chameleon.webp": (512, 512),
    "webp/pencils.webp": (512, 512),
}


@pytest.mark.parametrize("name", list(REPO_IMAGE_SHAPES))
def test_repo_image_loads_with_its_old_shape(name):
    image, mask, _ = load(REPO_IMG / name)
    assert tuple(image.shape) == (*REPO_IMAGE_SHAPES[name], 3)
    assert image.dtype == mask.dtype == torch.float32


@pytest.mark.parametrize("name", ["tiff/gradient_16bit.tiff", "tiff/pencils_16bit_gray.tiff"])
def test_repo_16bit_tiff_loads_exactly(name):
    stored = tifffile.imread(REPO_IMG / name)
    assert stored.dtype == np.uint16
    assert_loads_stored(REPO_IMG / name, stored[..., None], has_alpha=False)
