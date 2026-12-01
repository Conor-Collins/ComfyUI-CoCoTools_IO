"""The Saver writes the pixel values it is given (T25: audit defects C11, C12, C13, E15).

Each test calls ``SaverNode.save_images`` with explicit format arguments and
reads the file back with a reader that does not share the write path's
assumption:

- PNG is written by OpenImageIO, which assumes premultiplied colour unless told
  otherwise. It is read with OpenCV (``IMREAD_UNCHANGED``), which returns the
  stored samples at the stored bit depth: straight values, never premultiplied
  or un-premultiplied. ``test_png_reader_returns_stored_samples`` checks this on
  a PNG built by hand. Pillow is not used for 16-bit PNG: it reads 16-bit RGBA
  as 8-bit.
- TIFF is written and read by tifffile, which stores and returns raw samples
  with no conversion. Rounding and the float range are decided by the saver
  before tifffile sees the data, so tifffile cannot hide them. Float RGB TIFF is
  also decoded by OpenCV (libtiff). OpenCV is not used for RGBA TIFF: it
  premultiplies unassociated alpha on read.
- JPG and WebP are written by OpenCV and decoded by Pillow, a separate binding.

Rounding rule: every integer format rounds to the code nearest the exact value
of the float32 input, ties to even. ``float32 * 255`` (or 65535) is a tie only
for 0.5, where half-to-even and half-up agree, so the tie rule is not visible in
files; the rule that matters is "nearest, never truncate".
"""

from __future__ import annotations

import struct
import zlib
from fractions import Fraction

import numpy as np
import pytest
import torch
from harness import assert_bit_exact, import_pack, import_reference, special_values

MAX_CODE = {8: 255, 16: 65535}
DTYPE = {8: np.uint8, 16: np.uint16}


def save(tmp_path, pixels: np.ndarray, file_type: str, **format_args) -> str:
    """Save one [H, W, C] float32 image with the node and return the written path."""
    SaverNode = import_pack("modules.saver").SaverNode
    result = SaverNode().save_images(
        images=torch.from_numpy(np.ascontiguousarray(pixels)[None]),
        file_path=str(tmp_path),
        filename="pixels",
        file_type=file_type,
        **format_args,
    )
    (saved,) = result["ui"]["saved_files"]
    return saved["fullPath"]


def nearest_code(value, bits: int) -> int:
    """Reference rounding: the code nearest the exact value, ties to even, clipped to the range."""
    exact = Fraction(float(value)) * MAX_CODE[bits]  # float() of a float32 is exact
    return min(max(round(exact), 0), MAX_CODE[bits])  # round() of a Fraction is half to even


def nearest_codes(values: np.ndarray, bits: int) -> np.ndarray:
    codes = [nearest_code(v, bits) for v in values.ravel()]
    return np.array(codes, DTYPE[bits]).reshape(values.shape)


def read_png(path) -> np.ndarray:
    """PNG samples as stored, RGB(A) order."""
    cv2 = import_reference("cv2")
    stored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert stored is not None, f"OpenCV could not read {path}"
    return stored[..., [2, 1, 0, 3][: stored.shape[-1]]]


def assert_codes(stored: np.ndarray, expected: np.ndarray, inputs: np.ndarray, what: str) -> None:
    assert stored.dtype == expected.dtype, f"{what}: stored {stored.dtype}, expected {expected.dtype}"
    assert stored.shape == expected.shape, f"{what}: shape {stored.shape}, expected {expected.shape}"
    wrong = np.argwhere(stored != expected)
    if wrong.size:
        first = tuple(int(i) for i in wrong[0])
        raise AssertionError(
            f"{what}: {len(wrong)} of {stored.size} codes wrong; first at {first}: input "
            f"{float(inputs[first])!r} stored as {int(stored[first])}, nearest code is {int(expected[first])}"
        )


# --- C11: PNG keeps straight alpha -------------------------------------------------

ALPHA_PIXELS = np.array(
    [
        [
            [0.5, 0.25, 0.1, 0.5],  # the audit's pixel: stored as (1.0, 0.5, 0.2) before the fix
            [0.8, 0.6, 0.4, 0.25],  # divided by alpha it would clip to 1.0
            [0.3, 0.6, 0.9, 0.0],  # alpha 0: the colour must still be stored
            [0.2, 0.4, 0.6, 1.0],  # alpha 1
            [0.999, 0.001, 0.75, 0.6],
        ]
    ],
    np.float32,
)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def write_raw_png(path, samples: np.ndarray) -> None:
    """Write [H, W, 4] uint8 or uint16 samples as an RGBA PNG, byte for byte, without an image library."""
    height, width, _ = samples.shape
    bits = samples.dtype.itemsize * 8
    rows = samples.astype(f">u{samples.dtype.itemsize}").reshape(height, -1)
    raw = b"".join(b"\x00" + row.tobytes() for row in rows)  # filter type 0 on every row
    ihdr = struct.pack(">IIBBBBB", width, height, bits, 6, 0, 0, 0)  # colour type 6 = RGBA
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(raw))
    path.write_bytes(png + _png_chunk(b"IEND", b""))


@pytest.mark.parametrize("bits", [8, 16])
def test_png_reader_returns_stored_samples(tmp_path, bits):
    """OpenCV returns a PNG's straight RGBA samples unchanged; the alpha test below relies on it."""
    samples = nearest_codes(ALPHA_PIXELS, bits)
    path = tmp_path / f"raw{bits}.png"
    write_raw_png(path, samples)
    assert_codes(read_png(path), samples, ALPHA_PIXELS, f"hand-built {bits}-bit PNG read by OpenCV")


@pytest.mark.parametrize("bits", [8, 16])
def test_png_stores_straight_alpha(tmp_path, bits):
    path = save(tmp_path, ALPHA_PIXELS, "png", bit_depth=str(bits))
    assert_codes(read_png(path), nearest_codes(ALPHA_PIXELS, bits), ALPHA_PIXELS, f"{bits}-bit RGBA PNG")


def test_png_8bit_alpha_agrees_with_pillow(tmp_path):
    """A second decoder for 8-bit: Pillow's RGBA mode holds straight (not premultiplied) values."""
    Image = import_reference("PIL.Image")
    path = save(tmp_path, ALPHA_PIXELS, "png", bit_depth="8")
    with Image.open(path) as image:
        assert image.mode == "RGBA"
        stored = np.asarray(image)
    assert_codes(stored, nearest_codes(ALPHA_PIXELS, 8), ALPHA_PIXELS, "8-bit RGBA PNG read by Pillow")


# --- C12: integer formats round to nearest -----------------------------------------


def rounding_ramp(bits: int) -> np.ndarray:
    """float32 values that tell rounding from truncation, as a [1, N, 3] image.

    Holds 0, 1, 0.5 (the one exact tie), 0.999, two out-of-range values (clipped),
    the float32 nearest every code (all codes for 8-bit, a spread for 16-bit),
    and, for every code midpoint, the float32 values just below, nearest and
    just above it. The channels hold the ramp forwards, backwards and rotated.
    """
    max_code = MAX_CODE[bits]
    if bits == 8:
        codes = range(max_code + 1)
    else:
        codes = sorted({*range(0, max_code + 1, 257), *range(300), *range(max_code - 300, max_code + 1), 32767})
    values = [0.0, 1.0, 0.5, 0.999, -0.25, 1.5]
    for code in codes:
        values.append(np.float32(code / max_code))
        if code < max_code:
            mid = np.float32((code + 0.5) / max_code)
            values += [np.nextafter(mid, np.float32(0)), mid, np.nextafter(mid, np.float32(2))]
    ramp = np.array(values, np.float32)
    return np.stack([ramp, ramp[::-1], np.roll(ramp, len(ramp) // 3)], axis=-1)[None]


def read_tiff(path) -> np.ndarray:
    return import_reference("tifffile").imread(path)


@pytest.mark.parametrize(
    ("file_type", "bits", "read"),
    [("png", 8, read_png), ("png", 16, read_png), ("tiff", 8, read_tiff), ("tiff", 16, read_tiff)],
)
def test_integer_formats_round_to_nearest(tmp_path, file_type, bits, read):
    ramp = rounding_ramp(bits)
    path = save(tmp_path, ramp, file_type, bit_depth=str(bits))
    stored = read(path)
    assert_codes(stored, nearest_codes(ramp, bits), ramp, f"{bits}-bit {file_type}")


@pytest.mark.parametrize("file_type", ["jpg", "webp"])
@pytest.mark.parametrize("code", [128, 129])
def test_lossy_flat_grey_decodes_to_nearest_code(tmp_path, file_type, code):
    """A flat grey 0.2 below ``code`` is stored as ``code``; truncation would give ``code - 1``.

    Lossy formats cannot be checked code by code, but at quality 95 these codecs
    return flat greys 127-129 unchanged, which the first block checks.
    """
    cv2 = import_reference("cv2")
    Image = import_reference("PIL.Image")
    quality_flag = {"jpg": cv2.IMWRITE_JPEG_QUALITY, "webp": cv2.IMWRITE_WEBP_QUALITY}[file_type]

    def decode(path) -> np.ndarray:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))

    for control in (code - 1, code):
        control_path = tmp_path / f"control_{control}.{file_type}"
        assert cv2.imwrite(str(control_path), np.full((16, 16, 3), control, np.uint8), [quality_flag, 95])
        decoded = decode(control_path)
        assert (decoded == control).all(), (
            f"precondition: the {file_type} codec itself changes flat grey {control} "
            f"(decodes to {np.unique(decoded).tolist()}), so this test cannot tell rounding from codec loss"
        )

    grey = np.float32((code - 0.2) / 255)
    assert nearest_code(grey, 8) == code
    path = save(tmp_path, np.full((16, 16, 3), grey, np.float32), file_type, quality=95)
    decoded = decode(path)
    assert (decoded == code).all(), f"flat grey {grey!r} decodes to {np.unique(decoded).tolist()}, expected {code}"


# --- C13: float TIFF stores float32 exactly ----------------------------------------

FLOAT_PIXELS = np.array(
    [
        [
            [4.0, -0.5, np.nan],
            [np.inf, -np.inf, 1e-40],  # 1e-40 is a float32 denormal
            [-0.0, 70000.0, 0.25],
            [1e30, -3e-45, 1.0],
        ]
    ],
    np.float32,
)


@pytest.mark.parametrize("pixels", [FLOAT_PIXELS, special_values("float")], ids=["rgb", "rgba_special"])
def test_float_tiff_round_trips_bit_exact(tmp_path, pixels):
    path = save(tmp_path, pixels, "tiff", bit_depth="32")
    assert_bit_exact(read_tiff(path), pixels, "32-bit TIFF read by tifffile")


def test_float_tiff_agrees_with_opencv(tmp_path):
    """A second decoder (libtiff via OpenCV) for the RGB case."""
    cv2 = import_reference("cv2")
    path = save(tmp_path, FLOAT_PIXELS, "tiff", bit_depth="32")
    stored = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert stored is not None, f"OpenCV could not read {path}"
    assert_bit_exact(np.ascontiguousarray(stored[..., ::-1]), FLOAT_PIXELS, "32-bit TIFF read by OpenCV")


# --- E15: a failed write raises ------------------------------------------------------


@pytest.mark.parametrize("file_type", ["jpg", "webp", "png", "exr", "tiff"])
def test_failed_write_raises_and_names_path(tmp_path, file_type):
    """The output's parent is a regular file, so no user, root included, can create the file.

    (A read-only directory would not stop a test run as root.) JPG and WebP go
    through OpenCV, PNG and EXR through OpenImageIO, TIFF through tifffile.
    The TIFF case pins existing behaviour: it passed before T25, because
    tifffile's own NotADirectoryError already named the path.
    """
    SaverNode = import_pack("modules.saver").SaverNode
    (tmp_path / "blocker").write_bytes(b"")
    target = tmp_path / "blocker" / f"out.{file_type}"

    with pytest.raises(RuntimeError) as raised:
        SaverNode().save_images(
            images=torch.full((1, 4, 4, 3), 0.5),
            file_path=str(tmp_path),
            filename="blocker/out",
            file_type=file_type,
        )
    assert str(target) in str(raised.value), f"error does not name {target}: {raised.value}"


@pytest.mark.parametrize("file_type", ["png", "exr"])
def test_unfilled_buffer_raises_and_names_path(tmp_path, file_type):
    """OpenImageIO's set_pixels refuses a zero-height image (it expects a 1-row buffer).

    Before T25 the saver ignored that refusal and wrote an unfilled 4x1 file,
    reporting success.
    """
    SaverNode = import_pack("modules.saver").SaverNode
    with pytest.raises(RuntimeError) as raised:
        SaverNode().save_images(
            images=torch.zeros(1, 0, 4, 3), file_path=str(tmp_path), filename="empty", file_type=file_type
        )
    target = tmp_path / f"empty.{file_type}"
    assert str(target) in str(raised.value), f"error does not name {target}: {raised.value}"
    assert "set_pixels" in str(raised.value), f"error does not give OpenImageIO's reason: {raised.value}"
    assert not target.exists(), f"{target} was written from an unfilled buffer"


@pytest.mark.filterwarnings("ignore:.*writing zero-size array:UserWarning")
def test_tifffile_refusal_names_path(tmp_path):
    """tifffile refuses a zero-height image with a ValueError, not an OSError; the error still names the path."""
    SaverNode = import_pack("modules.saver").SaverNode
    with pytest.raises(RuntimeError) as raised:
        SaverNode().save_images(
            images=torch.zeros(1, 0, 4, 3), file_path=str(tmp_path), filename="empty", file_type="tiff", bit_depth="8"
        )
    target = tmp_path / "empty.tiff"
    assert str(target) in str(raised.value), f"error does not name {target}: {raised.value}"


# --- Channel order in the OpenCV path ------------------------------------------------


@pytest.mark.parametrize("file_type", ["jpg", "webp"])
def test_lossy_formats_keep_rgb_order(tmp_path, file_type):
    """A flat (0.8, 0.4, 0.1) decodes in RGB order; a red/blue swap would give about (26, 102, 204).

    The tolerance of 3 codes covers chroma loss in the codecs at quality 95:
    measured, this colour decodes as (204, 102, 27) from JPG and (203, 102, 25)
    from WebP. A swap is off by about 178 in red and blue.
    """
    Image = import_reference("PIL.Image")
    colour = np.array([0.8, 0.4, 0.1], np.float32)
    path = save(tmp_path, np.broadcast_to(colour, (16, 16, 3)), file_type, quality=95)
    with Image.open(path) as image:
        decoded = np.asarray(image.convert("RGB")).astype(int)
    expected = nearest_codes(colour, 8).astype(int)  # (204, 102, 26)
    worst = np.abs(decoded - expected).max(axis=(0, 1))
    assert (worst <= 3).all(), (
        f"{file_type}: decoded {np.unique(decoded.reshape(-1, 3), axis=0).tolist()}, expected about "
        f"{expected.tolist()} in RGB order (worst error per channel {worst.tolist()})"
    )
