"""EXR fixtures written with OpenImageIO, and a direct OpenImageIO reader.

Write fixtures into pytest's ``tmp_path``; no binary fixture is committed.

``write_exr(path, *parts)`` writes one ``ExrPart`` as a single-part file, or
several as a multi-part file. The builders below cover the common cases:
``rgba_exr`` (RGBA holding ``special_values``), ``named_layers_exr`` (one part
with dotted layer names) and ``compression_exrs`` (one file per compression).
The audit's layouts (multi-part, windows, uint IDs, cryptomatte, sequences, deep)
are in ``exr_fixtures.py``. ``read_exr`` and ``read_exr_header`` are the reference
readers.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .refs import import_reference, reference_unavailable

# The compressions the T21 audit measured. Newer OpenEXR also writes zstd, which
# the audit did not measure.
COMPRESSIONS = ("none", "rle", "zips", "zip", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab", "htj2k256", "htj2k32")

# Compressions that store every value of the pixel type unchanged, per the
# OpenEXR documentation: pxr24 rounds float to 24 bits; b44/b44a are lossy for
# half and leave float uncompressed; dwaa/dwab are lossy for both.
LOSSLESS_COMPRESSIONS = {
    "half": ("none", "rle", "zips", "zip", "piz", "pxr24", "htj2k256", "htj2k32"),
    "float": ("none", "rle", "zips", "zip", "piz", "b44", "b44a", "htj2k256", "htj2k32"),
}

PIXEL_TYPES = ("half", "float")

# Every EXR channel type, by its OpenImageIO name; "uint" is 32-bit unsigned.
CHANNEL_TYPES = ("half", "float", "uint")
UINT32_MAX = 2**32 - 1

# Default fixture size: not a multiple of 16, so 16x16 tiles leave partial tiles.
WIDTH, HEIGHT = 40, 24


@dataclass(frozen=True)
class ExrPart:
    """One part (subimage) of an EXR file.

    ``pixels`` is [H, W, C]; ``channels`` names its C channels in that order.
    ``pixel_type`` is one of CHANNEL_TYPES for every channel, or a sequence of
    them, one per channel. A ``uint`` channel takes integer values in
    [0, 2**32 - 1], stored exactly; pass ``pixels`` as float64 or an integer
    array when they exceed 2**24 (float32 cannot hold them).
    ``origin`` is the data window's (x, y); ``display_window`` is (x, y, w, h)
    and defaults to the data window. ``attributes`` are extra header attributes;
    give a value as ``(type, value)`` to set an OIIO type, e.g.
    ``{"chromaticities": ("float[8]", (...))}``.
    """

    pixels: np.ndarray
    channels: Sequence[str] = ("R", "G", "B", "A")
    pixel_type: str | Sequence[str] = "half"
    compression: str = "zip"
    tile: tuple[int, int] | None = None
    name: str | None = None
    origin: tuple[int, int] = (0, 0)
    display_window: tuple[int, int, int, int] | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    @property
    def channel_types(self) -> tuple[str, ...]:
        """The pixel type of each channel, in ``channels`` order."""
        if isinstance(self.pixel_type, str):
            types = (self.pixel_type,) * len(self.channels)
        else:
            types = tuple(self.pixel_type)
        if len(types) != len(self.channels):
            raise ValueError(f"{len(types)} pixel types for {len(self.channels)} channels")
        unknown = sorted(set(types) - set(CHANNEL_TYPES))
        if unknown:
            raise ValueError(f"unknown pixel type {unknown}; EXR channels are one of {CHANNEL_TYPES}")
        return types

    @property
    def mixes_uint(self) -> bool:
        """True when uint channels share the part with half or float ones."""
        return len(set(self.channel_types)) > 1 and "uint" in self.channel_types


def _uint_values(values) -> np.ndarray:
    """``values`` as uint32, after checking each is an integer a uint channel can hold."""
    values = np.asarray(values)
    if values.dtype.kind in "iu":
        valid = (values >= 0) & (values <= UINT32_MAX)
    else:
        valid = np.isfinite(values) & (values >= 0) & (values <= UINT32_MAX) & (values == np.round(values))
    if not valid.all():
        bad = values[~valid].flat[0]
        raise ValueError(f"a uint channel holds integers in [0, {UINT32_MAX}], got {bad!r}")
    return values.astype(np.uint32)


def _stored_values(part: ExrPart, channel: int) -> np.ndarray:
    """What the file stores for one channel: uint32, or float32 rounded to the channel's type."""
    values, pixel_type = part.pixels[..., channel], part.channel_types[channel]
    return _uint_values(values) if pixel_type == "uint" else as_pixel_type(values, pixel_type)


def _type_desc(oiio, pixel_type: str):
    return {"half": oiio.HALF, "float": oiio.FLOAT, "uint": oiio.UINT32}[pixel_type]


def _spec(oiio, part: ExrPart):
    height, width, nchannels = part.pixels.shape
    if nchannels != len(part.channels):
        raise ValueError(f"{nchannels} channels of pixels but {len(part.channels)} channel names")
    types = part.channel_types
    spec = oiio.ImageSpec(width, height, nchannels, _type_desc(oiio, types[0]))
    if len(set(types)) > 1:
        spec.channelformats = tuple(_type_desc(oiio, pixel_type) for pixel_type in types)
    spec.channelnames = tuple(part.channels)
    spec.x, spec.y = part.origin
    spec.full_x, spec.full_y, spec.full_width, spec.full_height = part.display_window or (*part.origin, width, height)
    if part.tile:
        spec.tile_width, spec.tile_height = part.tile
    spec.attribute("compression", part.compression)
    if part.name:
        spec.attribute("name", part.name)
    for key, value in part.attributes.items():
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
            spec.attribute(key, oiio.TypeDesc(value[0]), value[1])
        else:
            spec.attribute(key, value)
    return spec


def _buffer(part: ExrPart) -> np.ndarray:
    """The pixels as the array handed to OpenImageIO: uint32 for an all-uint part, else float32."""
    if set(part.channel_types) == {"uint"}:
        return np.ascontiguousarray(_uint_values(part.pixels))
    return np.ascontiguousarray(part.pixels, dtype=np.float32)


def write_exr(path, *parts: ExrPart) -> Path:
    """Write the parts to ``path`` and check the header came out as asked.

    OpenEXR requires every part of a multi-part file to have the same display window.

    A part whose uint channels share it with half or float channels cannot go
    through OpenImageIO. Its Python writer takes one buffer of one type for the
    whole part and treats it as normalised for channels of the other kind, so
    neither buffer type round-trips (measured with OpenImageIO 3.2.3): from a
    float buffer, uint IDs 7, 16777217 and 4294967295 all come back as
    4294967295; from a uint32 buffer, the IDs survive but float 0.5 comes back
    as 0.0 and 2.0 as 2 / 4294967295; and IDs pre-scaled to [0, 1] pass through
    float32, so 16777217 comes back as 16777218. Such a part is written by
    ``_write_raw_exr`` instead (single-part, scanline, ``none`` or ``zip``
    only). Every part holding uint channels is read back with OpenImageIO and
    checked value for value.
    """
    oiio = import_reference("OpenImageIO")
    path = Path(path)
    if any(part.mixes_uint for part in parts):
        if len(parts) > 1:
            raise ValueError("a part mixing uint with half or float channels can only be written as a single-part file")
        _write_raw_exr(path, parts[0])
        _check_written(oiio, path, parts)
        return path
    specs = [_spec(oiio, part) for part in parts]
    out = oiio.ImageOutput.create(str(path))
    if out is None:
        raise RuntimeError(oiio.geterror())
    try:
        if not (out.open(str(path), specs) if len(specs) > 1 else out.open(str(path), specs[0])):
            raise RuntimeError(out.geterror())
        for index, part in enumerate(parts):
            if index and not out.open(str(path), specs[index], "AppendSubimage"):
                raise RuntimeError(out.geterror())
            if not out.write_image(_buffer(part)):
                raise RuntimeError(out.geterror())
    finally:
        out.close()
    _check_written(oiio, path, parts)
    return path


def _check_written(oiio, path: Path, parts: Sequence[ExrPart]) -> None:
    # OIIO writes zip, without an error, when it does not know the compression
    # asked for; a per-compression test would then test the wrong thing.
    written = [spec.getattribute("compression") for spec in _specs(oiio, path)]
    asked = [part.compression for part in parts]
    if written != asked:
        reference_unavailable(f"OpenImageIO {oiio.__version__} wrote compression {written}, asked for {asked}")
    for index, part in enumerate(parts):
        if "uint" in part.channel_types:
            _check_values(path, index, part)


def _check_values(path: Path, index: int, part: ExrPart) -> None:
    """Read the part back with OpenImageIO and check every channel holds what was asked for."""
    as_float, names = read_exr(path, index)
    as_uint, _ = read_exr(path, index, "uint")
    for channel, name in enumerate(part.channels):
        expected = _stored_values(part, channel)
        if part.channel_types[channel] == "uint":
            same = np.array_equal(as_uint[..., names.index(name)], expected)
        else:
            same = np.array_equal(as_float[..., names.index(name)].view(np.uint32), expected.view(np.uint32))
        if not same:
            raise RuntimeError(f"{path} part {index} channel {name!r} does not read back as written")


# The parts of the OpenEXR file layout _write_raw_exr uses (openexr.com, "OpenEXR File Layout").
_EXR_MAGIC = 20000630
_EXR_VERSION = 2
_EXR_LONG_NAMES = 0x400
_EXR_TYPE_CODES = {"uint": 0, "half": 1, "float": 2}
_EXR_TYPE_DTYPES = {"uint": "<u4", "half": "<f2", "float": "<f4"}
# compression name -> (code, scanlines per block)
_EXR_RAW_COMPRESSIONS = {"none": (0, 1), "zip": (3, 16)}


def _attribute(name: str, type_name: str, value: bytes) -> bytes:
    return name.encode() + b"\0" + type_name.encode() + b"\0" + struct.pack("<i", len(value)) + value


def _extra_attribute(name: str, value) -> bytes:
    if isinstance(value, str):
        return _attribute(name, "string", value.encode())
    if isinstance(value, int) and not isinstance(value, bool):
        return _attribute(name, "int", struct.pack("<i", value))
    if isinstance(value, float):
        return _attribute(name, "float", struct.pack("<f", value))
    raise ValueError(f"attribute {name!r}: a part mixing uint with half or float takes only str, int or float values")


def _zip_block(raw: bytes) -> bytes:
    """OpenEXR's ZIP compression of one block: split even and odd bytes, delta-encode, deflate.

    Like OpenEXR, keep the raw bytes when deflating does not make them smaller;
    a reader tells the two apart by the block's size.
    """
    data = np.frombuffer(raw, np.uint8)
    split = np.concatenate([data[0::2], data[1::2]]).astype(np.int16)
    split[1:] = (np.diff(split) + 128) & 0xFF
    packed = zlib.compress(split.astype(np.uint8).tobytes())
    return packed if len(packed) < len(raw) else raw


def _write_raw_exr(path: Path, part: ExrPart) -> None:
    """Write one part as a single-part scanline EXR, byte by byte, with every channel in its own type.

    Used only for parts that mix uint with half or float channels, which
    OpenImageIO's Python writer cannot store exactly; ``write_exr`` checks the
    result with OpenImageIO.
    """
    if part.tile or part.compression not in _EXR_RAW_COMPRESSIONS:
        raise ValueError(
            f"a part mixing uint with half or float channels is written scanline with compression "
            f"{sorted(_EXR_RAW_COMPRESSIONS)}, not tile={part.tile} compression={part.compression!r}"
        )
    height, width, nchannels = part.pixels.shape
    if nchannels != len(part.channels):
        raise ValueError(f"{nchannels} channels of pixels but {len(part.channels)} channel names")
    code, lines_per_block = _EXR_RAW_COMPRESSIONS[part.compression]
    # OpenEXR stores channels sorted by name, each scanline channel after channel.
    order = sorted(range(nchannels), key=lambda channel: part.channels[channel].encode())
    planes = []
    chlist = b""
    for channel in order:
        pixel_type = part.channel_types[channel]
        planes.append(_stored_values(part, channel).astype(_EXR_TYPE_DTYPES[pixel_type]))
        chlist += part.channels[channel].encode() + b"\0" + struct.pack("<iB3xii", _EXR_TYPE_CODES[pixel_type], 0, 1, 1)
    x, y = part.origin
    full_x, full_y, full_width, full_height = part.display_window or (x, y, width, height)
    attributes = {
        "channels": _attribute("channels", "chlist", chlist + b"\0"),
        "compression": _attribute("compression", "compression", bytes([code])),
        "dataWindow": _attribute("dataWindow", "box2i", struct.pack("<4i", x, y, x + width - 1, y + height - 1)),
        "displayWindow": _attribute(
            "displayWindow",
            "box2i",
            struct.pack("<4i", full_x, full_y, full_x + full_width - 1, full_y + full_height - 1),
        ),
        "lineOrder": _attribute("lineOrder", "lineOrder", b"\0"),
        "pixelAspectRatio": _attribute("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        "screenWindowCenter": _attribute("screenWindowCenter", "v2f", struct.pack("<2f", 0.0, 0.0)),
        "screenWindowWidth": _attribute("screenWindowWidth", "float", struct.pack("<f", 1.0)),
    }
    if part.name:
        attributes["name"] = _attribute("name", "string", part.name.encode())
    for name, value in part.attributes.items():
        attributes[name] = _extra_attribute(name, value)
    names = [*attributes, *part.channels]
    flags = _EXR_LONG_NAMES if any(len(name.encode()) > 31 for name in names) else 0
    header = struct.pack("<ii", _EXR_MAGIC, _EXR_VERSION | flags)
    header += b"".join(attributes[name] for name in sorted(attributes)) + b"\0"
    blocks = []
    for first in range(0, height, lines_per_block):
        rows = range(first, min(first + lines_per_block, height))
        raw = b"".join(plane[row].tobytes() for row in rows for plane in planes)
        data = _zip_block(raw) if part.compression == "zip" else raw
        blocks.append(struct.pack("<ii", y + first, len(data)) + data)
    offsets, position = [], len(header) + 8 * len(blocks)
    for block in blocks:
        offsets.append(position)
        position += len(block)
    path.write_bytes(header + struct.pack(f"<{len(offsets)}Q", *offsets) + b"".join(blocks))


def _specs(oiio, path: Path) -> list:
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(oiio.geterror())
    try:
        specs = [inp.spec()]
        while inp.seek_subimage(len(specs), 0):
            specs.append(inp.spec())
        return specs
    finally:
        inp.close()


def read_exr(path, subimage: int = 0, pixel_type: str = "float") -> tuple[np.ndarray, tuple[str, ...]]:
    """Read one part with OpenImageIO directly: ([H, W, C] array, channel names).

    The array covers the part's data window. With ``pixel_type="float"`` it is
    float32: half and float channels exactly, uint channels scaled to [0, 1] as
    OpenImageIO converts them. With ``"uint"`` it is uint32: exact for uint
    channels, meaningless for the others.
    """
    oiio = import_reference("OpenImageIO")
    formats = {"float": (oiio.FLOAT, np.float32), "uint": (oiio.UINT32, np.uint32)}
    if pixel_type not in formats:
        raise ValueError(f"pixel_type is one of {sorted(formats)}, got {pixel_type!r}")
    oiio_format, dtype = formats[pixel_type]
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(oiio.geterror())
    try:
        if not inp.seek_subimage(subimage, 0):
            raise IndexError(f"{path} has no subimage {subimage}")
        spec = inp.spec()
        pixels = inp.read_image(subimage, 0, 0, spec.nchannels, oiio_format)
        if pixels is None:
            raise RuntimeError(inp.geterror())
        if pixels.dtype != dtype:
            raise RuntimeError(f"OpenImageIO returned {pixels.dtype} for a {pixel_type} read of {path}")
        return pixels.reshape(spec.height, spec.width, spec.nchannels), tuple(spec.channelnames)
    finally:
        inp.close()


def read_exr_header(path) -> tuple[dict[str, Any], ...]:
    """Each part's header as OpenImageIO reads it, one dict per part.

    Keys: ``name`` (the part name, None when absent), ``data_window`` and
    ``display_window`` as (x, y, width, height), ``channels`` as
    ((name, type), ...) in OpenImageIO's order, ``compression``, ``deep``, and
    ``cryptomatte`` (the ``cryptomatte/*`` attributes).
    """
    oiio = import_reference("OpenImageIO")
    parts = []
    for spec in _specs(oiio, Path(path)):
        types = [str(f) for f in spec.channelformats] or [str(spec.format)] * spec.nchannels
        attributes = {attribute.name: attribute.value for attribute in spec.extra_attribs}
        parts.append(
            {
                "name": attributes.get("name"),
                "data_window": (spec.x, spec.y, spec.width, spec.height),
                "display_window": (spec.full_x, spec.full_y, spec.full_width, spec.full_height),
                "channels": tuple(zip(spec.channelnames, types)),
                "compression": attributes.get("compression"),
                "deep": bool(spec.deep),
                "cryptomatte": {k: v for k, v in attributes.items() if k.startswith("cryptomatte/")},
            }
        )
    return tuple(parts)


def as_pixel_type(values: np.ndarray, pixel_type: str) -> np.ndarray:
    """``values`` rounded to what an EXR channel of ``pixel_type`` stores, as float32."""
    values = np.asarray(values, dtype=np.float32)
    return values.astype(np.float16).astype(np.float32) if pixel_type == "half" else values.copy()


def special_values(pixel_type: str, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """RGBA [H, W, 4] float32 test image, exactly representable in ``pixel_type``.

    Every pixel and channel differs, so a flip, shift or channel swap shows up.
    Row 0 holds NaN, +Inf, -Inf, -0.0, negatives, +-65504 (the largest half),
    half denormals and alpha 0 and above 1. In a float image, row 1 also holds
    float32 denormals and values a half cannot hold (70000, 1e30).
    """
    yy, xx = np.mgrid[0:height, 0:width]
    ramp = (yy * width + xx + 1) / (height * width)
    image = np.stack([ramp * 4.0 - 1.0, ramp * 100.0, -ramp * 0.5, ramp], axis=-1).astype(np.float32)
    row0 = [
        (0, 0, np.nan), (1, 1, np.inf), (2, 2, -np.inf), (3, 0, -0.0),
        (4, 0, 65504.0), (5, 1, -65504.0), (6, 2, 2.0**-24), (7, 3, 3 * 2.0**-24),
        (8, 0, -(2.0**-20)), (9, 3, 0.0), (10, 3, 1.5), (11, 1, 1.0),
    ]  # fmt: skip
    for x, channel, value in row0:
        image[0, x, channel] = value
    if pixel_type == "float":
        row1 = [(0, 0, 1e-40), (1, 1, -1e-39), (2, 2, 70000.0), (3, 0, 1e30), (4, 3, -3e-45)]
        for x, channel, value in row1:
            image[1, x, channel] = value
    return as_pixel_type(image, pixel_type)


def rgba_exr(directory, pixel_type: str, compression: str = "zip", tile: tuple[int, int] | None = None) -> Path:
    """Single-part RGBA file holding ``special_values(pixel_type)``."""
    name = f"rgba_{pixel_type}_{compression}{'_tiled' if tile else ''}.exr"
    part = ExrPart(special_values(pixel_type), ("R", "G", "B", "A"), pixel_type, compression, tile)
    return write_exr(Path(directory) / name, part)


NAMED_LAYER_CHANNELS = (
    "R", "G", "B", "A",
    "diffuse.R", "diffuse.G", "diffuse.B",
    "specular.R", "specular.G", "specular.B", "specular.A",
    "N.X", "N.Y", "N.Z",
    "uv.u", "uv.v",
    "depth.Z",
)  # fmt: skip


def named_layers_values(height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """[H, W, C] for NAMED_LAYER_CHANNELS: channel k holds 10*k plus a ramp in (0, 1]."""
    yy, xx = np.mgrid[0:height, 0:width]
    ramp = (yy * width + xx + 1) / (height * width)
    return np.stack([10.0 * k + ramp for k in range(len(NAMED_LAYER_CHANNELS))], axis=-1).astype(np.float32)


def named_layers_exr(directory, pixel_type: str = "float") -> Path:
    """Single-part file with a beauty RGBA and dotted layers (RGB, RGBA, XYZ, 2-channel, Z)."""
    part = ExrPart(as_pixel_type(named_layers_values(), pixel_type), NAMED_LAYER_CHANNELS, pixel_type)
    return write_exr(Path(directory) / f"named_layers_{pixel_type}.exr", part)


def compression_exrs(directory, pixel_type: str, compressions: Sequence[str] = COMPRESSIONS) -> dict[str, Path]:
    """One ``rgba_exr`` per compression."""
    return {compression: rgba_exr(directory, pixel_type, compression) for compression in compressions}
