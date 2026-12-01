"""EXR fixtures written with OpenImageIO, and a direct OpenImageIO reader.

Write fixtures into pytest's ``tmp_path``; no binary fixture is committed.

``write_exr(path, *parts)`` writes one ``ExrPart`` as a single-part file, or
several as a multi-part file. The builders below cover the common cases:
``rgba_exr`` (RGBA holding ``special_values``), ``named_layers_exr`` (one part
with dotted layer names) and ``compression_exrs`` (one file per compression).
"""

from __future__ import annotations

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

# Default fixture size: not a multiple of 16, so 16x16 tiles leave partial tiles.
WIDTH, HEIGHT = 40, 24


@dataclass(frozen=True)
class ExrPart:
    """One part (subimage) of an EXR file.

    ``pixels`` is [H, W, C]; ``channels`` names its C channels in that order.
    ``origin`` is the data window's (x, y); ``display_window`` is (x, y, w, h)
    and defaults to the data window. ``attributes`` are extra header attributes;
    give a value as ``(type, value)`` to set an OIIO type, e.g.
    ``{"chromaticities": ("float[8]", (...))}``.
    """

    pixels: np.ndarray
    channels: Sequence[str] = ("R", "G", "B", "A")
    pixel_type: str = "half"
    compression: str = "zip"
    tile: tuple[int, int] | None = None
    name: str | None = None
    origin: tuple[int, int] = (0, 0)
    display_window: tuple[int, int, int, int] | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)


def _spec(oiio, part: ExrPart):
    height, width, nchannels = part.pixels.shape
    if nchannels != len(part.channels):
        raise ValueError(f"{nchannels} channels of pixels but {len(part.channels)} channel names")
    spec = oiio.ImageSpec(width, height, nchannels, {"half": oiio.HALF, "float": oiio.FLOAT}[part.pixel_type])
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


def write_exr(path, *parts: ExrPart) -> Path:
    """Write the parts to ``path`` and check the header came out as asked.

    OpenEXR requires every part of a multi-part file to have the same display window.
    """
    oiio = import_reference("OpenImageIO")
    path = Path(path)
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
            if not out.write_image(np.ascontiguousarray(part.pixels, dtype=np.float32)):
                raise RuntimeError(out.geterror())
    finally:
        out.close()
    # OIIO writes zip, without an error, when it does not know the compression
    # asked for; a per-compression test would then test the wrong thing.
    written = [spec.getattribute("compression") for spec in _specs(oiio, path)]
    asked = [part.compression for part in parts]
    if written != asked:
        reference_unavailable(f"OpenImageIO {oiio.__version__} wrote compression {written}, asked for {asked}")
    return path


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


def read_exr(path, subimage: int = 0) -> tuple[np.ndarray, tuple[str, ...]]:
    """Read one part with OpenImageIO directly: ([H, W, C] float32, channel names)."""
    oiio = import_reference("OpenImageIO")
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(oiio.geterror())
    try:
        if not inp.seek_subimage(subimage, 0):
            raise IndexError(f"{path} has no subimage {subimage}")
        spec = inp.spec()
        pixels = inp.read_image(subimage, 0, 0, spec.nchannels, "float")
        if pixels is None:
            raise RuntimeError(inp.geterror())
        return np.asarray(pixels, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels), tuple(
            spec.channelnames
        )
    finally:
        inp.close()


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
