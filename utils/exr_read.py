"""Read EXR channels in their own types and place them in one pixel frame.

This is the reading layer of the T23 EXR design (§1, "Shared rules"). It knows
nothing about layers, cryptomattes or ComfyUI; the loaders build on it.

- ``read_parts(path)``: every part's header (windows, channels and their types,
  attributes). Raises ``DeepExrError`` for deep data and ``OSError`` when the
  file cannot be read.
- ``frame_window(parts, mode)``: the pixel frame W. ``"display"`` (the default)
  is the file's display window; ``"data+display"`` is the union of the display
  window and every part's data window. For a sequence, union the frames'
  windows with ``Window.union``.
- ``read_part(path, part, window)``: one part's channels as planes, each in its
  own type: half and float as float32 (bit for bit), uint as int64 (exact).
- ``place(plane, data_window, window)``: a plane from the data window put into
  W. Tensor pixel [y, x] is file pixel (W.x + x, W.y + y); pixels outside the
  data window are 0.
- ``read_placed(path, window)``: all of the above for a whole file.

All reads take MIP level 0. The module imports only numpy and OpenImageIO.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import OpenImageIO as oiio

WINDOW_MODES = ("display", "data+display")
DEFAULT_WINDOW_MODE = "display"

# EXR channel type, as OpenImageIO names it -> dtype of the plane it is read into.
CHANNEL_DTYPES = {"half": np.dtype(np.float32), "float": np.dtype(np.float32), "uint": np.dtype(np.int64)}


class DeepExrError(ValueError):
    """The file holds deep data (several samples per pixel), which the loaders do not read."""


@dataclass(frozen=True)
class Window:
    """A pixel rectangle in file coordinates: top-left (x, y), width and height."""

    x: int
    y: int
    width: int
    height: int

    @property
    def x_end(self) -> int:
        return self.x + self.width

    @property
    def y_end(self) -> int:
        return self.y + self.height

    def union(self, *others: Window) -> Window:
        """The smallest window holding this one and ``others``."""
        windows = (self, *others)
        x, y = min(w.x for w in windows), min(w.y for w in windows)
        return Window(x, y, max(w.x_end for w in windows) - x, max(w.y_end for w in windows) - y)

    def as_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass(frozen=True)
class Channel:
    """One channel of a part: its full name and its EXR type (``half``, ``float`` or ``uint``)."""

    name: str
    type: str

    @property
    def dtype(self) -> np.dtype:
        """The dtype the channel is read into: float32 for half and float, int64 for uint."""
        return CHANNEL_DTYPES[self.type]


@dataclass(frozen=True)
class Part:
    """The header of one part (OpenImageIO subimage), with channels in OpenImageIO's order.

    ``tile_height`` is the height of a tile, or 0 for a part stored as scan lines.
    """

    index: int
    name: str | None
    view: str | None
    data_window: Window
    display_window: Window
    channels: tuple[Channel, ...]
    attributes: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)
    tile_height: int = 0

    @property
    def channel_names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self.channels)


@dataclass(frozen=True)
class PlacedExr:
    """A whole file in one frame: ``planes[(part index, channel name)]`` is a [window.height, window.width] array."""

    parts: tuple[Part, ...]
    window: Window
    planes: dict[tuple[int, str], np.ndarray]


def _open(path) -> Any:
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise OSError(f"cannot read EXR file {path}: {oiio.geterror()}")
    return inp


def _part(path, index: int, spec) -> Part:
    if spec.deep:
        raise DeepExrError(
            f"{path}: part {index} holds deep data (several samples per pixel); "
            "deep EXR files are not supported, flatten them first"
        )
    types = [str(t) for t in spec.channelformats] or [str(spec.format)] * spec.nchannels
    channels = tuple(Channel(name, pixel_type) for name, pixel_type in zip(spec.channelnames, types))
    unknown = sorted({channel.type for channel in channels} - set(CHANNEL_DTYPES))
    if unknown:
        raise ValueError(f"{path}: part {index} has channels of type {unknown}, not one of {sorted(CHANNEL_DTYPES)}")
    attributes = {attribute.name: attribute.value for attribute in spec.extra_attribs}
    return Part(
        index=index,
        name=attributes.get("name"),
        view=attributes.get("view"),
        data_window=Window(spec.x, spec.y, spec.width, spec.height),
        display_window=Window(spec.full_x, spec.full_y, spec.full_width, spec.full_height),
        channels=channels,
        attributes=attributes,
        tile_height=spec.tile_height if spec.tile_width else 0,
    )


def _has_error(inp) -> bool:
    has_error = inp.has_error  # a property in OpenImageIO 3, a method before
    return bool(has_error() if callable(has_error) else has_error)


def _read_parts(inp, path) -> tuple[Part, ...]:
    parts = []
    while inp.seek_subimage(len(parts), 0):
        parts.append(_part(path, len(parts), inp.spec()))
    # seek_subimage also returns False when it fails; only then is an error recorded.
    if _has_error(inp):
        raise OSError(f"cannot read part {len(parts)} of EXR file {path}: {inp.geterror()}")
    return tuple(parts)


def read_parts(path) -> tuple[Part, ...]:
    """Every part's header, in file order.

    Raises ``DeepExrError`` if any part holds deep data, ``OSError`` if the
    file cannot be opened.
    """
    inp = _open(path)
    try:
        return _read_parts(inp, path)
    finally:
        inp.close()


def frame_window(parts: Sequence[Part], mode: str = DEFAULT_WINDOW_MODE) -> Window:
    """The pixel frame W for one file.

    ``"display"``: the display window, which OpenEXR requires every part to share.
    ``"data+display"``: the union of the display window and every part's data window.
    """
    if mode not in WINDOW_MODES:
        raise ValueError(f"window mode is one of {WINDOW_MODES}, got {mode!r}")
    if not parts:
        raise ValueError("an EXR file has at least one part")
    displays = {part.display_window for part in parts}
    if len(displays) > 1:
        raise ValueError(f"parts have different display windows {sorted(displays, key=repr)}")
    display = parts[0].display_window
    if mode == "display":
        return display
    return display.union(*(part.data_window for part in parts))


def place(plane: np.ndarray, data_window: Window, window: Window) -> np.ndarray:
    """``plane`` (covering ``data_window``) placed into ``window``: a new array, 0 where the data window is not.

    ``plane`` is [height, width, ...]; its dtype is kept.
    """
    if plane.shape[:2] != (data_window.height, data_window.width):
        raise ValueError(f"plane of shape {plane.shape} does not cover data window {data_window}")
    out = np.zeros((window.height, window.width, *plane.shape[2:]), plane.dtype)
    _paste(plane, data_window, out, window)
    return out


def _paste(plane: np.ndarray, plane_window: Window, out: np.ndarray, window: Window) -> None:
    """Copy the pixels of ``plane`` (covering ``plane_window``) that lie in ``window`` into ``out`` (covering it)."""
    left, right = max(plane_window.x, window.x), min(plane_window.x_end, window.x_end)
    top, bottom = max(plane_window.y, window.y), min(plane_window.y_end, window.y_end)
    if left < right and top < bottom:
        out[top - window.y : bottom - window.y, left - window.x : right - window.x] = plane[
            top - plane_window.y : bottom - plane_window.y, left - plane_window.x : right - plane_window.x
        ]


# A read decodes every chunk it touches with all of the part's channels, however
# few it asks for: on img/exr/multichannel.exr (56 channels) one channel takes as
# long as all 56. So each read takes every channel (of one kind, see
# _channel_runs), and a large part is read in bands of rows, so that its buffer
# stays small: the peak is the output plus one band, of about READ_BYTES, or of
# one row of chunks where that is larger (up to 256 scan lines, or a row of tiles).
READ_BYTES = 64 * 2**20

# Scan lines per chunk of each compression, as OpenImageIO names it. Measured
# from the chunk tables of files written by OpenEXR 3.5.5 and by OpenImageIO
# 3.2.3 (OpenEXR 3.5.2); ZSTD is 1 in both. A band of a scan-line part is a
# multiple of its compression's value, so no chunk is split between two reads.
# A tiled part's bands are whole rows of tiles.
SCANLINES_PER_CHUNK = {
    "none": 1,
    "rle": 1,
    "zips": 1,
    "zstd": 1,
    "zip": 16,
    "pxr24": 16,
    "piz": 32,
    "b44": 32,
    "b44a": 32,
    "dwaa": 32,
    "htj2k32": 32,
    "dwab": 256,
    "htj2k256": 256,
}
# For a compression not in the table: a multiple of every value above.
UNKNOWN_SCANLINES_PER_CHUNK = 256


def _channel_runs(channels: Sequence[Channel]) -> Iterable[tuple[int, int, bool]]:
    """(begin, end, is_uint) for each read: the longest runs of neighbouring channels of one kind.

    uint channels are read as uint32 and the others as float32, which keeps
    both exact; a part that mixes them is read once per run.
    """
    begin = 0
    while begin < len(channels):
        is_uint = channels[begin].type == "uint"
        end = begin + 1
        while end < len(channels) and (channels[end].type == "uint") == is_uint:
            end += 1
        yield begin, end, is_uint
        begin = end


def _chunk_rows(part: Part) -> int:
    """The rows of one row of chunks: a tile's height, or the scan lines per chunk of the part's compression."""
    if part.tile_height:
        return part.tile_height
    compression = str(part.attributes.get("compression", "")).split(":")[0].lower()
    return SCANLINES_PER_CHUNK.get(compression, UNKNOWN_SCANLINES_PER_CHUNK)


def _bands(part: Part, channels: int, window: Window) -> Iterable[Window]:
    """The bands of rows a part is read in, top to bottom: about READ_BYTES of ``channels`` each.

    The bands are whole chunks (chunks start at the top of the data window) and
    cover only the chunks that hold rows of ``window``: none if the data window
    lies outside it.
    """
    data = part.data_window
    if data.x_end <= window.x or window.x_end <= data.x or data.y_end <= window.y or window.y_end <= data.y:
        return
    step = _chunk_rows(part)
    top = max(data.y, window.y)
    top -= (top - data.y) % step
    bottom = min(data.y_end, window.y_end)
    bottom = min(data.y_end, bottom + (data.y - bottom) % step)
    rows = max(READ_BYTES // (data.width * channels * 4) // step, 1) * step  # 4 bytes: float32 or uint32
    for y in range(top, bottom, rows):
        yield Window(data.x, y, data.width, min(rows, bottom - y))


def _read_band(inp, path, part: Part, band: Window, begin: int, end: int, is_uint: bool) -> np.ndarray:
    """Channels ``begin`` to ``end`` of one band, [rows, width, channels], as uint32 or float32."""
    oiio_type, dtype = (oiio.UINT32, np.uint32) if is_uint else (oiio.FLOAT, np.float32)

    def read(stop: int):
        if part.tile_height:
            return inp.read_tiles(part.index, 0, band.x, band.x_end, band.y, band.y_end, 0, 1, begin, stop, oiio_type)
        return inp.read_scanlines(part.index, 0, band.y, band.y_end, 0, begin, stop, oiio_type)

    pixels = read(end)
    if pixels is None:
        error = inp.geterror()
        if part.tile_height and end - begin > 1:
            # For a read of many channels OpenImageIO 3.2 says only "Some tiles were missing or
            # corrupted"; a read of one channel gives OpenEXR's own account of the damage.
            read(begin + 1)
            error = inp.geterror() or error
        raise OSError(f"cannot read part {part.index} of EXR file {path}: {error}")
    if pixels.dtype != dtype:
        raise OSError(f"OpenImageIO returned {pixels.dtype} instead of {np.dtype(dtype)} for {path}")
    return pixels.reshape(band.height, band.width, end - begin)


def _read_native(inp, path, part: Part, window: Window | None) -> dict[str, np.ndarray]:
    """The part's channels, float32 for half and float, int64 for uint, placed into ``window`` if given.

    Every stored chunk that holds rows of ``window`` is decoded once for each
    run of ``_channel_runs`` (once in all, unless the part mixes uint with half
    or float); the other chunks are not read.
    """
    frame = part.data_window if window is None else window
    planes = {channel.name: np.zeros((frame.height, frame.width), channel.dtype) for channel in part.channels}
    runs = list(_channel_runs(part.channels))
    for band in _bands(part, max((end - begin for begin, end, _ in runs), default=1), frame):
        for begin, end, is_uint in runs:
            pixels = _read_band(inp, path, part, band, begin, end, is_uint)
            for offset, channel in enumerate(part.channels[begin:end]):
                _paste(pixels[..., offset], band, planes[channel.name], frame)
            del pixels  # free this read's buffer before the next one
    return planes


def read_part(path, part: Part, window: Window | None = None) -> dict[str, np.ndarray]:
    """One part's planes by channel name, in the part's channel order.

    Each is [height, width]: float32 for half and float channels, int64 for
    uint. With no ``window`` they cover the part's data window; with one, they
    are placed into it (see ``place``).
    """
    inp = _open(path)
    try:
        return _read_native(inp, path, part, window)
    finally:
        inp.close()


def read_placed(path, window: Window | str = DEFAULT_WINDOW_MODE) -> PlacedExr:
    """Every channel of every part, placed into one frame.

    ``window`` is a mode from WINDOW_MODES, or an explicit ``Window`` (for
    example the union over a sequence's frames).
    """
    inp = _open(path)
    try:
        parts = _read_parts(inp, path)
        frame = window if isinstance(window, Window) else frame_window(parts, window)
        planes = {}
        for part in parts:
            for name, plane in _read_native(inp, path, part, frame).items():
                planes[(part.index, name)] = plane
        return PlacedExr(parts, frame, planes)
    finally:
        inp.close()
