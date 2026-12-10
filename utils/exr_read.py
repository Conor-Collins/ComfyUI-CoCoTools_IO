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
    """The header of one part (OpenImageIO subimage), with channels in OpenImageIO's order."""

    index: int
    name: str | None
    view: str | None
    data_window: Window
    display_window: Window
    channels: tuple[Channel, ...]
    attributes: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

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
    left, right = max(data_window.x, window.x), min(data_window.x_end, window.x_end)
    top, bottom = max(data_window.y, window.y), min(data_window.y_end, window.y_end)
    if left < right and top < bottom:
        out[top - window.y : bottom - window.y, left - window.x : right - window.x] = plane[
            top - data_window.y : bottom - data_window.y, left - data_window.x : right - data_window.x
        ]
    return out


# Most channels one read_image call reads. Each call decodes the part's pixels
# again, so fewer calls are faster; but the call's buffer is alive while its
# channels are copied out, so the peak is the output plus one such buffer.
CHANNELS_PER_READ = 4


def _channel_runs(channels: Sequence[Channel]) -> Iterable[tuple[int, int, bool]]:
    """(begin, end, is_uint) for each read: neighbouring channels of one kind, at most CHANNELS_PER_READ."""
    begin = 0
    while begin < len(channels):
        is_uint = channels[begin].type == "uint"
        end = begin + 1
        while end < len(channels) and end - begin < CHANNELS_PER_READ and (channels[end].type == "uint") == is_uint:
            end += 1
        yield begin, end, is_uint
        begin = end


def _read_native(inp, path, part: Part, window: Window | None) -> dict[str, np.ndarray]:
    """The part's channels, float32 for half and float, int64 for uint, placed into ``window`` if given."""
    height, width = part.data_window.height, part.data_window.width
    planes = {}
    for begin, end, is_uint in _channel_runs(part.channels):
        oiio_type, dtype = (oiio.UINT32, np.uint32) if is_uint else (oiio.FLOAT, np.float32)
        pixels = inp.read_image(part.index, 0, begin, end, oiio_type)
        if pixels is None:
            raise OSError(f"cannot read part {part.index} of EXR file {path}: {inp.geterror()}")
        if pixels.dtype != dtype:
            raise OSError(f"OpenImageIO returned {pixels.dtype} instead of {np.dtype(dtype)} for {path}")
        pixels = pixels.reshape(height, width, end - begin)
        for offset, channel in enumerate(part.channels[begin:end]):
            if window is None or window == part.data_window:
                planes[channel.name] = np.array(pixels[..., offset], dtype=channel.dtype)  # a contiguous copy
            else:
                plane = pixels[..., offset].astype(channel.dtype, copy=False)
                planes[channel.name] = place(plane, part.data_window, window)
                del plane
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
