"""Load an EXR sequence into one batch per output (T23 design §1 "LoadExrSequence", ticket T32).

``load_exr_sequence(paths, normalize, window, fill)`` takes the path of every
batch index, whether or not the file exists, and returns a ``LoadedExr`` whose
tensors have one entry per path. ``load_exr`` loads every frame, so a loaded
frame holds exactly what LoadExr gives for that file; ``normalize`` therefore
scales each frame by its own values.

Batch index i is always ``paths[i]``. Whatever a frame does not have is filled
from ``FILLS``, never skipped, and reported in ``metadata["sequence_info"]``.
Frames that cannot share a batch (other display windows in ``display`` mode, a
key with other channels) raise a ValueError naming them.

Memory: each frame is copied into the batch and dropped before the next is
read, so the peak is the output plus one loaded frame.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch

from .exr_crypto import COMPONENTS
from .exr_layers import short_channel_name
from .exr_utils import DEFAULT_WINDOW_MODE, ExrProcessor, LoadedExr, load_exr

with contextlib.suppress(ImportError):  # without OpenImageIO, load_exr_sequence says so when it is called
    from .exr_read import WINDOW_MODES, Window, frame_window, read_parts

logger = logging.getLogger(__name__)


class Fill(NamedTuple):
    """What an absent entry holds, by kind of output."""

    image: tuple[float, float, float]
    alpha: float
    wide: tuple[float, float, float, float]  # float layers of 3 or more channels: the first three, then every other
    narrow: float  # float layers of 1 or 2 channels
    ids: int  # int64 layers and every cryptomatte tensor, where anything but 0 is a valid ID


FILLS = {
    "magenta": Fill(image=(1, 0, 1), alpha=1, wide=(1, 0, 1, 1), narrow=0, ids=0),
    "white": Fill(image=(1, 1, 1), alpha=1, wide=(1, 1, 1, 1), narrow=1, ids=0),
    "black": Fill(image=(0, 0, 0), alpha=0, wide=(0, 0, 0, 0), narrow=0, ids=0),
}
DEFAULT_FILL = "magenta"
ERROR = "error"  # raises where the others fill
FILL_MODES = (*FILLS, ERROR)


def load_exr_sequence(
    paths: Sequence[str],
    normalize: bool = False,
    window: str = DEFAULT_WINDOW_MODE,
    fill: str = DEFAULT_FILL,
) -> LoadedExr:
    """Load ``paths``, one per batch index, as one ``LoadedExr``.

    ``window`` is ``"display"``, the display window that every frame must then
    share, or ``"data+display"``, the union over the frames. ``fill`` is one of
    ``FILL_MODES``.

    The metadata is the first loaded frame's, except that ``window``,
    ``layer_info``, ``layer_types`` and ``cryptomatte`` describe the returned
    tensors; what they say of a key (its ``part``, a manifest) is from the
    first frame that has the key. ``sequence_info`` is added.
    """
    ExrProcessor.check_oiio_availability()
    if window not in WINDOW_MODES:
        raise ValueError(f"window mode is one of {WINDOW_MODES}, got {window!r}")
    if fill not in FILL_MODES:
        raise ValueError(f"missing_frame_fill is one of {FILL_MODES}, got {fill!r}")
    missing = [index for index, path in enumerate(paths) if not os.path.isfile(path)]
    if len(missing) == len(paths):
        raise FileNotFoundError(f"None of the {len(paths)} selected frames exists; the first is {paths[0]}")
    if missing and fill == ERROR:
        raise ValueError(f"Frame {paths[missing[0]]} does not exist, and missing_frame_fill is 'error'")

    windows: dict[int, Window] = {}  # each frame's own window; a frame that fails is taken out
    failed: dict[int, str] = {}

    def attempt(index: int, load: Callable[[str], Any]) -> Any:
        """``load(path)``, or None after recording the frame as failed."""
        try:
            return load(paths[index])
        except MemoryError:  # the machine's problem, not the file's
            raise
        except Exception as error:
            if fill == ERROR:
                message = f"Frame {paths[index]} cannot be loaded, and missing_frame_fill is 'error': {error}"
                raise ValueError(message) from error
            failed[index] = f"{type(error).__name__}: {error}"
            windows.pop(index, None)
            return None

    for index in sorted(set(range(len(paths))) - set(missing)):
        own = attempt(index, lambda path: frame_window(read_parts(path), window))
        if own is not None:
            windows[index] = own
    if window == "display":
        _check_display_windows(paths, windows, lambda index: attempt(index, load_exr) is not None)

    batch = _Batch(paths)
    frame = _union(windows) if windows else None
    for index in list(windows):
        loaded = attempt(index, lambda path: load_exr(path, normalize, frame))
        if loaded is not None:
            batch.add(index, loaded)
            del loaded  # before the next frame is read
            if fill == ERROR and batch.lacking():
                label, indices = next(iter(batch.lacking().items()))
                raise ValueError(f"Frame {paths[indices[0]]} has no {label!r}, and missing_frame_fill is 'error'")
    if not windows:
        index, error = min(failed.items())
        raise ValueError(f"No frame could be loaded: {len(failed)} failed, the first is {paths[index]}: {error}")
    if _union(windows) != frame:  # a file cut short can have a good header, whose window was then counted
        batch.crop(frame, _union(windows))
        frame = _union(windows)
    batch.add_layer_groups()
    if fill != ERROR:
        batch.fill_absent(FILLS[fill])

    sequence = batch.outputs()
    sequence.metadata["window"] = {"mode": window, **frame.as_dict()}
    sequence.metadata["sequence_info"] = {
        "loaded_frames": [paths[index] for index in batch.loaded],
        "missing_frames": missing,
        "failed_frames": [{"index": i, "path": paths[i], "error": error} for i, error in sorted(failed.items())],
        "layers_missing": batch.lacking(),
        "fill": fill,
        "window": sequence.metadata["window"],
    }
    _warn_of_gaps(paths, sequence.metadata["sequence_info"])
    return sequence


def _union(windows: dict[int, Window]) -> Window:
    first, *others = windows.values()
    return first.union(*others)


def _check_display_windows(paths: Sequence[str], windows: dict[int, Window], loads: Callable[[int], bool]) -> None:
    """Raise if two frames that load have different display windows.

    Only headers have been read so far. If those disagree, a frame of each
    window is loaded first, so that one which does not decode is a failed frame
    (``loads`` takes it out of ``windows``) and not a disagreement.
    """
    if len(set(windows.values())) < 2:
        return
    agreed = None
    for own in dict.fromkeys(windows.values()):
        index = next((i for i, other in list(windows.items()) if other == own and loads(i)), None)
        if index is None:
            continue
        if agreed is not None:
            raise ValueError(
                f"The frames have different display windows: {paths[agreed]} has {windows[agreed].as_dict()}, "
                f"{paths[index]} has {own.as_dict()}. Set window to 'data+display' to load them into one window "
                "that holds both."
            )
        agreed = index


def _warn_of_gaps(paths: Sequence[str], info: dict[str, Any]) -> None:
    def names(indices: Sequence[int]) -> str:
        return ", ".join(os.path.basename(paths[index]) for index in indices)

    filled = f"filled with {info['fill']} (integer layers and cryptomattes with 0)"
    if info["missing_frames"]:
        count = f"{len(info['missing_frames'])} of {len(paths)}"
        logger.warning("%s frames do not exist, %s: %s", count, filled, names(info["missing_frames"]))
    for frame in info["failed_frames"]:
        logger.warning("Frame %s cannot be loaded, %s: %s", frame["path"], filled, frame["error"])
    for label, indices in info["layers_missing"].items():
        logger.warning("Some frames have no %r, %s: %s", label, filled, names(indices))


# ---------------------------------------------------------------- the batch

# One output tensor: (output, key). The key is "" for the two outputs that are not dicts.
Name = tuple[str, str]
IMAGE, ALPHA = ("image", ""), ("alpha", "")


def _label(name: Name) -> str:
    """A layer or cryptomatte as the ``layer names`` output spells it."""
    output, key = name
    return f"crypto:{key}" if output == "cryptomatte" else key


def _level_key(type_name: str, level: int) -> str:
    return f"{type_name}{level:02d}"


def _group_key(type_name: str) -> str:
    return f"{type_name}_layer_group"


@dataclass
class _Entry:
    """One output tensor, [B,h,w] or [B,h,w,C], and the batch indices that a frame was copied to."""

    tensor: torch.Tensor
    content: str  # what its channels are; the same in every frame
    indices: list[int] = field(default_factory=list)


class _Batch:
    """The outputs of a sequence, built one frame at a time."""

    def __init__(self, paths: Sequence[str]):
        self.paths = paths
        self.entries: dict[Name, _Entry] = {}
        self.metadata: dict[str, Any] = {}  # the first frame's, plus the keys that only later frames have
        self.channel_names: list[str] = []
        # cryptomatte type -> level -> the names of its 4 rank channels
        self.levels: dict[str, dict[int, list[str | None]]] = {}

    @property
    def loaded(self) -> list[int]:
        """The batch indices of the frames added so far."""
        return self.entries[IMAGE].indices

    def add(self, index: int, frame: LoadedExr) -> None:
        """Copy a frame to batch index ``index`` of every output."""
        if not self.metadata:
            self.metadata, self.channel_names = frame.metadata, frame.channel_names
        elif _image_layers(frame.metadata) != _image_layers(self.metadata):
            logger.warning(
                "The image output is %s in %s but %s in %s: the files' parts or channels differ",
                *(_image_layers(self.metadata), self.paths[self.loaded[0]]),
                *(_image_layers(frame.metadata), self.paths[index]),
            )
        self._copy(IMAGE, "", frame.image, index)
        self._copy(ALPHA, "", frame.alpha, index)
        for key, tensor in frame.layers.items():
            for table in ("layer_info", "layer_types"):
                self.metadata[table].setdefault(key, frame.metadata[table][key])
            self._copy(("layers", key), f"channels {frame.metadata['layer_info'][key]['channels']}", tensor, index)
        for type_name, info in frame.metadata["cryptomatte"].items():
            self._add_cryptomatte(index, frame.cryptomatte, type_name, info)

    def _add_cryptomatte(self, index: int, tensors: dict[str, torch.Tensor], type_name: str, info: dict) -> None:
        """The preview and levels of one type; ``add_layer_groups`` makes the layer group, which repeats the levels."""
        kept = self.metadata["cryptomatte"].setdefault(type_name, info)
        if info["preview_channels"]:
            kept["preview_channels"] = kept["preview_channels"] or info["preview_channels"]
            components = [COMPONENTS[short_channel_name(channel).lower()] for channel in info["preview_channels"]]
            content = f"the {''.join('rgba'[c] for c in components)} preview of cryptomatte {type_name!r}"
            self._copy(("cryptomatte", type_name), content, tensors[type_name], index)
        levels = self.levels.setdefault(type_name, {})
        for position, level in enumerate(info["levels"]):
            levels.setdefault(level, info["rank_channels"][4 * position : 4 * position + 4])
            key = _level_key(type_name, level)
            self._copy(("cryptomatte", key), f"a level of cryptomatte {type_name!r}", tensors[key], index)

    def _copy(self, name: Name, content: str, tensor: torch.Tensor, index: int) -> None:
        entry = self.entries.get(name)
        if entry is None:
            # numpy asks for zeroed memory, which takes up none until it is written to.
            zeros = np.zeros((len(self.paths), *tensor.shape[1:]), tensor.numpy().dtype)
            entry = self.entries[name] = _Entry(torch.from_numpy(zeros), content)
        elif entry.content != content:
            raise ValueError(
                f"{_label(name)!r} cannot be one batch, because the frames differ: it is {entry.content} in "
                f"{self.paths[entry.indices[0]]}, but {content} in {self.paths[index]}"
            )
        elif entry.tensor.dtype not in (tensor.dtype, torch.float64):
            logger.warning(
                "Layer %r is %s in %s but %s in %s; the batch is float64, which holds both exactly",
                *(_label(name), entry.tensor.dtype, self.paths[entry.indices[0]], tensor.dtype, self.paths[index]),
            )
            entry.tensor = entry.tensor.to(torch.float64)
        entry.tensor[index] = tensor[0]
        entry.indices.append(index)

    def lacking(self) -> dict[str, list[int]]:
        """Each layer or cryptomatte that some added frames do not have, with those frames' batch indices."""
        return {
            _label(name): sorted(set(self.loaded) - set(entry.indices))
            for name, entry in self.entries.items()
            if len(entry.indices) < len(self.loaded)
        }

    def crop(self, window: Window, smaller: Window) -> None:
        """Cut every tensor from ``window`` to ``smaller``, which lies inside it."""
        x, y = smaller.x - window.x, smaller.y - window.y
        for entry in self.entries.values():
            entry.tensor = entry.tensor[:, y : y + smaller.height, x : x + smaller.width].clone()

    def add_layer_groups(self) -> None:
        """``<type>_layer_group`` from the level batches: a level that a frame lacks is 0 there and shifts no other."""
        for type_name, levels in self.levels.items():
            if not levels:
                continue
            name = ("cryptomatte", _group_key(type_name))
            if name in self.entries:
                raise ValueError(
                    f"{_label(name)!r} cannot be one batch, because the frames differ: it is "
                    f"{self.entries[name].content} in some, but all levels of cryptomatte {type_name!r} in others"
                )
            parts = [self.entries["cryptomatte", _level_key(type_name, level)] for level in sorted(levels)]
            indices = sorted({index for part in parts for index in part.indices})
            self.entries[name] = _Entry(torch.cat([part.tensor for part in parts], -1), "", indices)

    def fill_absent(self, fill: Fill) -> None:
        """Write ``fill`` at every batch index that no frame was copied to."""
        for (output, _), entry in self.entries.items():
            tensor = entry.tensor
            channels = tensor.shape[3] if tensor.dim() == 4 else 1
            if output in ("image", "alpha"):
                value = getattr(fill, output)
            elif output == "cryptomatte" or not tensor.is_floating_point():
                value = fill.ids
            elif channels < 3:
                value = fill.narrow
            else:
                value = fill.wide[:3] + fill.wide[3:] * (channels - 3)
            value = torch.tensor(value, dtype=tensor.dtype)
            for index in sorted(set(range(len(self.paths))) - set(entry.indices)):
                tensor[index] = value

    def outputs(self) -> LoadedExr:
        """The node outputs, in LoadExr's form and order."""
        layers = {key: entry.tensor for (output, key), entry in self.entries.items() if output == "layers"}
        for key, tensor in layers.items():
            self.metadata["layer_info"][key]["dtype"] = str(tensor.dtype).removeprefix("torch.")
        cryptomatte = {}
        for type_name, info in sorted(self.metadata["cryptomatte"].items()):
            levels = sorted(self.levels[type_name])
            info["levels"] = levels
            info["rank_channels"] = [channel for level in levels for channel in self.levels[type_name][level]]
            for key in (type_name, *(_level_key(type_name, level) for level in levels), _group_key(type_name)):
                if ("cryptomatte", key) in self.entries:
                    cryptomatte[key] = self.entries["cryptomatte", key].tensor
        return LoadedExr(
            image=self.entries[IMAGE].tensor,
            alpha=self.entries[ALPHA].tensor,
            cryptomatte=cryptomatte,
            layers=layers,
            layer_names=[*sorted(layers), *(f"crypto:{key}" for key in cryptomatte)],
            channel_names=self.channel_names,
            metadata=self.metadata,
        )


def _image_layers(metadata: dict[str, Any]) -> list[str | None]:
    """The ``image`` output's channels as ``<layer>.<channel>``; a part's index can differ between frames harmlessly."""
    landed = {
        (part["index"], channel["name"]): f"{channel['layer']}.{short_channel_name(channel['name'])}"
        for part in metadata["parts"]
        for channel in part["channels"]
    }
    source = metadata["image_source"]
    return [landed.get(ref) for ref in zip(source["channel_parts"], source["channels"])]
