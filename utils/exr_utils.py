"""Assemble an EXR file into the EXR loader nodes' outputs (T23 design §1, ticket T30).

``load_exr(path, normalize, window)`` returns a ``LoadedExr``: the seven node
outputs, with the metadata still a dict. ``ExrProcessor.process_exr_data`` is
the same in the form a node returns: metadata as JSON, plus the ``ui`` data.

It puts together ``exr_read`` (native channel types, one pixel frame),
``exr_crypto`` (which channels are cryptomattes) and ``exr_layers`` (which
layer key every other channel goes to). Each channel lands exactly once, in
``layers`` or in ``cryptomatte``, and no stored value is changed unless
``normalize`` is on.
"""

from __future__ import annotations

import json
import logging
import math
import os
import stat
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

from .debug_utils import debug_log, format_layer_names
from .exr_crypto import COMPONENTS, Cryptomatte, claimed_channels, find_cryptomattes, manifest_files
from .exr_layers import ALPHA_CHANNEL_NAMES, RGBA_CHANNELS, group_channels, short_channel_name
from .preview_utils import generate_preview_for_comfyui
from .ui_warnings import image_ui

try:
    from .exr_read import (
        DEFAULT_WINDOW_MODE,
        Part,
        Window,
        frame_window,
        place,
        read_part,
        read_parts,
        read_placed,
    )

    OIIO_AVAILABLE = True
except ImportError:
    DEFAULT_WINDOW_MODE = "display"
    OIIO_AVAILABLE = False

logger = logging.getLogger(__name__)

ChannelRef = tuple[int, str]  # (part index, full channel name)

# float32 holds every integer up to here exactly.
FLOAT32_EXACT_INTEGERS = 2**24

COLOUR_TRIPLES = (("R", "G", "B"), ("r", "g", "b"))
VECTOR_TRIPLES = (("X", "Y", "Z"), ("x", "y", "z"))


class ImageSource(NamedTuple):
    """Where the ``image`` output comes from: 1 to 3 channels, None where a cryptomatte level lacks one.

    ``part`` also gives ``alpha``. The channels are all in it, except that a
    cryptomatte's can be spread over several parts.
    """

    part: int
    channels: tuple[ChannelRef | None, ...]
    rule: str  # "rgb", "luminance" or "first_layer"


class LoadedExr(NamedTuple):
    """The EXR loader outputs, in node order; ``metadata`` is the dict behind the JSON output."""

    image: torch.Tensor
    alpha: torch.Tensor
    cryptomatte: dict[str, torch.Tensor]
    layers: dict[str, torch.Tensor]
    layer_names: list[str]
    channel_names: list[str]
    metadata: dict[str, Any]


def load_exr(path, normalize: bool = False, window: str | Window = DEFAULT_WINDOW_MODE) -> LoadedExr:
    """Read a whole EXR file into the loader outputs.

    ``window`` is ``"display"``, ``"data+display"`` or an explicit ``Window``
    (the union over a sequence's frames, say; ``metadata["window"]["mode"]`` is
    then None). ``normalize`` scales each float layer by its own data-window
    pixels, also those the frame cuts off; see ``_normalized``.
    """
    ExrProcessor.check_oiio_availability()
    if normalize:  # planes over each part's data window, placed after scaling
        parts = read_parts(path)
        frame = window if isinstance(window, Window) else frame_window(parts, window)
        planes = {(part.index, name): data for part in parts for name, data in read_part(path, part).items()}
    else:
        exr = read_placed(path, window)
        parts, frame, planes = exr.parts, exr.window, exr.planes

    cryptomattes = _find_cryptomattes(parts, path)
    claimed = claimed_channels(cryptomattes)
    grouped = group_channels([(part.name, part.channel_names) for part in parts], claimed)
    layer_refs = {key: tuple((layer.part, name) for name in layer.channels) for key, layer in grouped.items()}
    source = _image_source(parts, layer_refs, cryptomattes)

    def plane(ref: ChannelRef | None, data: np.ndarray | None = None) -> np.ndarray:
        """One channel in the frame, ``data`` in place of its stored values if given.

        Zeros for None, a channel a cryptomatte level lacks.
        """
        if ref is None:
            return np.zeros((frame.height, frame.width), np.float32)
        data = planes[ref] if data is None else data
        return place(data, parts[ref[0]].data_window, frame) if normalize else data

    if normalize and claimed.isdisjoint(source.channels):  # cryptomattes are never normalised
        scaled = _scale([planes[ref] for ref in source.channels], range(len(source.channels)), _min_max)
        image = _image([plane(ref, data) for ref, data in zip(source.channels, scaled)], path)
    else:
        image = _image([plane(ref) for ref in source.channels], path)
    alpha = _alpha(parts[source.part], plane, frame, normalize, path)

    layers = {}
    for key, refs in layer_refs.items():
        data = [planes.pop(ref) for ref in refs]  # in no other output: popped, so the file is not held twice
        if normalize:
            data = _normalized(data, key, parts[grouped[key].part], grouped[key].channels)
        channels = [plane(ref, values) for ref, values in zip(refs, data)]
        # np.stack gives int64 for uint channels, float32 for half and float, float64 (exact for both) for a mix.
        layers[key] = torch.from_numpy((channels[0] if len(channels) == 1 else np.stack(channels, -1))[None])
    cryptomatte = {
        key: torch.from_numpy(np.stack([plane(ref) for ref in refs], -1)[None])
        for found in cryptomattes.values()
        for key, refs in found.entries().items()
    }
    return LoadedExr(
        image=image,
        alpha=alpha,
        cryptomatte=cryptomatte,
        layers=layers,
        layer_names=[*sorted(layers), *(f"crypto:{key}" for key in cryptomatte)],
        channel_names=[name for part in parts for name in part.channel_names],
        metadata={
            **_file_metadata(path, parts),
            "window": {"mode": window if isinstance(window, str) else None, **frame.as_dict()},
            "display_window": parts[0].display_window.as_dict(),
            "parts": _parts_metadata(parts, layer_refs, cryptomattes),
            "layer_types": {key: "MASK" if len(refs) == 1 else "IMAGE" for key, refs in layer_refs.items()},
            "layer_info": {
                key: {
                    "part": layer.part,
                    "channels": list(layer.channels),
                    "short_names": [short_channel_name(name) for name in layer.channels],
                    "dtype": str(layers[key].dtype).removeprefix("torch."),
                }
                for key, layer in grouped.items()
            },
            "image_source": {
                "part": source.part,
                "channels": [ref and ref[1] for ref in source.channels],
                "channel_parts": [ref and ref[0] for ref in source.channels],
                "rule": source.rule,
            },
            "cryptomatte": {name: _cryptomatte_metadata(found) for name, found in cryptomattes.items()},
        },
    )


def file_signature(path) -> str:
    """What changes whenever the file at ``path`` may have changed; ``"missing"`` if it is not a regular file.

    Device, inode, size and the modification and status-change times in
    nanoseconds: a rewrite in place changes ``st_ctime_ns`` even when it keeps
    the size and lands in the same modification-time tick (or sets the
    modification time back), and a file replaced by another has a new inode.
    Two rewrites in place that keep the size, both within one tick of the
    kernel's coarse clock (a few milliseconds), can still leave the same signature.
    """
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    if not stat.S_ISREG(info.st_mode):
        return "missing"
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


def source_signature(path) -> str:
    """``file_signature`` of an EXR file and of every manifest sidecar that loading it reads.

    Reads only the header. A sidecar that does not exist counts too, so that
    creating it changes the signature. Raises as ``read_parts`` does.
    """
    parts = read_parts(path)
    sidecars = manifest_files([(part.name, part.channel_names, part.attributes) for part in parts], path)
    return "|".join(f"{source}={file_signature(source)}" for source in (str(path), *sidecars))


def _find_cryptomattes(parts: Sequence[Part], path) -> dict[str, Cryptomatte]:
    """The file's cryptomattes, built from half and float channels only.

    A cryptomatte tensor is float32, which cannot hold a uint channel's
    values, so a uint channel stays in ``layers``, where it is exact int64.
    Raises ValueError when two types need the same output key (``Id`` and
    ``Id_layer_group``): one would replace the other. Warns when rank IDs are
    stored as half float, which the specification does not allow.
    """
    headers = [(part.name, [c.name for c in part.channels if c.type != "uint"], part.attributes) for part in parts]
    found = find_cryptomattes(headers, path)
    owners: dict[str, str] = {}
    for type_name, cryptomatte in found.items():
        for key in cryptomatte.entries():
            if owners.setdefault(key, type_name) != type_name:
                raise ValueError(
                    f"{path}: cryptomatte types {owners[key]!r} and {type_name!r} both need the output key {key!r}; "
                    "rename one of them"
                )
    uint = []
    for name in (c.name for part in parts for c in part.channels if c.type == "uint"):
        layer, _, suffix = name.rpartition(".")
        if suffix.lower() in COMPONENTS and (layer in found or layer[:-2] in found):
            uint.append(name)
    if uint:
        logger.warning("%s: cryptomatte channels stored as uint, not float, are left to the layers: %s", path, uint)
    types = {(part.index, channel.name): channel.type for part in parts for channel in part.channels}
    for type_name, cryptomatte in found.items():
        half = [ref[1] for ref in cryptomatte.rank_channels[0::2] if ref is not None and types[ref] == "half"]
        if half:
            logger.warning(
                "%s: cryptomatte %r has rank ID channels stored as half float (%s); the Cryptomatte specification "
                "requires 32-bit float. Half float cannot hold the IDs, so they were damaged when the file was "
                "written: its mattes can merge objects or miss them, and IDs may not match the manifest. The "
                "values are loaded as stored. Render the cryptomatte again with 32-bit float channels.",
                path,
                type_name,
                ", ".join(half),
            )
    return found


def _image_source(
    parts: Sequence[Part],
    layer_refs: Mapping[str, tuple[ChannelRef, ...]],
    cryptomattes: Mapping[str, Cryptomatte],
) -> ImageSource:
    """The first rule that applies: a part with unprefixed R, G, B; one with unprefixed Y; the file's first layer."""
    for rule, names in (("rgb", ("R", "G", "B")), ("luminance", ("Y",))):
        for part in parts:
            if set(names) <= set(part.channel_names):
                return ImageSource(part.index, tuple((part.index, name) for name in names), rule)
    first = (0, parts[0].channel_names[0])
    # A channel's preview or level comes before the layer group that repeats it.
    entries = [*layer_refs.values(), *(refs for found in cryptomattes.values() for refs in found.entries().values())]
    return ImageSource(0, next(refs for refs in entries if first in refs)[:3], "first_layer")


def _float32(planes: Sequence[np.ndarray], output: str, path) -> list[np.ndarray]:
    """Copies of ``planes`` as float32, with a warning when a uint value is too large to be exact."""
    if any(plane.dtype.kind == "i" and plane.max() > FLOAT32_EXACT_INTEGERS for plane in planes):
        logger.warning(
            "%s: the %s output holds integers above 2^24 (16777216), which float32 rounds; layers has them exactly",
            path,
            output,
        )
    return [plane.astype(np.float32) for plane in planes]


def _image(planes: Sequence[np.ndarray], path) -> torch.Tensor:
    """[1,h,w,3] from 1 to 3 planes, as LoadExrLayerByName's Auto does: (c, c, c), (c0, c1, 0) or (c0, c1, c2)."""
    planes = _float32(planes, "image", path)
    if len(planes) == 1:
        planes = planes * 3
    elif len(planes) == 2:
        planes = [*planes, np.zeros_like(planes[0])]
    return torch.from_numpy(np.stack(planes, -1)[None])


def _alpha(part: Part, plane, frame: Window, normalize: bool, path) -> torch.Tensor:
    """[1,h,w]: the part's unprefixed A, or else 1 inside the part's data window and 0 outside it."""
    if "A" not in part.channel_names:
        inside = np.ones((part.data_window.height, part.data_window.width), np.float32)
        return torch.from_numpy(place(inside, part.data_window, frame)[None])
    stored = plane((part.index, "A"))
    (alpha,) = _float32([stored], "alpha", path)
    if normalize and stored.dtype.kind == "f":
        alpha = alpha.clip(0, 1)
    return torch.from_numpy(alpha[None])


# ---------------------------------------------------------------- normalize


def _min_max(planes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """The planes scaled together to 0-1; unchanged when they are constant or hold a NaN, as in 0.4.2."""
    low = np.min([plane.min() for plane in planes])
    span = np.max([plane.max() for plane in planes]) - low
    return [(plane - low) / span for plane in planes] if span > 0 else list(planes)


def _max_abs(planes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """The planes divided by their largest absolute value, which keeps signs, zeros and relative lengths."""
    largest = np.max([np.abs(plane).max() for plane in planes])
    return [plane / largest for plane in planes] if largest > 0 else list(planes)


def _clamp(planes: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [plane.clip(0, 1) for plane in planes]


def _scale(planes: Sequence[np.ndarray], together: Sequence[int], how) -> list[np.ndarray]:
    """``planes`` with those at ``together`` put through ``how`` as one. uint planes are IDs: never touched."""
    out = list(planes)
    together = [index for index in together if planes[index].dtype.kind == "f"]
    if together:
        with np.errstate(all="ignore"):  # Inf in the file gives NaN here, as it did in torch
            for index, plane in zip(together, how([planes[index] for index in together])):
                out[index] = plane
    return out


def _is_one_thing(names: Sequence[str]) -> bool:
    """Whether three unprefixed channels are one colour or vector, not three kinds of data."""
    triples = (*COLOUR_TRIPLES, ("red", "green", "blue"), *VECTOR_TRIPLES)
    return set(names) <= set(RGBA_CHANNELS) or any(set(names) == set(triple) for triple in triples)


def _named_together(names: Sequence[str]) -> tuple[list[int], bool]:
    """(indices, is a vector) of the channels 0.4.2 picked by name: RGB, else XYZ, else a ``Z`` alone, else none."""
    for triple in (*COLOUR_TRIPLES, *VECTOR_TRIPLES, ("Z",)):
        if set(triple) <= set(names):
            return [names.index(name) for name in triple], triple in VECTOR_TRIPLES
    return [], False


def _normalized(planes: Sequence[np.ndarray], key: str, part: Part, channels: Sequence[str]) -> list[np.ndarray]:
    """One layer's data-window planes after ``normalize``.

    Where 0.4.2 had a correctly named layer for a channel, this gives the same
    values. Where it dropped the channel, or had it only under a wrong name
    (depth as ``<part>_alpha``), the channel gets what suits it.

    Which channels are min-max scaled together; the first rule that fits:

    1. One channel: itself. Not an alpha that had no layer of its own in 0.4.2
       (``A`` beside prefixed channels, or any alpha beside others in a later
       part): clamped, see below.
    2. A prefix group of part 0: RGB, else XYZ (divided by its largest absolute
       value instead), else ``Z`` alone, else the first three. Not for 3 or
       more channels whose key is the part's name and not the prefix: see 3.
    3. The layer with a named part's first three channels: those three, as in
       0.4.2's layer of the part's name. Not for unprefixed data in part 0
       (``Z, ZBack, id``), which also had a layer per channel: see 4.
    4. Other unprefixed channels of part 0: R, G and B.
    5. Layers 0.4.2 dropped: RGB, else XYZ, else ``Z`` alone, else the first
       three that are not alpha.

    Each channel left over is min-max scaled by itself, or clamped to 0-1 if it
    is alpha. An unprefixed ``a`` or ``alpha`` of part 0 also had its own,
    scaled layer: it is clamped only as the part's 4th channel, where 0.4.2 had
    it as ``<part>_alpha`` too. Only alpha is ever clamped.
    """
    names = [short_channel_name(channel) for channel in channels]
    prefix = channels[0].rpartition(".")[0]
    first = list(range(len(names)))[:3]
    has_part_first = part.name is not None and len(names) >= 3 and tuple(channels[:3]) == part.channel_names[:3]
    had_own_layers = part.index == 0 and not prefix  # all but R, G, B and A
    had_own_alpha = len(part.channel_names) == 1 or (part.index == 0 and channels[0] != "A")
    picked, is_vector = _named_together(names)
    how = _min_max
    if len(names) == 1 and (names[0] not in ALPHA_CHANNEL_NAMES or had_own_alpha):
        together = first
    elif prefix and part.index == 0 and (key != part.name or prefix == part.name or len(names) < 3):
        together = picked or first
        how = _max_abs if is_vector else _min_max
    elif has_part_first and (not had_own_layers or _is_one_thing(names[:3])):
        together = first
    elif had_own_layers:
        together = [index for index, name in enumerate(names) if name in ("R", "G", "B")]
    else:
        together = picked or [index for index, name in enumerate(names) if name not in ALPHA_CHANNEL_NAMES][:3]
    out = _scale(planes, together, how)

    for index, name in enumerate(names):
        if index not in together:
            own_layer = had_own_layers and name != "A" and channels[index] not in part.channel_names[3:4]
            out = _scale(out, [index], _clamp if name in ALPHA_CHANNEL_NAMES and not own_layer else _min_max)
    return out


# ---------------------------------------------------------------- metadata


def _file_metadata(path, parts: Sequence[Part]) -> dict[str, Any]:
    """The keys 0.4.2 had that describe the file itself."""
    return {
        "subimages": [
            {
                "index": part.index,
                "name": "default" if part.name is None else part.name,
                "width": part.data_window.width,
                "height": part.data_window.height,
                "channels": len(part.channels),
                "channel_names": list(part.channel_names),
                "extra_attributes": dict(part.attributes),
            }
            for part in parts
        ],
        "is_multipart": len(parts) > 1,
        "subimage_count": len(parts),
        "file_path": str(path),
    }


def _parts_metadata(
    parts: Sequence[Part],
    layer_refs: Mapping[str, tuple[ChannelRef, ...]],
    cryptomattes: Mapping[str, Cryptomatte],
) -> list[dict[str, Any]]:
    """Every part with its channels, each with the name ``layer names`` gives the entry it is in."""
    landed = {ref: key for key, refs in layer_refs.items() for ref in refs}
    for found in cryptomattes.values():
        for key, refs in found.entries().items():
            for ref in refs:  # the preview or level first; the layer group only repeats it
                landed.setdefault(ref, f"crypto:{key}")
    return [
        {
            "index": part.index,
            "name": part.name,
            "view": part.view,
            "data_window": part.data_window.as_dict(),
            "channels": [{"name": c.name, "type": c.type, "layer": landed[part.index, c.name]} for c in part.channels],
        }
        for part in parts
    ]


def _cryptomatte_metadata(found: Cryptomatte) -> dict[str, Any]:
    """One type's metadata. ``part`` holds its first rank channel (amendment 13), or else its first preview channel.

    ``rank_channels`` is in ``<type>_layer_group`` order, None for a channel the file lacks.
    """
    refs = [ref for ref in (*found.rank_channels, *found.preview) if ref is not None]
    return {
        "key": found.key,
        "part": refs[0][0] if refs else None,
        "hash": found.hash,
        "conversion": found.conversion,
        "levels": sorted(found.levels),
        "rank_channels": [ref and ref[1] for ref in found.rank_channels],
        "preview_channels": [name for _, name in found.preview_channels],
        "manifest": found.manifest,
        "manif_file": found.manif_file,
        "manifest_error": found.manifest_error,
    }


def _json_safe(value: Any) -> Any:
    """``value`` as strict JSON can hold it: no OpenImageIO or numpy types.

    JSON has no NaN or infinity, so those become "NaN", "Infinity" and "-Infinity".
    """
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    return value if value is None or isinstance(value, (str, int, float)) else str(value)


def metadata_json(metadata: Mapping[str, Any]) -> str:
    """The ``metadata`` output: strict JSON, which browsers can parse too."""
    return json.dumps(_json_safe(metadata), allow_nan=False)


class ExrProcessor:
    """What the EXR loader nodes call."""

    @staticmethod
    def check_oiio_availability():
        """Check if OpenImageIO is available"""
        if not OIIO_AVAILABLE:
            raise ImportError("OpenImageIO is required for EXR loading but not available")

    @staticmethod
    def process_exr_data(
        image_path: str,
        normalize: bool,
        node_id: str | None = None,
        layer_data: dict | None = None,
        window: str | Window = DEFAULT_WINDOW_MODE,
    ) -> dict:
        """``load_exr`` as a node result: ``{"ui": ..., "result": ...}``, with the preview in ``ui["images"]``.

        ``node_id`` and ``layer_data`` are ignored; the file is always read.
        """
        if image_path is None:
            raise ValueError("image_path cannot be None. This may indicate a missing frame in the sequence.")
        loaded = load_exr(image_path, normalize, window)
        debug_log(logger, "info", f"Loaded {len(loaded.layers)} layers: {format_layer_names(list(loaded.layers))}",
                  f"Available EXR layers: {list(loaded.layers)}, cryptomatte: {list(loaded.cryptomatte)}")
        result = [*loaded[:-1], metadata_json(loaded.metadata)]
        preview = generate_preview_for_comfyui(loaded.image, image_path, is_sequence=False, frame_index=0)
        return {"ui": {"images": preview or [], **image_ui(loaded.image)}, "result": result}
