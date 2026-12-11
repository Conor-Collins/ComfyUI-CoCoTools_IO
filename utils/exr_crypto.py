"""Cryptomatte detection for the EXR loaders (T23 design §1, ticket T29).

Pure module: standard library only, no ComfyUI, torch, numpy or OpenImageIO.
The loader reads the header and passes it in; this module says which channels
form each cryptomatte, in which order, and what its manifest is.

    found = find_cryptomattes(parts, exr_path)   # {type name: Cryptomatte}
    claimed = claimed_channels(found)            # {(part index, channel name)}
    for key, channels in found["CryptoObject"].entries().items(): ...

``parts`` is the file's parts in file order (the index of a part is its OIIO
subimage index). Each part is a ``PartHeader(name, channels, attributes)`` or
any ``(name, channels, attributes)`` triple: the part name or None, the full
channel names in OpenImageIO's order, and the header attributes as
``{attribute name: value}`` (OpenImageIO's ``extra_attribs``). A channel is
referred to as ``(part index, full channel name)``; channel names are unique
only within a part.

What the Cryptomatte specification 1.2.0 (``specification/cryptomatte_specification.pdf``
in github.com/Psyop/Cryptomatte) fixes, and this module follows:

- Layers are ``{typename}``, ``{typename}00``, ``{typename}01``, ... ("Layer
  naming"). Level NN holds r = ID of rank 2NN, g = its coverage, b = ID of rank
  2NN+1, a = its coverage ("Channel contents"). The ``{typename}`` preview is
  deprecated and may be black or missing.
- Each type has ``cryptomatte/<key>/name``, ``hash`` and ``conversion``, and
  optionally ``manifest`` (JSON) or ``manif_file`` (a JSON sidecar, relative to
  the EXR's directory; manifest values are "always 8 digits of hexadecimal").
  ``<key>`` is any string of at most 7 characters, only
  suggested to be a hash of the name ("Metadata"); it is read, never derived.
- An ID of 0 means no object ("Hash"), so a missing channel reads as zeros.

Detection: a type comes from a ``cryptomatte/<key>/name`` attribute in any part
(Nuke's ``exr/cryptomatte/`` prefix too, as the reference decoder accepts). The
rank channels are ``<name>`` + two digits + ``.`` + r, g, b, a, red, green,
blue or alpha (the suffix in any case); the preview channels are ``<name>.``
+ the same suffixes. Only a file with no ``cryptomatte/*`` attribute at all
falls back to the pack's old name test (``ExrProcessor.is_cryptomatte_layer``),
with a warning; the specification and its reference decoder have no such
fallback.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

log = logging.getLogger(__name__)

ChannelRef = tuple[int, str]  # (part index, full channel name)

# Channel suffix, lower-cased -> position in canonical r, g, b, a order.
COMPONENTS = {"r": 0, "red": 0, "g": 1, "green": 1, "b": 2, "blue": 2, "a": 3, "alpha": 3}

# The specification's values for the required hash and conversion attributes.
SPEC_HASH = "MurmurHash3_32"
SPEC_CONVERSION = "uint32_to_float32"

# "exr/" is how Nuke shows EXR metadata; the reference decoder accepts both
# (CRYPTO_METADATA_LEGAL_PREFIX in nuke/cryptomatte_utilities.py).
METADATA_PREFIXES = ("cryptomatte/", "exr/cryptomatte/")
_METADATA_ATTRIBUTE = re.compile(r"(?:exr/)?cryptomatte/([^/]+)/([^/]+)")
_LEVEL_DIGITS = re.compile(r"[0-9]{2}")
_NAME_WITH_LEVEL = re.compile(r"(.+)([0-9]{2})")
# A manifest value: the hexadecimal digits of the float32 ID's bits ("Manifest").
_HEX_ID = re.compile(r"[0-9a-fA-F]{1,8}")
_UNSET = object()

LAYER_GROUP_SUFFIX = "_layer_group"


class PartHeader(NamedTuple):
    """One part of the file, as ``find_cryptomattes`` takes it."""

    name: str | None
    channels: Sequence[str]
    attributes: Mapping[str, Any]


@dataclass(frozen=True)
class Cryptomatte:
    """One cryptomatte type found in a file.

    ``levels`` maps each level number NN present in the file to its (r, g, b,
    a) channels, None where the file has no such channel; ``preview`` is the
    deprecated ``<name>`` layer's (r, g, b, a) the same way. The metadata
    fields are None for a type found by the name fallback (``from_metadata``
    False). ``manifest`` is the manifest as ``{name: 8 lowercase hex digits}``,
    without names for ID 0, which is no object; None when the file has no
    manifest or it could not be read. ``manifest_error``
    says what went wrong: why the manifest is None, or, when a refused
    ``manif_file`` fell back to the inline manifest, why it was refused. Both
    are None when the file simply has no manifest, which the specification
    allows. ``manif_file`` is the attribute as written.
    """

    name: str
    levels: Mapping[int, tuple[ChannelRef | None, ...]]
    preview: tuple[ChannelRef | None, ...] = (None, None, None, None)
    key: str | None = None
    hash: str | None = None
    conversion: str | None = None
    manifest: Mapping[str, str] | None = None
    manif_file: str | None = None
    manifest_error: str | None = None
    from_metadata: bool = True

    @property
    def preview_channels(self) -> tuple[ChannelRef, ...]:
        """The preview channels the file has, in r, g, b, a order."""
        return tuple(ref for ref in self.preview if ref is not None)

    def level_channels(self, level: int) -> tuple[ChannelRef | None, ...]:
        """Level ``level``'s (r, g, b, a) channels: ID and coverage of rank 2NN, then of rank 2NN+1.

        None marks a channel the file lacks, read as zeros, so every position
        keeps its meaning (a missing g does not move rank 2NN+1's ID into it).
        """
        return tuple(self.levels.get(level, (None, None, None, None)))

    @property
    def rank_channels(self) -> tuple[ChannelRef | None, ...]:
        """The ``<name>_layer_group`` channels: 4 per level, levels in order.

        Channel 2k is the ID and 2k+1 the coverage of the k-th rank. None marks
        a channel the file lacks, to be read as zeros: ID 0 with coverage 0
        adds nothing. A file whose levels run 00, 01, ... without a gap has rank
        k at channel 2k, as the specification numbers them.
        """
        return tuple(ref for level in sorted(self.levels) for ref in self.levels[level])

    @property
    def channels(self) -> frozenset[ChannelRef]:
        """Every channel this type claims."""
        refs = (*self.preview, *(ref for slots in self.levels.values() for ref in slots))
        return frozenset(ref for ref in refs if ref is not None)

    def entries(self) -> dict[str, tuple[ChannelRef | None, ...]]:
        """The CRYPTOMATTE dict entries of this type (design §1, output 2), key -> channels in tensor order.

        ``<name>``: the deprecated preview, if the file has one, with only the
        channels it has. ``<name>NN``: each level, always 4 channels
        (``level_channels``). ``<name>_layer_group``: ``rank_channels``.
        """
        entries: dict[str, tuple[ChannelRef | None, ...]] = {}
        if self.preview_channels:
            entries[self.name] = self.preview_channels
        for level in sorted(self.levels):
            entries[f"{self.name}{level:02d}"] = self.level_channels(level)
        if self.levels:
            entries[self.name + LAYER_GROUP_SUFFIX] = self.rank_channels
        return entries


def find_cryptomattes(parts: Iterable[PartHeader | Sequence[Any]], exr_path=None) -> dict[str, Cryptomatte]:
    """Every cryptomatte type in the file, by type name, sorted by name.

    ``exr_path`` is where the file is; a ``manif_file`` sidecar is read from
    its directory. Never raises for what the file holds: a missing or bad
    manifest is recorded in ``manifest_error`` and logged.
    """
    parts = _part_headers(parts)
    claimed: set[ChannelRef] = set()
    found: dict[str, Cryptomatte] = {}
    if _has_metadata(parts):
        metadata = _metadata(parts)
        names = frozenset(fields["name"] for fields in metadata.values() if isinstance(fields.get("name"), str))
        for key, fields, ignored in _types(metadata):
            if ignored:
                log.warning("cryptomatte/%s %s", key, ignored)
            else:
                found[fields["name"]] = _from_metadata(parts, key, fields, claimed, exr_path, names)
    else:
        names = frozenset(_names_by_heuristic(parts))
        for name in sorted(names):
            levels, preview = _collect(parts, name, claimed, names)
            if levels:
                found[name] = Cryptomatte(name=name, levels=levels, preview=preview, from_metadata=False)
        if found:
            log.warning("no cryptomatte/* metadata; detected by channel name only: %s", ", ".join(sorted(found)))
    return dict(sorted(found.items()))


def manifest_files(parts: Iterable[PartHeader | Sequence[Any]], exr_path) -> list[str]:
    """The ``manif_file`` sidecars ``find_cryptomattes`` reads, as resolved paths, whether or not they exist.

    Only the header is looked at, and nothing is read or logged: the loader's
    cache key (``LoadExr.IS_CHANGED``) uses it to notice a sidecar that changed,
    appeared or went away. A ``manif_file`` that is refused is not followed,
    so it is not listed.
    """
    parts = _part_headers(parts)
    if not _has_metadata(parts):
        return []
    sidecars = (_sidecar(fields, exr_path)[0] for _, fields, ignored in _types(_metadata(parts)) if not ignored)
    return [path for path in sidecars if path is not None]


def claimed_channels(cryptomattes: Mapping[str, Cryptomatte]) -> frozenset[ChannelRef]:
    """Every channel the cryptomattes claim, as (part index, channel name); the layers take the rest."""
    return frozenset(ref for cryptomatte in cryptomattes.values() for ref in cryptomatte.channels)


def entry_keys(name: str, levels: Iterable[int], has_preview: bool) -> list[str]:
    """The CRYPTOMATTE dict keys of a type with these levels, as ``Cryptomatte.entries`` names them."""
    level_keys = [f"{name}{level:02d}" for level in sorted(levels)]
    return [*([name] if has_preview else []), *level_keys, *([name + LAYER_GROUP_SUFFIX] if level_keys else [])]


def type_of_entry(key: str, keys: Collection[str]) -> str:
    """The type name that ``key`` of a CRYPTOMATTE dict belongs to, judged by the dict's ``keys`` alone.

    As in ``_collect``, a key that is a type's own name is that type's preview
    and not another's level: with types ``A`` and ``A12``, ``A12`` belongs to
    ``A12``. Keys cannot show a type that has only a preview, so without its
    layer group ``A12`` is taken for level 12 of ``A``; the loader's metadata
    tells them apart (``entry_keys``).
    """
    own_group = key + LAYER_GROUP_SUFFIX in keys
    stem = key.removesuffix(LAYER_GROUP_SUFFIX)
    if stem != key and (not own_group or any(_type_of_level(other) == stem for other in keys)):
        return stem
    level_of = _type_of_level(key)
    return level_of if not own_group and level_of and level_of + LAYER_GROUP_SUFFIX in keys else key


def _type_of_level(key: str) -> str | None:
    match = _NAME_WITH_LEVEL.fullmatch(key)
    return match[1] if match else None


def looks_like_cryptomatte(name: str) -> bool:
    """The pack's old name test (``ExrProcessor.is_cryptomatte_layer``), used only without metadata."""
    lower = name.lower()
    return (
        "cryptomatte" in lower
        or any(piece.startswith("crypto") for piece in lower.split("."))
        or any(word in lower for word in ("cryptoasset", "cryptomaterial", "cryptoobject", "cryptoprimvar"))
    )


def _part_headers(parts: Iterable[PartHeader | Sequence[Any]]) -> list[PartHeader]:
    return [PartHeader(name, tuple(channels), attributes) for name, channels, attributes in parts]


def _has_metadata(parts: Sequence[PartHeader]) -> bool:
    """Whether any part has a ``cryptomatte/*`` attribute; without one, only the name fallback finds types."""
    return any(attribute.startswith(METADATA_PREFIXES) for part in parts for attribute in part.attributes)


def _types(metadata: Mapping[str, Mapping[str, Any]]) -> Iterable[tuple[str, Mapping[str, Any], str | None]]:
    """(key, fields, why it is ignored or None) for each ``cryptomatte/<key>``, in key order.

    A key without a name, or repeating the type name of an earlier key, is ignored.
    """
    seen: set[str] = set()
    for key, fields in metadata.items():
        name = fields.get("name")
        if not isinstance(name, str) or not name:
            yield key, fields, "has no name attribute; it is ignored"
        elif name in seen:
            yield key, fields, f"repeats type name {name!r}; ignored"
        else:
            seen.add(name)
            yield key, fields, None


def _split(channel: str) -> tuple[str, int] | None:
    """``("layer", component)`` for a channel named ``layer.<r|g|b|a|red|green|blue|alpha>``, else None."""
    stem, dot, suffix = channel.rpartition(".")
    component = COMPONENTS.get(suffix.lower())
    return (stem, component) if dot and stem and component is not None else None


def _metadata(parts: Sequence[PartHeader]) -> dict[str, dict[str, Any]]:
    """``{key: {field: value}}`` from the ``cryptomatte/<key>/<field>`` attributes of every part.

    A field the file repeats keeps its first value: parts in file order, and
    within a part ``cryptomatte/`` before ``exr/cryptomatte/``, since spec 1.2.0
    made the plain form the standard one ("Removed Nuke-specific 'exr/' prefix").
    """
    found: dict[str, dict[str, Any]] = {}
    for part in parts:
        for attribute in sorted(part.attributes, key=lambda name: (name.startswith("exr/"), name)):
            match = _METADATA_ATTRIBUTE.fullmatch(attribute)
            if match:
                found.setdefault(match[1], {}).setdefault(match[2], part.attributes[attribute])
    return dict(sorted(found.items()))


def _from_metadata(
    parts, key: str, fields: Mapping[str, Any], claimed: set[ChannelRef], exr_path, names
) -> Cryptomatte:
    """The type ``cryptomatte/<key>/*`` describes, claiming its channels. Problems are logged, never raised."""
    name = fields["name"]
    levels, preview = _collect(parts, name, claimed, names)
    if not levels and not any(preview):
        log.warning("cryptomatte %r (cryptomatte/%s) has no channels in the file", name, key)
    for field, expected in (("hash", SPEC_HASH), ("conversion", SPEC_CONVERSION)):
        if fields.get(field) != expected:
            log.warning("cryptomatte %r has %s %r; the specification has %r", name, field, fields.get(field), expected)
    manifest, error = _manifest(fields, exr_path)
    if error:
        log.warning("cryptomatte %r: %s", name, error)
    return Cryptomatte(
        name=name,
        levels=levels,
        preview=preview,
        key=key,
        hash=fields.get("hash"),
        conversion=fields.get("conversion"),
        manifest=manifest,
        manif_file=fields.get("manif_file"),
        manifest_error=error,
    )


def _names_by_heuristic(parts: Sequence[PartHeader]) -> list[str]:
    """Type names of files without metadata: ``<name>NN.<component>`` channels whose name passes the old test."""
    names: list[str] = []
    for part in parts:
        for channel in part.channels:
            split = _split(channel)
            match = split and _NAME_WITH_LEVEL.fullmatch(split[0])
            if match and looks_like_cryptomatte(match[1]) and match[1] not in names:
                names.append(match[1])
    return names


def _collect(parts: Sequence[PartHeader], name: str, claimed: set[ChannelRef], names=frozenset()):
    """The levels and preview of type ``name``, claiming their channels.

    Each (level, component) takes the first matching channel in file order.
    The view is that of the first part holding any channel of this type
    (``view`` attribute, None when absent); channels in parts of another view
    stay with the layers, so a stereo file's second view does not mix in. A
    channel another type already claimed is skipped, and a layer that is
    exactly another type's name (``names``) is that type's preview, never a
    level of this one: types ``A`` and ``A12`` both keep ``A12.r``.
    """
    levels: dict[int, list[ChannelRef | None]] = {}
    preview: list[ChannelRef | None] = [None] * 4
    view: Any = _UNSET
    left_out: list[ChannelRef] = []
    for index, part in enumerate(parts):
        for channel in part.channels:
            split = _split(channel)
            if split is None or (index, channel) in claimed:
                continue
            stem, component = split
            if stem == name:
                level = None
            elif stem.startswith(name) and _LEVEL_DIGITS.fullmatch(stem[len(name) :]) and stem not in names:
                level = int(stem[len(name) :])
            else:
                continue
            part_view = part.attributes.get("view")
            if view is _UNSET:
                view = part_view
            slots = preview if level is None else levels.setdefault(level, [None] * 4)
            if part_view != view or slots[component] is not None:
                left_out.append((index, channel))
                continue
            slots[component] = (index, channel)
            claimed.add((index, channel))
    if left_out:
        log.warning("cryptomatte %r: channels left to the layers (another view or a repeated name): %s", name, left_out)
    return {level: tuple(slots) for level, slots in sorted(levels.items()) if any(slots)}, tuple(preview)


def _manifest(fields: Mapping[str, Any], exr_path) -> tuple[dict[str, str] | None, str | None]:
    """(manifest, error), as the reference decoder chooses: a non-empty ``manif_file`` first, else ``manifest``.

    A ``manif_file`` this module refuses to follow (see ``_sidecar_path``)
    falls back to the inline manifest, keeping the refusal as the error. A
    sidecar that is followed but missing or bad gives no manifest, with no
    fallback, as in the reference decoder.
    """
    path, refusal = _sidecar(fields, exr_path)
    if path is not None:
        if not os.path.isfile(path):  # also keeps open() off a FIFO, which would block
            return None, f"the manifest file {path} is missing or not a regular file"
        try:
            with open(path, encoding="utf-8-sig") as handle:
                text = handle.read()
        except OSError as exc:
            return None, f"cannot read the manifest file {path}: {exc.strerror or exc}"
        except UnicodeDecodeError as exc:
            return None, f"the manifest file {path} is not UTF-8: {exc}"
        manifest, error = _parse_manifest(text)
        return manifest, (f"the manifest file {path} {error}" if error else None)
    if "manifest" not in fields:
        return None, refusal
    text = fields["manifest"]
    if not isinstance(text, str):
        error = f"the manifest attribute is a {type(text).__name__}, not a JSON string"
        manifest = None
    else:
        manifest, error = _parse_manifest(text)
        error = f"the manifest attribute {error}" if error else None
    return manifest, "; ".join(message for message in (refusal, error) if message) or None


def _sidecar(fields: Mapping[str, Any], exr_path) -> tuple[str | None, str | None]:
    """(path, refusal) of the ``manif_file`` sidecar to read: both None when ``manif_file`` is absent or empty."""
    manif_file = fields.get("manif_file")
    if manif_file is None or manif_file == "":
        return None, None
    return _sidecar_path(manif_file, exr_path)


def _sidecar_path(manif_file: Any, exr_path) -> tuple[str | None, str | None]:
    """(path, refusal): ``manif_file`` resolved in the EXR's directory, which it may not leave.

    Symbolic links are resolved on both sides first, so a link inside the
    directory cannot lead the read outside it.
    """
    if not isinstance(manif_file, str):
        return None, f"manif_file is {manif_file!r}, not a file name"
    if exr_path is None:
        return None, f"manif_file {manif_file!r} names a sidecar, but no EXR path was given to find it from"
    if "\\" in manif_file:
        # The reference decoder refuses these too ("Back-slashes not allowed").
        return None, f"manif_file {manif_file!r} has a back-slash; the specification takes a relative path with '/'"
    directory = os.path.realpath(os.path.dirname(os.path.abspath(os.fspath(exr_path))))
    path = os.path.realpath(os.path.join(directory, manif_file))
    try:
        inside = os.path.commonpath([directory, path]) == directory
    except ValueError:  # another drive, on Windows
        inside = False
    if not inside:
        return None, f"manif_file {manif_file!r} leads outside the EXR's directory {directory}"
    return path, None


def _parse_manifest(text: str) -> tuple[dict[str, str] | None, str | None]:
    """(manifest, error): a JSON object of name -> hexadecimal ID, else None and what is wrong.

    A name with ID 0 is left out: 0 means no object ("Hash").
    """
    try:
        manifest = json.loads(text)
    except (ValueError, RecursionError) as exc:
        return None, f"is not valid JSON: {exc}"
    if not isinstance(manifest, dict):
        return None, f"is a JSON {type(manifest).__name__}, not an object of name: hexadecimal ID"
    for name, value in manifest.items():
        if not isinstance(value, str) or not _HEX_ID.fullmatch(value):
            return None, f"maps {name!r} to {value!r}, not a hexadecimal 32-bit ID"
    # The specification writes IDs as "always 8 digits of hexadecimal" ("Manifest").
    return {name: f"{int(value, 16):08x}" for name, value in manifest.items() if int(value, 16)}, None
