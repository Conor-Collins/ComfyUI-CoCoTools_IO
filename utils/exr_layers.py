"""EXR layer keys: which channels form each layer, and which layer a name selects.

The T23 design's rules (§1 "Layer keys" and "LoadExrLayerByName" name
resolution, decisions D2 and D4) as pure functions, shared by the loader and
the layer nodes. Nothing here imports ComfyUI, torch or OpenImageIO: the caller
reads the header and passes plain names.

``parts`` is the file's parts in file order; part ``i`` is OpenImageIO subimage
``i``. Each part is a ``(name, channel names)`` pair: the part's ``name``
attribute (None when it has none) and its channel names in OpenImageIO's order.
``ExrPartChannels`` is that pair with field names; a plain tuple works as well.

``group_channels(parts, claimed)`` puts every channel the cryptomatte detection
did not claim into exactly one layer key:

- Single-part file: unprefixed R, G, B, A form ``rgba``; any other unprefixed
  channel ``n`` forms ``n``; a channel ``p.c``, split at the last dot, goes to
  ``p``. The part name is ignored. A prefixed group whose key equals a key
  formed by unprefixed channels (``Z`` and ``Z.*``; R, G, B, A and ``rgba.*``)
  gets ``#0`` appended, so it stays a layer of its own.
- Multipart file: each part ``P``'s channels are grouped by prefix, the
  unprefixed ones together. A part with one group is keyed ``P``; otherwise
  the unprefixed group is ``P`` and each prefixed group ``P.p``. A key an
  earlier part already took gets ``#<part index>`` appended. A part whose
  channels are all claimed gives no key.

A key that is still taken after ``#<part index>`` gets it appended again. A
channel whose prefix is empty (``.R``) counts as unprefixed, so no key is ever
empty.

``resolve_layer_name(keys, channels_by_key, name)`` finds the layer, or the one
channel, that a user's name selects. It never guesses: a name that matches
nothing, or matches several candidates, raises a ValueError listing the keys.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import NamedTuple

RGBA_KEY = "rgba"
RGBA_CHANNELS = ("R", "G", "B", "A")
ALPHA_ALIAS_SUFFIX = "_alpha"
ALPHA_CHANNEL_NAMES = ("A", "a", "alpha")
COLLISION_MARK = "#"


class ExrPartChannels(NamedTuple):
    """One part of an EXR file: its ``name`` attribute (None if absent) and its channel names in OpenImageIO's order."""

    name: str | None
    channels: tuple[str, ...]


class LayerChannels(NamedTuple):
    """One layer: the index of the part its channels come from, and their full names in tensor order."""

    part: int
    channels: tuple[str, ...]


def short_channel_name(channel: str) -> str:
    """A channel's name within its layer, the text after the last dot: ``"N.X"`` -> ``"X"``, ``"Z"`` -> ``"Z"``.

    ``<key>.<short name>`` selects that one channel in ``resolve_layer_name``.
    """
    return channel.rpartition(".")[2]


def group_channels(
    parts: Iterable[tuple[str | None, Sequence[str]]],
    claimed: Collection[tuple[int, str]] = frozenset(),
) -> dict[str, LayerChannels]:
    """Group every channel not in ``claimed`` into layers: ``{key: LayerChannels(part, full channel names)}``.

    ``claimed`` holds the channels the cryptomatte detection took, as
    ``(part index, channel name)`` pairs: names repeat across the parts of a
    multipart file (``forward.u`` is in both ``forward_left`` and
    ``forward_right``), so a bare name would be ambiguous. Claimed channels go
    to no layer, and are left out before a part's groups are counted.

    A layer's channels keep the order given (OpenImageIO's, which puts R, G, B,
    A first). Keys come in the order of their first channel.

    Raises ValueError when a claimed pair names no channel of the file, a
    channel name is empty or repeats within a part, or a part of a multipart
    file has no name (OpenEXR requires one); TypeError for a malformed part.
    """
    parts = [_checked_part(index, part) for index, part in enumerate(parts)]
    claimed = _checked_claims(parts, claimed)
    multipart = len(parts) > 1
    layers: dict[str, LayerChannels] = {}
    for index, (part_name, channels) in enumerate(parts):
        if multipart and not (isinstance(part_name, str) and part_name):
            raise ValueError(f"part {index} of this multipart EXR has no name; OpenEXR requires one")
        # (prefixed, group name) -> channels, in the order of each group's first channel.
        groups: dict[tuple[bool, str], list[str]] = {}
        for channel in channels:
            if (index, channel) not in claimed:
                groups.setdefault(_group_of(channel, multipart), []).append(channel)
        # Single-part keys formed by unprefixed channels, which a prefixed group must not take.
        unprefixed = set() if multipart else {group for prefixed, group in groups if not prefixed}
        for (prefixed, group), members in groups.items():
            if not multipart:
                key = group
            elif not prefixed or len(groups) == 1:
                key = part_name
            else:
                key = f"{part_name}.{group}"
            while key in layers or (prefixed and key in unprefixed):
                key += f"{COLLISION_MARK}{index}"
            layers[key] = LayerChannels(index, tuple(members))
    return layers


def resolve_layer_name(
    keys: Iterable[str],
    channels_by_key: Mapping[str, Sequence[str] | LayerChannels | int],
    name: str,
) -> tuple[str, int | None]:
    """The layer, or the one channel, that ``name`` selects: ``(key, None)`` or ``(key, channel index)``.

    ``keys`` are the keys to choose from, e.g. a ``layers`` dict. ``channels_by_key``
    gives a key's channel names in tensor order, full (``"N.X"``) or short
    (``"X"``); ``group_channels``' result can be passed as it is. A key it
    leaves out can still be selected whole, but has no ``_alpha`` alias and no
    ``<key>.<channel>`` names. A channel count (int) instead of names means the
    names are unknown: ``<key>_alpha`` is then the 4th channel when there are 4
    or more, and an unmatched name's error says to connect the loader's metadata.

    The rules (T23 §1 rules 2-6, decision D4), in order:

    - a key: the whole layer;
    - ``<key>_alpha``: the key's channel named A, a or alpha, or else its 4th
      channel when it has 4 or more;
    - ``<key>.<channel>``, split at the last dot: that channel, by short name.

    Resolution runs in two passes. The first tries exact matches, rule by rule;
    the second tries matches ignoring case, rule by rule. So an exact match
    under any rule beats a case-insensitive one under an earlier rule, and a
    key that itself contains dots beats ``<key>.<channel>`` spelled the same.
    The first rule with a match decides: one match is the answer, several raise
    a ValueError naming them, and later rules are not tried; one is never
    picked silently. A name that matches nothing raises a ValueError listing the
    available keys.

    A key typed exactly is never swapped for one that differs only in case: when
    the text before ``_alpha``, or before the last dot, is itself a key, the
    second pass matches that rule only if that key has the channel, and raises
    otherwise. With keys ``m`` (no alpha) and ``M`` (R, G, B, A), ``m_alpha``
    raises.

    Rule 1 of the design, ``"none"`` or ``""`` giving placeholder outputs, is
    the node's: here they are ordinary names. The name is used as given,
    without stripping spaces.
    """
    if not isinstance(name, str):
        raise TypeError(f"layer name must be a str, got {type(name).__name__}")
    keys = list(dict.fromkeys(keys))
    shorts = {key: _short_names(key, channels_by_key[key]) for key in keys if key in channels_by_key}
    # Each rule's candidates: (the name that selects it, (key, channel index or None)).
    whole = [(key, (key, None)) for key in keys]
    alphas = [
        (key + ALPHA_ALIAS_SUFFIX, (key, index)) for key, names in shorts.items() for index in _alpha_indices(names)
    ]
    channels = [
        (f"{key}.{short}", (key, index))
        for key, names in shorts.items()
        for index, short in enumerate(names)
        if short is not None
    ]
    # The key part of the name as typed, under the alias and the channel rule.
    stem, suffix = name[: -len(ALPHA_ALIAS_SUFFIX)], name[-len(ALPHA_ALIAS_SUFFIX) :]
    alpha_of = stem if suffix.casefold() == ALPHA_ALIAS_SUFFIX else None
    channel_of = name.rpartition(".")[0]
    folded = name.casefold()
    for ignore_case in (False, True):
        for candidates, typed_key in ((whole, None), (alphas, alpha_of), (channels, channel_of)):
            hits = [
                found
                for spelling, found in candidates
                if spelling == name or (ignore_case and spelling.casefold() == folded)
            ]
            if ignore_case and typed_key in keys and typed_key not in [key for key, _ in hits]:
                raise _no_match(name, keys, shorts)
            if len(hits) == 1:
                return hits[0]
            if hits:
                meanings = ", ".join(dict.fromkeys(_describe(hit, shorts) for hit in hits))
                raise ValueError(
                    f"Layer name {name!r} is ambiguous: it could mean {meanings}. Type one of those exactly. "
                    f"Available layers: {_listing(keys)}."
                )
    raise _no_match(name, keys, shorts)


def _no_match(name: str, keys: Sequence[str], shorts: Mapping[str, tuple[str | None, ...]]) -> ValueError:
    if any(None in names for names in shorts.values()):
        hint = (
            " Selecting a channel by name ('<layer>.<channel>', or '<layer>_alpha' on a layer with fewer than "
            "4 channels) needs the channel names: connect the EXR loader's 'metadata' output to this node's "
            "'metadata' input."
        )
    elif shorts:
        hint = " Select one channel with '<layer>.<channel>', or a layer's alpha with '<layer>_alpha'."
    else:
        hint = ""
    return ValueError(f"No layer matches {name!r}. Available layers: {_listing(keys)}.{hint}")


def _group_of(channel: str, multipart: bool) -> tuple[bool, str]:
    """The group a channel joins within its part, as (prefixed, name).

    A prefixed channel's group is its prefix. Unprefixed channels share one
    group in a multipart part; in a single-part file R, G, B, A form ``rgba``
    and any other unprefixed channel its own group.
    """
    prefix = channel.rpartition(".")[0]
    if prefix:
        return True, prefix
    if multipart:
        return False, ""
    return False, RGBA_KEY if channel in RGBA_CHANNELS else channel


def _checked_part(index: int, part) -> ExrPartChannels:
    try:
        name, channels = part
    except (TypeError, ValueError):
        raise TypeError(f"part {index}: expected a (name, channel names) pair, got {part!r}") from None
    if isinstance(channels, str):
        raise TypeError(f"part {index}: channel names must be a sequence of str, got the str {channels!r}")
    channels = tuple(channels)
    bad = [channel for channel in channels if not (isinstance(channel, str) and channel)]
    if bad:
        raise ValueError(f"part {index}: channel names must be non-empty str, got {bad!r}")
    repeated = sorted({channel for channel in channels if channels.count(channel) > 1})
    if repeated:
        raise ValueError(f"part {index} lists channel(s) {repeated} more than once")
    return ExrPartChannels(name, channels)


def _checked_claims(parts: Sequence[ExrPartChannels], claimed: Collection[tuple[int, str]]) -> frozenset:
    claimed = frozenset(claimed)
    present = {(index, channel) for index, part in enumerate(parts) for channel in part.channels}
    unknown = claimed - present
    if unknown:
        raise ValueError(
            "claimed channels must be (part index, channel name) pairs naming channels of this file; "
            f"these are not: {sorted(unknown, key=repr)}"
        )
    return claimed


def _short_names(key: str, channels) -> tuple[str | None, ...]:
    """The layer's short channel names in tensor order; None for each channel when only their count is known."""
    if isinstance(channels, int):
        return (None,) * channels
    if isinstance(channels, LayerChannels):
        channels = channels.channels
    if isinstance(channels, str):
        raise TypeError(f"channels of {key!r} must be a sequence of channel names, got the str {channels!r}")
    return tuple(short_channel_name(channel) for channel in channels)


def _alpha_indices(names: Sequence[str | None]) -> list[int]:
    """Where a layer's alpha is: every channel named A, a or alpha, or else the 4th when there are 4 or more."""
    named = [index for index, short in enumerate(names) if short in ALPHA_CHANNEL_NAMES]
    return named or ([3] if len(names) >= 4 else [])


def _describe(found: tuple[str, int | None], shorts: Mapping[str, tuple[str | None, ...]]) -> str:
    key, index = found
    if index is None:
        return repr(key)
    short = shorts[key][index]
    # Without names, only the alias selects a channel.
    return repr(f"{key}{ALPHA_ALIAS_SUFFIX}" if short is None else f"{key}.{short}")


def _listing(keys: Sequence[str]) -> str:
    return ", ".join(repr(key) for key in sorted(keys)) if keys else "none, the file has no layers"
