"""Layer keys and the strict layer-name resolver, utils/exr_layers.py (T28).

The T23 design's Appendix A lists, for 14 files, every layer key with its part
and channels; ``group_channels`` must give exactly those. Cryptomatte channels
are claimed as Appendix A's cryptomatte rows list them (detecting them is
T29's job). Headers are read with OpenImageIO: the audit's layouts as the
harness writes them, the repo's ``img/`` files as committed. The resolver
tests follow T23 §1 "Name resolution" and decision D4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from harness import EXR_FIXTURES, import_pack, read_exr_header

REPO_ROOT = Path(__file__).resolve().parents[1]
RGBA = ("R", "G", "B", "A")
RGB = ("R", "G", "B")


@pytest.fixture
def exr_layers():
    return import_pack("utils.exr_layers")


def _dotted(layer, shorts):
    return tuple(f"{layer}.{short}" for short in shorts)


def _cryptomatte(type_name, preview=RGB, rank=RGBA, levels=3):
    """Appendix A's cryptomatte rows for one type in part 0: the preview ``t`` and the levels ``tNN``.

    The ``t_layer_group`` row repeats the levels' channels, so it adds none.
    """
    rows = {type_name: (0, _dotted(type_name, preview))}
    for level in range(levels):
        rows[f"{type_name}{level:02d}"] = (0, _dotted(f"{type_name}{level:02d}", rank))
    return rows


@dataclass(frozen=True)
class Expected:
    """One file of Appendix A: its part and channel counts, layer rows and cryptomatte rows."""

    parts: int
    channels: int
    layers: dict
    cryptomatte: dict = field(default_factory=dict)

    @property
    def claimed(self):
        return {(part, channel) for part, channels in self.cryptomatte.values() for channel in channels}


CORNELL_BOX = Expected(
    1,
    50,
    {
        "rgba": (0, RGBA),
        **{layer: (0, _dotted(layer, RGB)) for layer in ("DR", "GI", "SSS", "diffuse", "lighting")},
        "normals": (0, _dotted("normals", "XYZ")),
        **{layer: (0, _dotted(layer, RGB)) for layer in ("reflect", "refract", "selfIllum", "specular")},
    },
    _cryptomatte("uCryptoWildcard", preview=RGBA),
)

# Keyed by source: a name in EXR_FIXTURES is generated, an img/ path is the committed file.
APPENDIX_A = {
    "multipart.exr": Expected(
        7,
        23,
        {
            "beauty": (0, RGBA),
            "diffuse": (1, _dotted("diffuse", RGB)),
            "specular.coat": (2, _dotted("coat", RGB)),
            "specular.spec": (2, _dotted("spec", RGB)),
            "uv": (3, ("uv.u", "uv.v")),
            "depth": (4, ("Z",)),
            "normals": (5, _dotted("N", "XYZW")),
            "overscan_rgb": (6, RGB),
        },
    ),
    "multipart_nobeautyfirst.exr": Expected(2, 6, {"uv": (0, ("uv.u", "uv.v")), "beauty": (1, RGBA)}),
    "layers_dotted.exr": Expected(
        1,
        45,
        {
            "rgba": (0, RGBA),
            "Z": (0, ("Z",)),
            "horizon": (0, ("horizon",)),
            "width": (0, ("width",)),
            "CITY SCENE.AO": (0, _dotted("CITY SCENE.AO", RGB)),
            "N": (0, _dotted("N", "XYZ")),
            "P": (0, _dotted("P", "xyz")),
            "a.b.c": (0, _dotted("a.b.c", RGB)),
            "depth": (0, ("depth.Z",)),
            "diffuse": (0, _dotted("diffuse", RGB)),
            "emission": (0, _dotted("emission", RGB)),
            "light01": (0, _dotted("light01", RGB)),
            "light02": (0, _dotted("light02", RGB)),
            "mask": (0, _dotted("mask", "rgb")),
            "motion": (0, _dotted("motion", "xyzw")),
            "specular": (0, _dotted("specular", RGBA)),
            "uv": (0, _dotted("uv", "uv")),
        },
    ),
    "mixed_types.exr": Expected(1, 6, {"rgba": (0, RGBA), "Z": (0, ("Z",)), "objectId": (0, ("objectId",))}),
    "dw_overscan.exr": Expected(1, 4, {"rgba": (0, RGBA)}),
    "crypto_object.exr": Expected(1, 19, {"rgba": (0, RGBA)}, _cryptomatte("CryptoObject")),
    "img/exr/cocotools_rhino_demo.exr": Expected(
        3,
        8,
        {
            "C": (0, RGBA),
            "combineddiffuse": (1, _dotted("combineddiffuse", RGB)),
            "depth": (2, ("depth.depth",)),
        },
    ),
    "img/exr/multichannel.exr": Expected(
        1,
        56,
        {
            "rgba": (0, RGBA),
            "pscale": (0, ("pscale",)),
            "Cd": (0, _dotted("Cd", RGB)),
            "shape": (0, _dotted("shape", RGB)),
        },
        {
            **_cryptomatte("crypto_object"),
            **_cryptomatte("crypto_material"),
            **_cryptomatte("crypto_asset"),
        },
    ),
    "img/exr/multipart.0001.exr": Expected(
        10,
        20,
        {
            "rgba_right": (0, RGBA),
            "depth_left": (1, ("Z",)),
            "forward_left": (2, ("forward.u", "forward.v")),
            "whitebarmask_left": (3, ("whitebarmask.mask",)),
            "rgba_left": (4, RGBA),
            "depth_right": (5, ("Z",)),
            "forward_right": (6, ("forward.u", "forward.v")),
            "disparityL": (7, ("disparityL.x", "disparityL.y")),
            "disparityR": (8, ("disparityR.x", "disparityR.y")),
            "whitebarmask_right": (9, ("whitebarmask.mask",)),
        },
    ),
    "img/exr/singlepart.0001.exr": Expected(
        1,
        20,
        {
            "rgba": (0, RGBA),
            "Z": (0, ("Z",)),
            "disparityL": (0, ("disparityL.x", "disparityL.y")),
            "disparityR": (0, ("disparityR.x", "disparityR.y")),
            "forward.left": (0, ("forward.left.u", "forward.left.v")),
            "forward.right": (0, ("forward.right.u", "forward.right.v")),
            "left": (0, _dotted("left", "RGBAZ")),
            "whitebarmask.left": (0, ("whitebarmask.left.mask",)),
            "whitebarmask.right": (0, ("whitebarmask.right.mask",)),
        },
    ),
    "img/cryptomatte/bunny_CryptoAsset.exr": Expected(
        1,
        15,
        {},
        _cryptomatte("uCryptoAsset", preview=("red", "green", "blue"), rank=("red", "green", "blue", "alpha")),
    ),
    "img/cryptomatte/cornellBox_CryptoWildcard.0001.exr": CORNELL_BOX,
    "img/cryptomatte/cornellBox_CryptoWildcard.0002.exr": CORNELL_BOX,
    "img/cryptomatte/multichannel_beauty.exr": Expected(1, 4, {"rgba": (0, RGBA)}),
}


def _parts(tmp_path, source):
    """The file's parts as ``group_channels`` takes them: (part name, channel names in OpenImageIO's order)."""
    path = REPO_ROOT / source if source.startswith("img/") else EXR_FIXTURES[source](tmp_path)
    return [(part["name"], tuple(name for name, _ in part["channels"])) for part in read_exr_header(path)]


# ---------------------------------------------------------------- group_channels on Appendix A


@pytest.mark.parametrize("source", list(APPENDIX_A))
def test_keys_and_channels_match_appendix_a(tmp_path, exr_layers, source):
    expected = APPENDIX_A[source]
    parts = _parts(tmp_path, source)
    assert (len(parts), sum(len(channels) for _, channels in parts)) == (expected.parts, expected.channels)

    layers = exr_layers.group_channels(parts, expected.claimed)

    assert layers == expected.layers
    assert list(layers) == list(expected.layers), "keys come in the order of their first channel"


@pytest.mark.parametrize("source", list(APPENDIX_A))
def test_every_non_cryptomatte_channel_lands_in_exactly_one_layer(tmp_path, exr_layers, source):
    parts = _parts(tmp_path, source)
    claimed = APPENDIX_A[source].claimed

    layers = exr_layers.group_channels(parts, claimed)

    in_layers = [(layer.part, channel) for layer in layers.values() for channel in layer.channels]
    every_channel = [(index, channel) for index, (_, channels) in enumerate(parts) for channel in channels]
    assert sorted(in_layers + sorted(claimed)) == sorted(every_channel)
    assert len(set(in_layers)) == len(in_layers)


@pytest.mark.parametrize("source", [source for source, expected in APPENDIX_A.items() if expected.layers])
def test_every_channel_is_reachable_as_key_dot_channel(tmp_path, exr_layers, source):
    """T23 §2 E1 at the resolver: ``f"{key}.{short}"`` selects each channel, and each key itself."""
    layers = exr_layers.group_channels(_parts(tmp_path, source), APPENDIX_A[source].claimed)

    _assert_every_channel_reachable(exr_layers, layers)


def _assert_every_channel_reachable(exr_layers, layers):
    for key, layer in layers.items():
        assert exr_layers.resolve_layer_name(layers, layers, key) == (key, None)
        for index, channel in enumerate(layer.channels):
            name = f"{key}.{channel.rpartition('.')[2]}"
            assert exr_layers.resolve_layer_name(layers, layers, name) == (key, index), name


# ---------------------------------------------------------------- group_channels rules


def test_single_part_file_ignores_the_part_name(exr_layers):
    layers = exr_layers.group_channels([("beauty", ("R", "G", "B", "A", "Z", "N.X", "N.Y"))])

    assert layers == {"rgba": (0, RGBA), "Z": (0, ("Z",)), "N": (0, ("N.X", "N.Y"))}


def test_single_part_prefixed_group_clashing_with_unprefixed_channels_gets_hash_0(exr_layers):
    """T28 round 2 amendment: ``Z`` with ``Z.*``, and R, G, B, A with ``rgba.*``, are not merged.

    Merged, ``Z`` and ``Z.Z`` shared the short name Z and ``Z.Z`` was unreachable.
    Appendix A has no such clash; test_keys_and_channels_match_appendix_a checks it is unchanged.
    """
    channels = ("R", "G", "B", "A", "Z", "rgba.R", "rgba.G", "Z.Z", "Z.x", "N.X", "N")

    layers = exr_layers.group_channels([(None, channels)])

    assert list(layers.items()) == [
        ("rgba", (0, RGBA)),
        ("Z", (0, ("Z",))),
        ("rgba#0", (0, ("rgba.R", "rgba.G"))),
        ("Z#0", (0, ("Z.Z", "Z.x"))),
        ("N#0", (0, ("N.X",))),
        ("N", (0, ("N",))),
    ]
    _assert_every_channel_reachable(exr_layers, layers)


def test_a_dot_with_nothing_before_it_counts_as_unprefixed(exr_layers):
    single = exr_layers.group_channels([(None, ("R", "G", "B", "A", ".R"))])
    multi = exr_layers.group_channels([("beauty", ("R", ".X", "id.v")), ("depth", ("Z",))])

    assert single == {"rgba": (0, RGBA), ".R": (0, (".R",))}
    assert multi == {"beauty": (0, ("R", ".X")), "beauty.id": (0, ("id.v",)), "depth": (1, ("Z",))}
    _assert_every_channel_reachable(exr_layers, single)


def test_a_part_whose_channels_are_all_claimed_gives_no_key(exr_layers):
    parts = [("beauty", RGBA), ("crypto", ("CryptoObject00.R", "CryptoObject00.G"))]

    layers = exr_layers.group_channels(parts, {(1, "CryptoObject00.R"), (1, "CryptoObject00.G")})

    assert layers == {"beauty": (0, RGBA)}


def test_a_key_still_taken_after_the_part_index_gets_it_again(exr_layers):
    parts = [("a", ("R", "x.R")), ("a.x#2", ("R",)), ("a.x", ("R",))]

    layers = exr_layers.group_channels(parts)

    assert layers == {"a": (0, ("R",)), "a.x": (0, ("x.R",)), "a.x#2": (1, ("R",)), "a.x#2#2": (2, ("R",))}


def test_multipart_key_collision_appends_the_part_index(exr_layers):
    parts = [("a", ("R", "G", "B", "x.R")), ("a.x", ("R",)), ("a", ("Z",))]

    layers = exr_layers.group_channels(parts)

    assert layers == {"a": (0, RGB), "a.x": (0, ("x.R",)), "a.x#1": (1, ("R",)), "a#2": (2, ("Z",))}


def test_a_part_is_one_group_once_its_cryptomatte_channels_are_claimed(exr_layers):
    diffuse = _dotted("diffuse", RGB)
    parts = [("beauty", RGBA), ("diffuse", ("CryptoObject00.R", "CryptoObject00.G", *diffuse))]
    claimed = {(1, "CryptoObject00.R"), (1, "CryptoObject00.G")}

    layers = exr_layers.group_channels(parts, claimed)

    assert layers == {"beauty": (0, RGBA), "diffuse": (1, diffuse)}


def test_a_claim_takes_the_channel_of_its_own_part_only(exr_layers):
    parts = [("left", ("R", "G", "B", "id.R")), ("right", ("R", "G", "B", "id.R"))]

    layers = exr_layers.group_channels(parts, {(0, "id.R")})

    assert layers == {"left": (0, RGB), "right": (1, RGB), "right.id": (1, ("id.R",))}


@pytest.mark.parametrize(
    "claimed",
    [{"CryptoObject00.R"}, {(1, "CryptoObject00.R")}, {(0, "nope")}],
    ids=["bare name", "wrong part", "no such channel"],
)
def test_claims_must_name_channels_of_the_file(exr_layers, claimed):
    with pytest.raises(ValueError, match="claimed channels"):
        exr_layers.group_channels([(None, ("R", "G", "B", "CryptoObject00.R"))], claimed)


def test_malformed_parts_raise(exr_layers):
    with pytest.raises(ValueError, match="no name"):
        exr_layers.group_channels([("beauty", RGBA), (None, ("Z",))])
    with pytest.raises(ValueError, match="more than once"):
        exr_layers.group_channels([(None, ("R", "G", "R"))])
    with pytest.raises(ValueError, match="non-empty"):
        exr_layers.group_channels([(None, ("R", ""))])
    with pytest.raises(TypeError, match="channel names"):
        exr_layers.group_channels([(None, "RGBA")])


# ---------------------------------------------------------------- resolve_layer_name

DOTTED = APPENDIX_A["layers_dotted.exr"].layers
MULTIPART = APPENDIX_A["multipart.exr"].layers


def _channels(layers):
    return {key: channels for key, (_, channels) in layers.items()}


def _resolve(exr_layers, layers, name):
    return exr_layers.resolve_layer_name(layers, _channels(layers), name)


def test_exact_key_first_then_a_unique_case_insensitive_one(exr_layers):
    assert _resolve(exr_layers, DOTTED, "CITY SCENE.AO") == ("CITY SCENE.AO", None)
    assert _resolve(exr_layers, DOTTED, "city scene.ao") == ("CITY SCENE.AO", None)
    assert _resolve(exr_layers, DOTTED, "MOTION") == ("motion", None)
    both = {"ao": (0, ("ao.R",)), "AO": (0, ("AO.R",))}
    assert _resolve(exr_layers, both, "ao") == ("ao", None)
    assert _resolve(exr_layers, both, "AO") == ("AO", None)
    # T23 §3: the shipped example name "ao" still finds a lone "AO".
    assert _resolve(exr_layers, {"AO": (0, ("AO.R",))}, "ao") == ("AO", None)


def test_ambiguous_case_insensitive_names_raise_instead_of_picking(exr_layers):
    both = {"ao": (0, ("ao.R",)), "AO": (0, ("AO.R",))}

    with pytest.raises(ValueError, match="ambiguous") as raised:
        _resolve(exr_layers, both, "Ao")

    assert "'ao'" in str(raised.value) and "'AO'" in str(raised.value)


@pytest.mark.parametrize(
    "layers, name",
    [
        ({"diffuse": (0, RGB), "specular": (0, RGB)}, "beauty"),  # T23 §2 E17
        (DOTTED, "AO"),  # T23 §3: no hierarchical match on "CITY SCENE.AO"
        (DOTTED, "diff"),  # no substring match
        (DOTTED, "spec"),
        (DOTTED, "N_alpha"),  # 3 channels, none of them alpha
        (DOTTED, "N.W"),  # no such channel
        (DOTTED, ""),  # "none" and "" are the node's to handle (rule 1)
        (DOTTED, "none"),
    ],
)
def test_unknown_names_raise_listing_every_key(exr_layers, layers, name):
    with pytest.raises(ValueError, match="No layer matches") as raised:
        _resolve(exr_layers, layers, name)

    for key in layers:
        assert repr(key) in str(raised.value)


def test_unknown_name_with_no_layers_says_so(exr_layers):
    with pytest.raises(ValueError, match="no layers"):
        exr_layers.resolve_layer_name([], {}, "beauty")


def test_alpha_alias_takes_the_channel_named_alpha_else_the_fourth(exr_layers):
    assert _resolve(exr_layers, MULTIPART, "beauty_alpha") == ("beauty", 3)
    assert _resolve(exr_layers, DOTTED, "specular_alpha") == ("specular", 3)
    assert _resolve(exr_layers, DOTTED, "motion_alpha") == ("motion", 3)  # x, y, z, w: the 4th
    assert _resolve(exr_layers, DOTTED, "Specular_ALPHA") == ("specular", 3)
    crypto = {"uCryptoAsset00": (0, _dotted("uCryptoAsset00", ("red", "green", "blue", "alpha")))}
    assert _resolve(exr_layers, crypto, "uCryptoAsset00_alpha") == ("uCryptoAsset00", 3)
    named = {"m": (0, ("m.a", "m.v")), "k": (0, ("k.alpha", "k.x", "k.y", "k.z", "k.w"))}
    assert _resolve(exr_layers, named, "m_alpha") == ("m", 0)
    assert _resolve(exr_layers, named, "k_alpha") == ("k", 0)


def test_a_key_spelled_like_an_alias_wins_over_the_alias(exr_layers):
    layers = {"beauty": (0, RGBA), "beauty_alpha": (1, ("beauty_alpha.Y",))}

    assert _resolve(exr_layers, layers, "beauty_alpha") == ("beauty_alpha", None)


def test_alpha_alias_with_two_alpha_channels_raises(exr_layers):
    layers = {"x": (0, ("x.A", "x.alpha"))}

    with pytest.raises(ValueError, match="ambiguous") as raised:
        _resolve(exr_layers, layers, "x_alpha")

    assert "'x.A'" in str(raised.value) and "'x.alpha'" in str(raised.value)


def test_key_dot_channel_selects_one_channel(exr_layers):
    assert _resolve(exr_layers, MULTIPART, "specular.spec.G") == ("specular.spec", 1)
    assert _resolve(exr_layers, MULTIPART, "depth.Z") == ("depth", 0)
    assert _resolve(exr_layers, DOTTED, "CITY SCENE.AO.B") == ("CITY SCENE.AO", 2)
    assert _resolve(exr_layers, DOTTED, "a.b.c.G") == ("a.b.c", 1)
    assert _resolve(exr_layers, DOTTED, "depth.Z") == ("depth", 0)
    assert _resolve(exr_layers, DOTTED, "motion.w") == ("motion", 3)
    assert _resolve(exr_layers, DOTTED, "Z.Z") == ("Z", 0)


def test_key_dot_channel_ignores_case_only_when_unique(exr_layers):
    assert _resolve(exr_layers, MULTIPART, "Specular.Spec.g") == ("specular.spec", 1)
    assert _resolve(exr_layers, DOTTED, "N.x") == ("N", 0)
    assert _resolve(exr_layers, DOTTED, "P.x") == ("P", 0)

    with pytest.raises(ValueError, match="ambiguous") as raised:
        _resolve(exr_layers, {"N": (0, ("N.X",)), "n": (0, ("n.x",))}, "N.x")

    assert "'N.X'" in str(raised.value) and "'n.x'" in str(raised.value)


def test_an_exact_match_under_any_rule_beats_a_case_insensitive_one(exr_layers):
    """Review probe: ``specular.R`` is channel R of ``specular``, not the key ``Specular.R`` ignoring case."""
    layers = exr_layers.group_channels([(None, ("specular.R", "specular.G", "Specular.R.x"))])
    assert layers == {"specular": (0, ("specular.R", "specular.G")), "Specular.R": (0, ("Specular.R.x",))}

    assert exr_layers.resolve_layer_name(layers, layers, "specular.R") == ("specular", 0)
    assert exr_layers.resolve_layer_name(layers, layers, "Specular.R") == ("Specular.R", None)
    assert exr_layers.resolve_layer_name(layers, layers, "SPECULAR.r") == ("Specular.R", None)
    _assert_every_channel_reachable(exr_layers, layers)
    # Exact alias beats a key equal to it ignoring case.
    alias = {"beauty": (0, RGBA), "Beauty_Alpha": (1, ("Beauty_Alpha.Y",))}
    assert _resolve(exr_layers, alias, "beauty_alpha") == ("beauty", 3)


def test_an_ambiguous_case_insensitive_match_does_not_try_later_rules(exr_layers):
    # Ignoring case, "A.b" is both keys "a.b" and "A.B" (rule 3) and only channel "a.B" (rule 5).
    layers = {"a.b": (0, ("a.b.x",)), "A.B": (0, ("A.B.x",)), "a": (0, ("a.B",))}

    with pytest.raises(ValueError, match="ambiguous") as raised:
        _resolve(exr_layers, layers, "A.b")

    assert "'a.b'" in str(raised.value) and "'A.B'" in str(raised.value)


def test_a_key_containing_dots_wins_over_key_dot_channel(exr_layers):
    layers = {"specular": (0, ("specular.R", "specular.G")), "specular.R": (0, ("specular.R.x",))}

    assert _resolve(exr_layers, layers, "specular.R") == ("specular.R", None)
    assert _resolve(exr_layers, layers, "specular.G") == ("specular", 1)


def test_keys_without_channel_names_resolve_only_whole(exr_layers):
    keys = ["beauty", "diffuse"]

    assert exr_layers.resolve_layer_name(keys, {}, "Beauty") == ("beauty", None)
    for name in ("beauty_alpha", "beauty.A"):
        with pytest.raises(ValueError, match="No layer matches"):
            exr_layers.resolve_layer_name(keys, {"diffuse": RGB}, name)
