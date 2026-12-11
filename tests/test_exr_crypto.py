"""Cryptomatte detection (T23 design §1 and Appendix A, ticket T29): utils/exr_crypto.py.

The committed ``img/`` files are read with OpenImageIO; every other case is
written into ``tmp_path`` at test time. The specification checked against is
Cryptomatte 1.2.0 (``specification/cryptomatte_specification.pdf`` in
github.com/Psyop/Cryptomatte).
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np
import pytest
from harness import (
    ExrPart,
    crypto_object_exr,
    crypto_object_truth,
    cryptomatte_id,
    import_pack,
    import_reference,
    layers_dotted_exr,
    read_exr,
    write_exr,
)
from harness.comfy import REPO_ROOT

exr_crypto = import_pack("utils.exr_crypto")
PartHeader = exr_crypto.PartHeader
find_cryptomattes = exr_crypto.find_cryptomattes
claimed_channels = exr_crypto.claimed_channels

IMG = REPO_ROOT / "img"
CORNELL = IMG / "cryptomatte" / "cornellBox_CryptoWildcard.0001.exr"
BUNNY = IMG / "cryptomatte" / "bunny_CryptoAsset.exr"
MULTICHANNEL = IMG / "exr" / "multichannel.exr"
KEY = "3ae39a5"  # the first 7 hex digits of MurmurHash3_32("CryptoObject")


def headers(path) -> list:
    """Each part of ``path`` as find_cryptomattes takes it, read with OpenImageIO: name, channels, all attributes."""
    oiio = import_reference("OpenImageIO")
    inp = oiio.ImageInput.open(str(path))
    assert inp is not None, oiio.geterror()
    parts = []
    try:
        while inp.seek_subimage(len(parts), 0):
            spec = inp.spec()
            attributes = {attribute.name: attribute.value for attribute in spec.extra_attribs}
            parts.append(PartHeader(attributes.get("name"), tuple(spec.channelnames), attributes))
    finally:
        inp.close()
    return parts


def detect(path):
    return find_cryptomattes(headers(path), path)


def entry_names(cryptomattes) -> dict:
    """{key: (part, channel names)} over every type's CRYPTOMATTE entries, as Appendix A lists them."""
    rows = {}
    for cryptomatte in cryptomattes.values():
        for key, refs in cryptomatte.entries().items():
            assert {part for part, _ in refs} == {0}, key
            rows[key] = (0, tuple(name for _, name in refs))
    return rows


def metadata(name="CryptoObject", key=KEY, **fields) -> dict:
    """The required cryptomatte/<key>/* attributes of a type, plus ``fields`` (manifest, manif_file, ...)."""
    fields = {"name": name, "hash": "MurmurHash3_32", "conversion": "uint32_to_float32", **fields}
    return {f"cryptomatte/{key}/{field}": value for field, value in fields.items()}


def crypto_channels(name="CryptoObject", preview="RGB", rank="RGBA", levels=2) -> list[str]:
    return [f"{name}.{c}" for c in preview] + [f"{name}{level:02d}.{c}" for level in range(levels) for c in rank]


def write_crypto(path, channels, attributes) -> object:
    """A small float EXR with ``channels`` (pixels: channel k holds k) and header ``attributes``."""
    pixels = np.broadcast_to(np.arange(len(channels), dtype=np.float32), (4, 6, len(channels)))
    return write_exr(path, ExrPart(pixels, tuple(channels), "float", attributes=attributes))


# ---------------------------------------------------------------- Appendix A


def appendix_rows(name, preview, rank, levels=3) -> dict:
    """Appendix A's cryptomatte rows of one type, all in part 0: ``name``, ``nameNN`` and ``name_layer_group``."""
    rows = {name: (0, tuple(f"{name}.{c}" for c in preview))}
    for level in range(levels):
        rows[f"{name}{level:02d}"] = (0, tuple(f"{name}{level:02d}.{c}" for c in rank))
    rows[f"{name}_layer_group"] = (0, tuple(c for level in range(levels) for c in rows[f"{name}{level:02d}"][1]))
    return rows


RGB, RGBA = ("R", "G", "B"), ("R", "G", "B", "A")
LONG_RGB, LONG_RGBA = ("red", "green", "blue"), ("red", "green", "blue", "alpha")

# File under img/ -> (Appendix A cryptomatte rows, number of channels Appendix A puts in layers).
APPENDIX_A = {
    "cryptomatte/cornellBox_CryptoWildcard.0001.exr": (appendix_rows("uCryptoWildcard", RGBA, RGBA), 34),
    "cryptomatte/cornellBox_CryptoWildcard.0002.exr": (appendix_rows("uCryptoWildcard", RGBA, RGBA), 34),
    "cryptomatte/bunny_CryptoAsset.exr": (appendix_rows("uCryptoAsset", LONG_RGB, LONG_RGBA), 0),
    "exr/multichannel.exr": (
        {
            **appendix_rows("crypto_object", RGB, RGBA),
            **appendix_rows("crypto_material", RGB, RGBA),
            **appendix_rows("crypto_asset", RGB, RGBA),
        },
        11,
    ),
}


def assert_appendix_a(path, cryptomattes, expected_rows, layer_channels):
    assert entry_names(cryptomattes) == expected_rows
    all_channels = [(index, name) for index, part in enumerate(headers(path)) for name in part.channels]
    claimed = claimed_channels(cryptomattes)
    # Each channel lands once: the claimed ones are exactly the rows' channels, the rest go to the layers.
    assert claimed == {(0, name) for key, (_, names) in expected_rows.items() for name in names}
    left = [name for part, name in all_channels if (part, name) not in claimed]
    assert len(left) == layer_channels
    assert not [name for name in left if name.startswith(tuple(cryptomattes))]  # E6: no layer key starts with a type


@pytest.mark.parametrize("relative", APPENDIX_A)
def test_committed_files_match_appendix_a(relative):
    expected_rows, layer_channels = APPENDIX_A[relative]
    cryptomattes = detect(IMG / relative)
    assert all(cryptomatte.from_metadata for cryptomatte in cryptomattes.values())
    assert_appendix_a(IMG / relative, cryptomattes, expected_rows, layer_channels)


def test_crypto_object_fixture_matches_appendix_a(tmp_path):
    path = crypto_object_exr(tmp_path)
    cryptomattes = detect(path)
    assert_appendix_a(path, cryptomattes, appendix_rows("CryptoObject", RGB, RGBA), 4)
    found = cryptomattes["CryptoObject"]
    assert (found.key, found.hash, found.conversion) == (KEY, "MurmurHash3_32", "uint32_to_float32")


def test_cornellbox_manifest_has_7_entries():
    """E6: metadata.cryptomatte.uCryptoWildcard.manifest has 7 entries."""
    found = detect(CORNELL)["uCryptoWildcard"]
    attributes = headers(CORNELL)[0].attributes
    assert (found.key, found.manifest_error, found.manif_file) == ("2ae4678", None, None)
    assert len(found.manifest) == 7
    assert found.manifest == json.loads(attributes["cryptomatte/2ae4678/manifest"])


# The committed files with a cryptomatte -> its type names.
CRYPTO_TYPES = {
    BUNNY: ["uCryptoAsset"],
    CORNELL: ["uCryptoWildcard"],
    IMG / "cryptomatte" / "cornellBox_CryptoWildcard.0002.exr": ["uCryptoWildcard"],
    MULTICHANNEL: ["crypto_asset", "crypto_material", "crypto_object"],
}


@pytest.mark.parametrize("path", [BUNNY, CORNELL, MULTICHANNEL], ids=lambda p: p.name)
def test_rank_layout_holds_in_committed_files(path):
    """Spec "Channel contents": in rank_channels, even channels hold manifest IDs or 0, odd ones coverage in [0, 1]."""
    pixels, names = read_exr(path)
    cryptomattes = detect(path)
    assert list(cryptomattes) == CRYPTO_TYPES[path]
    for cryptomatte in cryptomattes.values():
        ids = {int(value, 16) for value in cryptomatte.manifest.values()} | {0}
        planes = [pixels[..., names.index(name)] for _, name in cryptomatte.rank_channels]
        coverage_sum = np.zeros(pixels.shape[:2], np.float64)
        for rank in range(len(planes) // 2):
            found_ids = set(np.unique(planes[2 * rank].view(np.uint32)).tolist())
            assert found_ids <= ids, (cryptomatte.name, rank, sorted(found_ids - ids)[:5])
            coverage = planes[2 * rank + 1]
            assert coverage.min() >= 0 and coverage.max() <= 1 + 1e-5, (cryptomatte.name, rank)
            coverage_sum += coverage
        assert coverage_sum.max() <= 1 + 1e-5, cryptomatte.name


def test_rank_channels_rebuild_the_fixture_coverage(tmp_path):
    """crypto_object: summing channel 2k+1 where channel 2k is an object's ID gives that object's coverage."""
    path = crypto_object_exr(tmp_path)
    truth = crypto_object_truth()
    pixels, names = read_exr(path)
    planes = [pixels[..., names.index(name)] for _, name in detect(path)["CryptoObject"].rank_channels]
    for index, object_hash in enumerate(truth.hashes):
        coverage = sum(np.where(planes[k].view(np.uint32) == object_hash, planes[k + 1], 0) for k in range(0, 12, 2))
        np.testing.assert_array_equal(coverage, truth.coverage[index], err_msg=truth.names[index])


# ---------------------------------------------------------------- detection rules


def test_name_fallback_only_without_metadata(tmp_path, caplog):
    """A file with no cryptomatte/* attribute: found by name, with a warning; look-alike layers stay layers."""
    channels = [*RGBA, *crypto_channels(), "light01.R", "light01.G", "light01.B", "light02.R", "light02.G", "light02.B"]
    path = write_crypto(tmp_path / "no_metadata.exr", channels, {})
    with caplog.at_level(logging.WARNING):
        cryptomattes = detect(path)
    assert list(cryptomattes) == ["CryptoObject"]
    found = cryptomattes["CryptoObject"]
    assert not found.from_metadata
    assert (found.key, found.hash, found.conversion, found.manifest, found.manifest_error) == (None,) * 5
    assert claimed_channels(cryptomattes) == {(0, name) for name in crypto_channels()}
    assert "detected by channel name only: CryptoObject" in caplog.text


def test_name_fallback_off_when_metadata_exists(tmp_path):
    """Metadata names CryptoObject only; CryptoMaterial's channels, crypto-looking as they are, stay layers."""
    channels = [*crypto_channels(), *crypto_channels("CryptoMaterial")]
    path = write_crypto(tmp_path / "one_type.exr", channels, metadata())
    cryptomattes = detect(path)
    assert list(cryptomattes) == ["CryptoObject"]
    assert claimed_channels(cryptomattes) == {(0, name) for name in crypto_channels()}


def test_files_without_cryptomatte(tmp_path):
    assert detect(layers_dotted_exr(tmp_path)) == {}  # light01, light02: levels by shape, not by name
    assert detect(IMG / "exr" / "multipart.0001.exr") == {}
    assert detect(IMG / "cryptomatte" / "multichannel_beauty.exr") == {}  # Appendix A: rgba only


def test_red_alpha_names_in_a_written_file(tmp_path):
    channels = crypto_channels(preview=LONG_RGB, rank=LONG_RGBA)
    path = write_crypto(tmp_path / "long_names.exr", channels, metadata())
    assert entry_names(detect(path)) == appendix_rows("CryptoObject", LONG_RGB, LONG_RGBA, levels=2)


def test_canonical_order_whatever_the_file_order_and_case():
    """Suffixes in any case and order land in r, g, b, a order; other suffixes and 3-digit levels are not ranks."""
    channels = ("C00.alpha", "C00.Blue", "C00.GREEN", "C00.red", "C.b", "C.R", "C.g", "C00.Z", "C.depth", "C001.R")
    # Plain (name, channels, attributes) triples work as well as PartHeader.
    found = find_cryptomattes([(None, channels, metadata("C"))])["C"]
    assert found.entries() == {
        "C": ((0, "C.R"), (0, "C.g"), (0, "C.b")),
        "C00": ((0, "C00.red"), (0, "C00.GREEN"), (0, "C00.Blue"), (0, "C00.alpha")),
        "C_layer_group": ((0, "C00.red"), (0, "C00.GREEN"), (0, "C00.Blue"), (0, "C00.alpha")),
    }
    assert found.channels.isdisjoint({(0, "C00.Z"), (0, "C.depth"), (0, "C001.R")})


def test_partial_levels_are_padded_in_the_layer_group():
    """Level 02 lacks g and level 01 is absent: T02 and the group keep 4 slots per level, None (zeros) for g."""
    channels = ("T00.R", "T00.G", "T00.B", "T00.A", "T02.R", "T02.B", "T02.A")
    found = find_cryptomattes([PartHeader(None, channels, metadata("T"))])["T"]
    assert sorted(found.levels) == [0, 2]
    # Position 1 stays rank 4's coverage (zeros), not rank 5's ID shifted down.
    assert found.entries()["T02"] == ((0, "T02.R"), None, (0, "T02.B"), (0, "T02.A"))
    assert found.rank_channels == tuple((0, n) for n in channels[:5]) + (None, (0, "T02.B"), (0, "T02.A"))
    assert "T" not in found.entries()  # no preview in the file


def test_levels_in_separate_parts_and_a_second_view(caplog):
    """Levels split over parts are one type, taken from the view of the first part that has one."""
    level0 = tuple(f"CryptoObject00.{c}" for c in RGBA)
    level1 = tuple(f"CryptoObject01.{c}" for c in RGBA)
    parts = [
        PartHeader("CryptoObject00", level0, {"view": "left", **metadata()}),
        PartHeader("right", level0 + level1, {"view": "right", **metadata()}),
        PartHeader("CryptoObject01", level1, {"view": "left"}),
    ]
    with caplog.at_level(logging.WARNING):
        found = find_cryptomattes(parts)["CryptoObject"]
    assert found.rank_channels == tuple((0, n) for n in level0) + tuple((2, n) for n in level1)
    assert "another view" in caplog.text


def test_a_repeated_channel_name_keeps_the_first():
    """Two parts of one view holding the same channel names: the first claims them, the second stays a layer."""
    level0 = tuple(f"CryptoObject00.{c}" for c in RGBA)
    parts = [PartHeader("a", level0, metadata()), PartHeader("b", level0 + ("CryptoObject.R",), {})]
    found = find_cryptomattes(parts)["CryptoObject"]
    assert found.channels == {(0, n) for n in level0} | {(1, "CryptoObject.R")}


def test_two_keys_naming_one_type_keep_the_first(caplog):
    """A legacy integer key and a hash key both name CryptoObject: the first key (sorted) keeps the type and its
    channels; the second is ignored with a warning instead of replacing it with an empty, channel-less type."""
    attributes = {**metadata(key="0"), **metadata(manifest='{"a": "0000002a"}')}
    with caplog.at_level(logging.WARNING):
        found = find_cryptomattes([PartHeader(None, tuple(crypto_channels()), attributes)])
    assert list(found) == ["CryptoObject"]
    assert (found["CryptoObject"].key, found["CryptoObject"].manifest) == ("0", None)
    assert len(found["CryptoObject"].channels) == 11
    assert f"cryptomatte/{KEY} repeats type name 'CryptoObject'" in caplog.text


def test_plain_prefix_wins_over_exr_prefix():
    """One field under both prefixes: cryptomatte/ wins, whatever the attribute order, since spec 1.2.0 made it
    the standard form ("Removed Nuke-specific 'exr/' prefix from metadata specification")."""
    attributes = {
        f"exr/cryptomatte/{KEY}/manifest": '{"exr": "00000001"}',
        f"exr/cryptomatte/{KEY}/name": "CryptoObject",
        f"cryptomatte/{KEY}/manifest": '{"plain": "00000002"}',
    }
    found = find_cryptomattes([PartHeader(None, tuple(crypto_channels()), attributes)])["CryptoObject"]
    assert found.manifest == {"plain": "00000002"}
    assert len(found.channels) == 11


@pytest.mark.parametrize("keys", [("a", "b"), ("b", "a")], ids=["A first", "A12 first"])
def test_a_type_named_like_another_types_level(keys):
    """Types A and A12: A12.r/g/b is A12's preview, never level 12 of A, in either key order."""
    channels = ("A00.R", "A00.G", "A00.B", "A00.A", "A12.R", "A12.G", "A12.B", "A1200.R", "A1200.G")
    attributes = {**metadata("A", key=keys[0]), **metadata("A12", key=keys[1])}
    found = find_cryptomattes([PartHeader(None, channels, attributes)])
    assert sorted(found["A"].levels) == [0]
    assert found["A12"].preview_channels == ((0, "A12.R"), (0, "A12.G"), (0, "A12.B"))
    assert found["A12"].level_channels(0) == ((0, "A1200.R"), (0, "A1200.G"), None, None)


def test_a_metadata_key_without_a_name(caplog):
    """cryptomatte/<key>/* without a name: no type, and still no name fallback, since the file has metadata."""
    attributes = {"cryptomatte/abc/hash": "MurmurHash3_32"}
    with caplog.at_level(logging.WARNING):
        assert find_cryptomattes([PartHeader(None, tuple(crypto_channels()), attributes)]) == {}
    assert "cryptomatte/abc has no name attribute" in caplog.text


@pytest.mark.parametrize("prefix", ["cryptomatte/", "exr/cryptomatte/"])
@pytest.mark.parametrize("key", ["0", "a1b2c3d"])
def test_metadata_prefixes_and_keys(prefix, key):
    """The reference decoder takes Nuke's exr/ prefix too; spec 1.0 keys were integers, 1.1 keys any 7 characters."""
    attributes = {f"{prefix}{key}/name": "CryptoObject", f"{prefix}{key}/manifest": '{"a": "0000002a"}'}
    found = find_cryptomattes([PartHeader(None, tuple(crypto_channels()), attributes)])["CryptoObject"]
    assert (found.key, found.manifest, found.from_metadata) == (key, {"a": "0000002a"}, True)
    assert len(found.channels) == 11


def test_a_named_type_without_channels_is_reported(caplog):
    with caplog.at_level(logging.WARNING):
        found = find_cryptomattes([PartHeader(None, RGBA, metadata("Ghost"))])
    assert found["Ghost"].levels == {} and found["Ghost"].entries() == {}
    assert claimed_channels(found) == set()
    assert "'Ghost' (cryptomatte/3ae39a5) has no channels" in caplog.text


def test_unexpected_hash_or_conversion_is_kept_and_logged(caplog):
    attributes = metadata(conversion="uint32_to_float4")
    with caplog.at_level(logging.WARNING):
        found = find_cryptomattes([PartHeader(None, tuple(crypto_channels()), attributes)])["CryptoObject"]
    assert found.conversion == "uint32_to_float4" and len(found.channels) == 11
    assert "conversion 'uint32_to_float4'" in caplog.text


# ---------------------------------------------------------------- manifests


def test_inline_manifest(tmp_path):
    found = detect(crypto_object_exr(tmp_path))["CryptoObject"]
    truth = crypto_object_truth()
    assert found.manifest == {name: f"{h:08x}" for name, h in zip(truth.names, truth.hashes)}
    assert (found.manifest_error, found.manif_file) == (None, None)


def test_manif_file_sidecar(tmp_path):
    """The sidecar is read from the EXR's directory, not the working directory, and wins over an inline manifest."""
    sidecar = {"bunny": "13851a76", "default": "42c9679f"}
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "CryptoObject.json").write_text(json.dumps(sidecar), encoding="utf-8")
    attributes = metadata(manif_file="manifests/CryptoObject.json", manifest='{"decoy": "00000001"}')
    path = write_crypto(tmp_path / "sidecar.exr", crypto_channels(), attributes)
    found = detect(path)["CryptoObject"]
    assert (found.manifest, found.manifest_error) == (sidecar, None)
    assert found.manif_file == "manifests/CryptoObject.json"


INLINE = '{"bunny": "13851a76"}'


def test_manif_file_missing_is_recorded_not_raised(tmp_path, caplog):
    """A followed sidecar that is missing gives no manifest, even with an inline one (as the reference decoder)."""
    attributes = metadata(manif_file="gone.json", manifest=INLINE)
    path = write_crypto(tmp_path / "sidecar.exr", crypto_channels(), attributes)
    with caplog.at_level(logging.WARNING):
        found = detect(path)["CryptoObject"]
    assert found.manifest is None and found.manif_file == "gone.json"
    assert found.manifest_error == f"the manifest file {tmp_path / 'gone.json'} is missing or not a regular file"
    assert len(found.channels) == 11  # detection is unaffected
    assert "gone.json" in caplog.text


def test_bad_sidecar_gives_no_manifest(tmp_path):
    """A followed sidecar that does not parse gives no manifest, with no fallback to the inline one."""
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    attributes = metadata(manif_file="bad.json", manifest=INLINE)
    found = detect(write_crypto(tmp_path / "sidecar.exr", crypto_channels(), attributes))["CryptoObject"]
    assert found.manifest is None
    assert found.manifest_error.startswith(f"the manifest file {tmp_path / 'bad.json'} is not valid JSON")


def test_a_directory_is_not_a_manifest_file(tmp_path):
    (tmp_path / "manifests").mkdir()
    attributes = metadata(manif_file="manifests")
    found = detect(write_crypto(tmp_path / "sidecar.exr", crypto_channels(), attributes))["CryptoObject"]
    assert found.manifest is None and found.manifest_error.endswith("is missing or not a regular file")


def test_empty_manif_file_counts_as_absent(tmp_path):
    """As in the reference decoder (``if manif_file:``). Passed as a header: OpenImageIO does not write an empty
    string attribute."""
    attributes = metadata(manif_file="", manifest=INLINE)
    parts = [PartHeader(None, tuple(crypto_channels()), attributes)]
    found = find_cryptomattes(parts, tmp_path / "s.exr")["CryptoObject"]
    assert (found.manifest, found.manifest_error, found.manif_file) == ({"bunny": "13851a76"}, None, "")


def test_no_manifest_is_not_an_error(tmp_path):
    found = detect(write_crypto(tmp_path / "bare.exr", crypto_channels(), metadata()))["CryptoObject"]
    assert (found.manifest, found.manif_file, found.manifest_error) == (None, None, None)


@pytest.mark.parametrize("inline", [None, INLINE], ids=["no inline", "inline"])
@pytest.mark.parametrize(
    ("manif_file", "error"),
    [
        ("../outside.json", "leads outside the EXR's directory"),
        ("ABSOLUTE", "leads outside the EXR's directory"),
        ("link/outside.json", "leads outside the EXR's directory"),
        ("manifests\\CryptoObject.json", "has a back-slash"),
    ],
)
def test_manif_file_must_stay_in_the_exr_directory(tmp_path, manif_file, error, inline):
    """Spec: the path is relative to the EXR's directory; a header cannot make the loader read other files,
    not even through a symbolic link. A refused manif_file falls back to the inline manifest, keeping the refusal."""
    outside = tmp_path / "outside.json"
    outside.write_text('{"secret": "00000001"}', encoding="utf-8")
    manif_file = str(outside) if manif_file == "ABSOLUTE" else manif_file
    (tmp_path / "shot").mkdir()
    (tmp_path / "shot" / "link").symlink_to(tmp_path, target_is_directory=True)  # shot/link -> ..
    attributes = metadata(manif_file=manif_file, **({"manifest": inline} if inline else {}))
    found = detect(write_crypto(tmp_path / "shot" / "sidecar.exr", crypto_channels(), attributes))["CryptoObject"]
    assert found.manifest == (json.loads(inline) if inline else None)
    assert error in found.manifest_error


def test_manifest_ids_become_8_lowercase_hex_digits():
    """Spec "Manifest": IDs are "always 8 digits of hexadecimal"; shorter or upper-case ones are normalised."""
    attributes = metadata(manifest='{"a": "2A", "b": "13851A76"}')
    found = find_cryptomattes([PartHeader(None, tuple(crypto_channels()), attributes)])["CryptoObject"]
    assert found.manifest == {"a": "0000002a", "b": "13851a76"}


@pytest.mark.parametrize("source", ["inline", "sidecar"])
def test_manifest_names_with_id_0_are_dropped(tmp_path, source):
    """Spec "Hash": ID 0 means no object, so a manifest name for it, however it is written, names nothing."""
    text = '{"none": "00000000", "a": "2A", "short": "0", "sign bit": "80000000"}'
    (tmp_path / "m.json").write_text(text, encoding="utf-8")
    attributes = metadata(manifest=text) if source == "inline" else metadata(manif_file="m.json")
    found = find_cryptomattes([PartHeader(None, (), attributes)], tmp_path / "s.exr")["CryptoObject"]
    assert (found.manifest, found.manifest_error) == ({"a": "0000002a", "sign bit": "80000000"}, None)


@pytest.mark.parametrize(
    "types",
    [
        {"CryptoObject": ([0, 1, 2], True)},
        {"Id": ([0, 2], False)},
        {"PreviewOnly": ([], True), "Id": ([0], True)},
        {"A": ([0, 11], True), "A12": ([0], True)},
        {"Id": ([0], False), "Id_layer_group": ([0], False)},
        {"Id_layer_group": ([0], True)},
    ],
    ids=lambda types: "+".join(types),
)
def test_every_entry_key_leads_back_to_its_type(types):
    """``entry_keys`` names what ``entries`` gives, and ``type_of_entry`` inverts it, also for awkward type names."""
    attributes, channels = {}, []
    for index, (name, (levels, has_preview)) in enumerate(types.items()):
        attributes.update(metadata(name, key=f"k{index}"))
        channels += [f"{name}.R"] * has_preview + [f"{name}{level:02d}.R" for level in levels]
    found = find_cryptomattes([PartHeader(None, channels, attributes)])
    owners = {key: name for name, cryptomatte in found.items() for key in cryptomatte.entries()}
    assert owners == {key: name for name, entry in types.items() for key in exr_crypto.entry_keys(name, *entry)}
    assert {key: exr_crypto.type_of_entry(key, owners) for key in owners} == owners


def _attributes(*types) -> dict:
    """The attributes of several types: (key, name, manif_file or None)."""
    attributes = {}
    for key, name, manif_file in types:
        fields = {} if manif_file is None else {"manif_file": manif_file}
        attributes.update(metadata(name, key, **fields))
        if name is None:
            del attributes[f"cryptomatte/{key}/name"]
    return attributes


@pytest.mark.parametrize(
    ("attributes", "followed"),
    [
        ({}, []),
        (metadata(manifest=INLINE), []),
        (metadata(manif_file="m.json"), ["m.json"]),
        (metadata(manif_file="gone.json", manifest=INLINE), ["gone.json"]),
        (metadata(manif_file="manifests"), ["manifests"]),  # followed, and found not to be a file
        (metadata(manif_file="sub/m.json"), ["sub/m.json"]),
        (metadata(manif_file=""), []),
        (metadata(manif_file="../m.json", manifest=INLINE), []),
        (metadata(manif_file="sub\\m.json"), []),
        ({f"exr/{k}": v for k, v in metadata(manif_file="m.json").items()}, ["m.json"]),  # Nuke's prefix
        (_attributes(("b", "B", "b.json"), ("a", "A", "sub/a.json")), ["sub/a.json", "b.json"]),
        (_attributes(("a", None, "a.json"), ("b", "B", "b.json")), ["b.json"]),
        (_attributes(("a", "A", "a.json"), ("b", "A", "b.json")), ["a.json"]),
    ],
    ids=[
        "no metadata",
        "inline",
        "sidecar",
        "missing sidecar",
        "directory",
        "subdirectory",
        "empty",
        "outside",
        "back-slash",
        "exr prefix",
        "two types",
        "no name",
        "repeated name",
    ],
)
def test_manifest_files_are_the_sidecars_the_detection_follows(tmp_path, monkeypatch, attributes, followed):
    """``manifest_files`` (LoadExr's cache key, T41) lists, from the header alone, every sidecar that
    ``find_cryptomattes`` follows: what it checks with os.path.isfile, in the same order, existing or not."""
    (tmp_path / "shot" / "sub").mkdir(parents=True)
    (tmp_path / "shot" / "manifests").mkdir()
    for name in ("m.json", "sub/m.json", "sub/a.json", "b.json", "a.json"):
        (tmp_path / "shot" / name).write_text(INLINE, encoding="utf-8")
    (tmp_path / "m.json").write_text(INLINE, encoding="utf-8")
    exr_path = tmp_path / "shot" / "s.exr"
    parts = [PartHeader(None, tuple(crypto_channels()), attributes)]
    checked = []
    isfile = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda path: checked.append(path) or isfile(path))
    find_cryptomattes(parts, exr_path)
    monkeypatch.undo()
    expected = [str(tmp_path / "shot" / name) for name in followed]
    assert checked == expected
    assert exr_crypto.manifest_files(parts, exr_path) == expected


def test_manif_file_needs_the_exr_path():
    found = find_cryptomattes([PartHeader(None, (), metadata(manif_file="m.json"))])["CryptoObject"]
    assert found.manifest is None and "no EXR path" in found.manifest_error


@pytest.mark.parametrize(
    ("manifest", "error"),
    [
        ("{not json", "is not valid JSON"),
        ('["13851a76"]', "is a JSON list"),
        ('{"bunny": "zz"}', "maps 'bunny' to 'zz'"),
        ('{"bunny": 5}', "maps 'bunny' to 5"),
        ('{"bunny": "13851a7600"}', "not a hexadecimal 32-bit ID"),
    ],
)
def test_bad_manifest_is_recorded(manifest, error):
    attributes = metadata(manifest=manifest)
    found = find_cryptomattes([PartHeader(None, tuple(crypto_channels()), attributes)])["CryptoObject"]
    assert found.manifest is None
    assert found.manifest_error.startswith("the manifest attribute ") and error in found.manifest_error


# ---------------------------------------------------------------- the harness hash against the specification


def test_harness_hash_matches_the_spec_examples():
    """Spec "Example code and conversions": torus and равнина, unsigned and signed hash, float32 value."""
    for name, unsigned, signed, as_float in [
        ("torus", 4053562365, -241404931, "-1.54943624832e+30"),
        ("равнина", 2518896926, -1776070370, "-1.31926312124e-25"),
    ]:
        hash_value, value = cryptomatte_id(name)
        assert hash_value == unsigned and np.uint32(hash_value).view(np.int32) == signed
        assert f"{value:.12g}" == as_float


@pytest.mark.parametrize("path", CRYPTO_TYPES, ids=lambda p: p.name)
def test_harness_hash_matches_the_committed_manifests(path):
    """Every manifest entry the renderers wrote is the harness's cryptomatte_id of its name (433 entries)."""
    cryptomattes = detect(path)
    assert list(cryptomattes) == CRYPTO_TYPES[path]
    for cryptomatte in cryptomattes.values():
        assert cryptomatte.manifest
        for name, hex_id in cryptomatte.manifest.items():
            assert f"{cryptomatte_id(name)[0]:08x}" == hex_id, (cryptomatte.name, name)
