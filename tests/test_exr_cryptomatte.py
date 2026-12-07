"""The CryptomatteLayer node's matte (T33): the clicked object's exact coverage, per frame.

The T23 design, §1 "CryptomatteLayer", with the audit's E5, E10 and E17. Files
go through the real loader nodes. The reference coverage never comes from the
node's own maths: for the fixtures it is ``crypto_object_truth()``, which the
files were written from, and for the committed renders a separate numpy
computation on OpenImageIO's pixels.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from harness import (
    ExrPart,
    assert_bit_exact,
    beauty_values,
    crypto_object_exr,
    crypto_object_truth,
    crypto_seq_exrs,
    import_pack,
    node_outputs,
    read_exr,
    read_exr_header,
    write_exr,
)
from harness.comfy import FOLDER_PATHS, REPO_ROOT

IMG = REPO_ROOT / "img" / "cryptomatte"
RGBA = ("R", "G", "B", "A")
GROUP = "CryptoObject_layer_group"
KEYS = ("CryptoObject", "CryptoObject00", "CryptoObject01", "CryptoObject02", GROUP)
TRUTH = crypto_object_truth()


def _node():
    return import_pack("modules.load_exr_layer_by_name").CryptomatteLayer()


def _select(cryptomatte, key, x=-1, y=-1, **inputs):
    """The node's outputs and UI data."""
    returned = _node().process_cryptomatte(cryptomatte, key, x_coord=x, y_coord=y, **inputs)
    image, mask = returned["result"]
    return SimpleNamespace(image=image, mask=mask, ui=returned["ui"])


def _loaded(result):
    outputs = node_outputs(result)
    return SimpleNamespace(image=outputs[0], cryptomatte=outputs[2], metadata=outputs[6])


def _load(path):
    return _loaded(import_pack("modules.load_exr").LoadExr().load_image(str(path), False))


def _load_sequence(pattern, start, end):
    return _loaded(import_pack("modules.load_exr_sequence").LoadExrSequence().load_sequence(str(pattern), start, end, 1))


def _solid_pixel(index, shift=0):
    """(x, y) that fixture object ``index`` covers fully: inside its rectangle, or the corner for the background."""
    x, y, _, _ = TRUTH.regions[index]
    return (x + shift) % 64, y


def _ranks(*pixels, name="Id"):
    """A CRYPTOMATTE dict for type ``name`` with one row of ``pixels``, each a list of (ID bits, coverage) ranks."""
    count = 2 * -(-max(map(len, pixels)) // 2)
    group = np.zeros((1, 1, len(pixels), 2 * count), np.float32)
    for x, ranks in enumerate(pixels):
        for rank, (bits, coverage) in enumerate(ranks):
            group[0, 0, x, 2 * rank] = np.array(bits, np.uint32).view(np.float32)
            group[0, 0, x, 2 * rank + 1] = coverage
    group = torch.from_numpy(group)
    levels = {f"{name}{level:02d}": group[..., 4 * level : 4 * level + 4] for level in range(count // 2)}
    return {**levels, f"{name}_layer_group": group}


def _row(*values):
    return np.array([[values]], np.float32)


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


# ---------------------------------------------------------------- node interface


def test_inputs_and_outputs_only_gain_metadata_last():
    node = import_pack("modules.load_exr_layer_by_name").CryptomatteLayer
    inputs = node.INPUT_TYPES()
    assert list(inputs) == ["required", "optional", "hidden"]
    assert inputs["hidden"] == {"node_id": "UNIQUE_ID"}  # no widget and no socket
    assert list(inputs["required"]) == ["cryptomatte", "layer_name"]
    assert list(inputs["optional"]) == ["preview_image", "x_coord", "y_coord", "metadata"]
    assert inputs["required"]["cryptomatte"] == ("CRYPTOMATTE",)
    assert (inputs["required"]["layer_name"][0], inputs["required"]["layer_name"][1]["default"]) == ("STRING", "none")
    assert inputs["optional"]["preview_image"][0] == "IMAGE"
    for name in ("x_coord", "y_coord"):
        kind, options = inputs["optional"][name]
        assert (kind, options["default"], options["min"], options["max"]) == ("INT", -1, -1, 16384)
    # forceInput: a socket and no widget, so a saved workflow's widgets_values still line up.
    metadata_type, metadata_options = inputs["optional"]["metadata"]
    assert (metadata_type, metadata_options["forceInput"]) == ("STRING", True)
    assert (node.RETURN_TYPES, node.RETURN_NAMES) == (("IMAGE", "MASK"), ("image", "mask"))
    assert (node.FUNCTION, node.CATEGORY, node.OUTPUT_NODE) == ("process_cryptomatte", "Image/EXR", True)


# ---------------------------------------------------------------- E5: the matte is the coverage


def test_the_fixture_has_the_audits_tiny_ids():
    """E5's objects: IDs that an epsilon of 1e-6 took for 0, and the background."""
    assert [f"{abs(value):.1e}" for value in TRUTH.ids[[5, 6, 7, 0]]] == ["2.9e-18", "1.2e-19", "3.1e-20", "3.4e-32"]


@pytest.mark.parametrize("with_metadata", [False, True], ids=["no-metadata", "metadata"])
@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("index", range(len(TRUTH.names)), ids=TRUTH.names)
def test_e5_matte_equals_the_objects_coverage(tmp_path, index, key, with_metadata):
    """Every object, whichever key is selected: anti-aliased edges keep 0.5, 0.3 and 0.2, from ranks 0 to 2."""
    loaded = _load(crypto_object_exr(tmp_path))
    inputs = {"metadata": loaded.metadata} if with_metadata else {}
    selected = _select(loaded.cryptomatte, key, *_solid_pixel(index), **inputs)
    assert_bit_exact(selected.mask, TRUTH.coverage[index][None], TRUTH.names[index])
    assert selected.mask.is_contiguous()
    label = TRUTH.names[index] if with_metadata else f"{TRUTH.hashes[index]:08x}"
    assert selected.ui["selected_object"] == [label]
    assert selected.ui["selected_pixels"] == [np.count_nonzero(TRUTH.coverage[index])]


def test_an_edge_pixel_picks_the_object_that_covers_most_of_it(tmp_path):
    loaded = _load(crypto_object_exr(tmp_path))
    for index, (x, y, width, _) in list(enumerate(TRUTH.regions))[1:]:
        assert TRUTH.coverage[:, y, x + width - 1].max() == 0.5
        mask = _select(loaded.cryptomatte, GROUP, x + width - 1, y).mask
        assert_bit_exact(mask, TRUTH.coverage[index][None], TRUTH.names[index])


def _oiio_ranks(path, type_name, components):
    """(IDs as uint32, coverages), each [H, W, 6], from OpenImageIO's pixels placed in the display window."""
    pixels, names = read_exr(path)
    (header,) = read_exr_header(path)
    (x, y, width, height), (_, _, full_width, full_height) = header["data_window"], header["display_window"]
    placed = np.zeros((full_height, full_width, 12), np.float32)
    channels = [names.index(f"{type_name}{level:02d}.{c}") for level in range(3) for c in components]
    placed[y : y + height, x : x + width] = pixels[..., channels]
    return placed[..., 0::2].copy().view(np.uint32), placed[..., 1::2]


@pytest.mark.parametrize(
    ("name", "type_name", "components", "objects"),
    [
        ("bunny_CryptoAsset.exr", "uCryptoAsset", ("red", "green", "blue", "alpha"), 3),
        ("cornellBox_CryptoWildcard.0001.exr", "uCryptoWildcard", RGBA, 7),
        ("cornellBox_CryptoWildcard.0002.exr", "uCryptoWildcard", RGBA, 7),
    ],
)
def test_e5_every_object_of_the_committed_renders(name, type_name, components, objects):
    """Also E5's bunny object with ID 3.36e-27, which selected nothing."""
    loaded = _load(IMG / name)
    ids, coverages = _oiio_ranks(IMG / name, type_name, components)
    manifest = json.loads(loaded.metadata)["cryptomatte"][type_name]["manifest"]
    found = [int(value) for value in np.unique(ids) if value]
    assert len(found) == objects
    for object_id in found:
        coverage = np.where(ids == object_id, coverages.astype(np.float64), 0).sum(-1)
        y, x = np.unravel_index(coverage.argmax(), coverage.shape)
        selected = _select(loaded.cryptomatte, type_name, int(x), int(y), metadata=loaded.metadata)
        assert [manifest[label] for label in selected.ui["selected_object"]] == [f"{object_id:08x}"]
        assert (selected.mask.dtype, selected.mask.shape) == (torch.float32, (1, *coverage.shape))
        np.testing.assert_allclose(selected.mask[0].numpy(), coverage, rtol=0, atol=2**-23, err_msg=f"{object_id:08x}")


def test_the_highest_coverage_is_picked_where_a_render_does_not_sort_its_ranks():
    """cornellBox (V-Ray) has pixels whose rank 0 is the smaller share: here 7% of one object, 93% of another."""
    path = IMG / "cornellBox_CryptoWildcard.0001.exr"
    ids, coverages = _oiio_ranks(path, "uCryptoWildcard", RGBA)
    x, y = 167 + 581, 0
    assert 0 < coverages[y, x, 0] < 0.07 and coverages[y, x, 1] > 0.93
    expected = np.where(ids == ids[y, x, 1], coverages, 0).sum(-1)
    assert_bit_exact(_select(_load(path).cryptomatte, "uCryptoWildcard00", x, y).mask, expected[None], "rank 1's object")


# ---------------------------------------------------------------- the rules, pixel by pixel


def test_the_matte_is_the_sum_over_all_ranks_without_clipping():
    """One ID in several ranks of a pixel (a merged file) adds up; nothing is cut off at 1 or rounded to 0 or 1."""
    a, b = 0x3F800001, 0x40000001
    cryptomatte = _ranks([(a, 0.75), (b, 0.5), (a, 0.5)], [(b, 0.75), (a, 0.001953125)], [(b, 1)], [(a, 1)])
    assert_bit_exact(_select(cryptomatte, "Id00", 3, 0).mask, _row(1.25, 0.001953125, 0, 1), "mask")


def test_coverage_in_the_last_ranks_counts():
    """The object has only ranks 4 and 5 of the first pixel, the last of 3 levels."""
    a = 0x3F800001
    others = [(0x40000001 + rank, 0.125) for rank in range(4)]
    cryptomatte = _ranks([*others, (a, 0.0625), (a, 0.03125)], [(a, 1)])
    assert_bit_exact(_select(cryptomatte, "Id00", 1, 0).mask, _row(0.09375, 1), "mask")


def test_one_id_in_several_ranks_is_picked_by_its_total():
    a, b = 0x3F800001, 0x40000001
    cryptomatte = _ranks([(a, 0.5), (b, 0.25), (b, 0.375)], [(a, 0.5), (b, 0.5)])
    assert _select(cryptomatte, "Id00", 0, 0).ui["selected_object"] == [f"{b:08x}"]
    assert _select(cryptomatte, "Id00", 1, 0).ui["selected_object"] == [f"{a:08x}"]  # a tie: the first rank


@pytest.mark.parametrize(
    "ids",
    [
        (0x3F800000, 0x3F800001),  # neighbouring floats
        (0x0012D687, 0x8012D687),  # denormals that differ in sign
        (0x00000001, 0x00000002),
        (0x7FC00000, 0x7FC00001),  # NaNs, which never equal themselves as numbers
        (0x7FA00000, 0xFFA00000),
        (0x7F800000, 0xFF800000),  # infinities
    ],
    ids=lambda ids: f"{ids[0]:08x}",
)
def test_ids_are_compared_bit_for_bit(ids):
    cryptomatte = _ranks([(ids[0], 0.75), (ids[1], 0.25)], [(ids[1], 1)], [(ids[0], 1)])
    first, second = (_select(cryptomatte, "Id00", x, 0) for x in (2, 1))
    assert_bit_exact(first.mask, _row(0.75, 0, 1), "first")
    assert_bit_exact(second.mask, _row(0.25, 1, 0), "second")
    assert [first.ui["selected_object"], second.ui["selected_object"]] == [[f"{value:08x}"] for value in ids]


def test_no_object_is_never_selected(caplog):
    """ID 0 or -0.0, or no coverage (0, negative or NaN), is passed over; alone, it gives an empty mask."""
    a, b = 0x3F800001, 0x40000001
    empty = [[(0, 1)], [(0x80000000, 1)], [(a, 0)], [(a, -1)], [(a, np.nan)]]
    cryptomatte = _ranks(*empty, *([*ranks, (b, 0.25)] for ranks in empty))
    for x in range(len(empty)):
        nothing = _select(cryptomatte, "Id00", x, 0)
        assert_bit_exact(nothing.mask, _row(*[0] * 10), f"pixel {x}")
        assert (nothing.ui["selected_object"], nothing.ui["selected_pixels"]) == ([], [0])
        assert_bit_exact(_select(cryptomatte, "Id00", x + 5, 0).mask, _row(*[0] * 5, *[0.25] * 5), f"pixel {x + 5}")
    assert sum("no object at" in message for message in _warnings(caplog)) == len(empty)


@pytest.mark.parametrize(("x", "y"), [(-1, -1), (5, -1), (-1, 5), (64, 0), (0, 48), (16384, 16384)])
def test_without_a_pixel_to_pick_from_the_mask_is_empty(tmp_path, caplog, x, y):
    """No click, or a pixel outside the cryptomatte, which is not moved to the nearest edge."""
    selected = _select(_load(crypto_object_exr(tmp_path)).cryptomatte, GROUP, x, y)
    assert_bit_exact(selected.mask, np.zeros((1, 48, 64), np.float32), "mask")
    assert [f"({x}, {y}) is outside the 64x48 cryptomatte" in message for message in _warnings(caplog)] == (
        [True] if min(x, y) >= 0 else []
    )


def test_a_type_with_only_a_preview_has_an_empty_mask(caplog):
    """The preview's colours are not IDs. A preview of 1 or 2 channels gives the image LoadExrLayerByName gives."""
    preview = torch.full((2, 3, 4, 2), 0.5)
    other = _ranks([(0x3F800001, 1)] * 4, name="Other")
    selected = _select({"Id": preview, **other}, "Id", 1, 1)
    assert_bit_exact(selected.mask, np.zeros((2, 3, 4), np.float32), "mask")
    assert_bit_exact(selected.image, np.stack([np.full((2, 3, 4), v, np.float32) for v in (0.5, 0.5, 0)], -1), "image")
    assert_bit_exact(_select({"Id": preview[..., :1]}, "Id").image, np.full((2, 3, 4, 3), 0.5, np.float32), "1 channel")
    assert [message for message in _warnings(caplog) if "'Id' has only a preview" in message]


def test_tensors_that_cannot_hold_ids_raise():
    group = _ranks([(0x3F800001, 1)])["Id_layer_group"]
    for bad in (group.double(), group[..., :3]):
        with pytest.raises(ValueError, match=r"IDs of cryptomatte 'Id' cannot be read.*float32"):
            _select({"Id_layer_group": bad}, "Id_layer_group", 0, 0)
    with pytest.raises(ValueError, match="'Id' has an unsupported shape"):
        _select({"Id": group[..., 0]}, "Id")


# ---------------------------------------------------------------- E17: layer names


def test_e17_an_unknown_name_raises_listing_the_keys(tmp_path):
    cryptomatte = _load(crypto_object_exr(tmp_path)).cryptomatte
    # Whole keys only: no part of a key, no alias and no single channel, which LoadExrLayerByName would take.
    for name in ("nope", "Object", "CryptoObject0", "CryptoObject00.R", "CryptoObject00_alpha", "crypto:CryptoObject"):
        with pytest.raises(ValueError) as raised:
            _select(cryptomatte, name, 10, 10)
        assert all(repr(key) in str(raised.value) for key in (name, *KEYS)), name
    with pytest.raises(ValueError, match=r"'CryptoObject'.*no cryptomatte"):
        _select({}, "CryptoObject")


def test_a_key_in_another_case_must_be_unique():
    first, second = (_ranks([(0x3F800001, coverage)], name=name) for name, coverage in (("Id", 0.5), ("ID", 0.75)))
    assert_bit_exact(_select(first, "ID00", 0, 0).mask, _row(0.5), "another case")
    assert_bit_exact(_select({**first, **second}, "ID00", 0, 0).mask, _row(0.75), "exact")
    with pytest.raises(ValueError, match="ambiguous.*'Id00', 'ID00'"):
        _select({**first, **second}, "id00", 0, 0)


@pytest.mark.parametrize("name", ["none", ""])
def test_no_name_gives_the_placeholders(tmp_path, name):
    for cryptomatte in (_load(crypto_object_exr(tmp_path)).cryptomatte, {}):
        selected = _select(cryptomatte, name, 10, 10)
        assert_bit_exact(selected.image, np.zeros((1, 1, 1, 3), np.float32), "image")
        assert_bit_exact(selected.mask, np.zeros((1, 1, 1), np.float32), "mask")
        assert selected.ui and all(value == [] for value in selected.ui.values())


# ---------------------------------------------------------------- sequences


def test_e10_each_frames_mask_is_its_own_coverage(tmp_path):
    """The audit: 232 px for frame 1, where the old union of both frames gave 338."""
    sequence = crypto_seq_exrs(tmp_path)
    loaded = _load_sequence(sequence.pattern, 1, 2)
    for index in range(len(TRUTH.names)):
        for key in KEYS:
            mask = _select(loaded.cryptomatte, key, *_solid_pixel(index)).mask
            expected = np.stack([TRUTH.coverage[index], np.roll(TRUTH.coverage[index], 5, axis=1)])
            assert_bit_exact(mask, expected, f"{TRUTH.names[index]} by {key}")
        alone = _select(_load(sequence.frames[1]).cryptomatte, GROUP, *_solid_pixel(index)).mask
        assert_bit_exact(mask[:1], alone, "frame 1 alone")


@pytest.mark.parametrize("key", KEYS)
def test_the_image_is_the_first_3_channels_of_every_frame(tmp_path, key):
    sequence = crypto_seq_exrs(tmp_path)
    first = "CryptoObject00" if key == GROUP else key
    expected = []
    for path in sequence.frames.values():
        pixels, names = read_exr(path)
        expected.append(pixels[..., [names.index(f"{first}.{c}") for c in "RGB"]])
    image = _select(_load_sequence(sequence.pattern, 1, 2).cryptomatte, key).image
    assert_bit_exact(image, np.stack(expected), key)
    assert image.is_contiguous()


def _moving_sequence(directory, frames, manifest=None):
    """``shot.####.exr``, each frame ``crypto_object`` shifted right by its frame number. Returns the pattern."""
    path = crypto_object_exr(directory)
    pixels, names = read_exr(path)
    attributes = read_exr_header(path)[0]["cryptomatte"]
    if manifest is not None:
        (attribute,) = (name for name in attributes if name.endswith("/manifest"))
        attributes[attribute] = json.dumps(manifest)
    for frame in frames:
        part = ExrPart(np.roll(pixels, frame, axis=1), names, "float", attributes=attributes)
        write_exr(directory / f"shot.{frame:04d}.exr", part)
    return directory / "shot.####.exr"


@pytest.mark.parametrize("with_metadata", [False, True], ids=["no-metadata", "metadata"])
@pytest.mark.parametrize("missing", [2, 4], ids=["middle", "last"])
def test_a_missing_frame_is_empty_and_moves_no_other(tmp_path, missing, with_metadata):
    frames = sorted({1, 2, 3, 4} - {missing})
    loaded = _load_sequence(_moving_sequence(tmp_path, frames), 1, 4)
    inputs = {"metadata": loaded.metadata} if with_metadata else {}
    for index in range(len(TRUTH.names)):
        expected = [np.roll(TRUTH.coverage[index], f, axis=1) * np.float32(f in frames) for f in (1, 2, 3, 4)]
        mask = _select(loaded.cryptomatte, "CryptoObject", *_solid_pixel(index, shift=1), **inputs).mask
        assert_bit_exact(mask, np.stack(expected), TRUTH.names[index])


def test_a_missing_first_frame_has_nothing_to_click(tmp_path, caplog):
    """The preview then shows the fill, and the click is always in the frame the preview shows."""
    loaded = _load_sequence(_moving_sequence(tmp_path, (2, 3)), 1, 3)
    selected = _select(loaded.cryptomatte, GROUP, 10, 10, metadata=loaded.metadata, preview_image=loaded.image)
    assert_bit_exact(selected.mask, np.zeros((3, 48, 64), np.float32), "mask")
    assert selected.image.shape == (3, 48, 64, 3) and selected.image[1:].any()
    assert (selected.ui["selected_object"], selected.ui["selected_pixels"]) == ([], [0])
    assert [message for message in _warnings(caplog) if "no objects at all; is it missing?" in message]


def test_a_level_that_only_some_frames_have_still_counts(tmp_path):
    """Frame 1 has rank level 00, frame 2 also 01, where the object has its share."""
    object_id, other = (np.float32(value) for value in (1.5, 2.5))
    frames = {1: [object_id, 1, 0, 0], 2: [other, 0.5, 0, 0, object_id, 0.25, 0, 0]}
    for frame, values in frames.items():
        channels = [f"Id{level:02d}.{c}" for level in range(len(values) // 4) for c in RGBA]
        pixels = np.broadcast_to(np.array(values, np.float32), (2, 3, len(values)))
        write_exr(tmp_path / f"shot.{frame:04d}.exr", ExrPart(pixels, channels, "float", attributes={"cryptomatte/a/name": "Id"}))
    loaded = _load_sequence(tmp_path / "shot.####.exr", 1, 2)
    for key in ("Id00", "Id01"):
        mask = _select(loaded.cryptomatte, key, 0, 0, metadata=loaded.metadata).mask
        assert_bit_exact(mask, np.stack([np.full((2, 3), v, np.float32) for v in (1, 0.25)]), key)


# ---------------------------------------------------------------- the metadata input


def test_the_object_is_named_in_the_log(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    loaded = _load(crypto_object_exr(tmp_path))
    _select(loaded.cryptomatte, "CryptoObject00", *_solid_pixel(5), metadata=loaded.metadata)
    (message,) = [m for m in caplog.messages if "selected" in m]
    assert f"'CryptoObject': selected {TRUTH.names[5]} at" in message


def test_an_object_the_manifest_lacks_is_shown_by_id(tmp_path):
    """A sequence's manifest is the first loaded frame's; names that share an ID are all shown."""
    known, unknown = f"{TRUTH.hashes[1]:08x}", f"{TRUTH.hashes[2]:08x}"
    loaded = _load_sequence(_moving_sequence(tmp_path, (1, 2), {"one": known, "twin": known}), 1, 2)
    for index, label in ((1, "one, twin"), (2, unknown)):
        selected = _select(loaded.cryptomatte, GROUP, *_solid_pixel(index, shift=1), metadata=loaded.metadata)
        assert selected.ui["selected_object"] == [label]
        assert_bit_exact(selected.mask[0], np.roll(TRUTH.coverage[index], 1, axis=1), label)


def test_metadata_tells_a_preview_from_another_types_level(tmp_path):
    """Type ``Id`` has level 11; ``Id12`` is a type of its own with only a preview."""
    attributes = {"cryptomatte/a/name": "Id", "cryptomatte/b/name": "Id12"}
    channels = [f"{layer}.{c}" for layer in ("Id11", "Id12") for c in RGBA]
    path = write_exr(tmp_path / "x.exr", ExrPart(np.ones((2, 3, 8), np.float32), channels, "float", attributes=attributes))
    loaded = _load(path)
    assert list(loaded.cryptomatte) == ["Id11", "Id_layer_group", "Id12"]
    for key, value in (("Id11", 2), ("Id_layer_group", 2), ("Id12", 0)):
        mask = _select(loaded.cryptomatte, key, 0, 0, metadata=loaded.metadata).mask
        assert_bit_exact(mask, np.full((1, 2, 3), value, np.float32), key)


def test_bad_metadata_raises(tmp_path):
    loaded = _load(crypto_object_exr(tmp_path))
    good = json.loads(loaded.metadata)["cryptomatte"]["CryptoObject"]

    def table(**types):
        return json.dumps({"cryptomatte": types})

    for metadata, problem in {
        "": "is not valid JSON",
        "{not json": "is not valid JSON",
        "[]": "has no 'cryptomatte'",
        json.dumps({"layer_info": {}}): "has no 'cryptomatte'",
        table(): r"has no cryptomatte with a 'CryptoObject01' layer, only \[\]",
        table(Other=good): r"has no cryptomatte with a 'CryptoObject01' layer, only \['Other'\]",
        table(CryptoObject={**good, "levels": [0]}): "has no cryptomatte with a 'CryptoObject01' layer",
        table(CryptoObject={**good, "levels": [0, 1]}): r"does not match.*2 level\(s\).*'CryptoObject'.*12 channels",
        table(CryptoObject={**good, "levels": ["00"]}): "does not describe the levels and manifest of cryptomatte",
        table(CryptoObject={**good, "manifest": "x"}): "does not describe the levels and manifest of cryptomatte",
        table(CryptoObject=None): "does not describe the levels and manifest of cryptomatte",
    }.items():
        with pytest.raises(ValueError, match=f"The 'metadata' input {problem}.*loader that gives 'cryptomatte'"):
            _select(loaded.cryptomatte, "CryptoObject01", metadata=metadata)


# ---------------------------------------------------------------- the preview


def _preview_pixels(ui):
    from PIL import Image

    (preview,) = ui["preview_image"]
    with Image.open(f"{FOLDER_PATHS.get_temp_directory()}/{preview['filename']}") as image:
        return np.asarray(image).astype(int)


def test_the_preview_is_striped_wherever_the_object_is(tmp_path, caplog):
    """Also where it covers less than half of a pixel."""
    loaded = _load(crypto_object_exr(tmp_path))
    grey = torch.full((1, 48, 64, 3), 0.5)
    selected = _select(loaded.cryptomatte, GROUP, *_solid_pixel(1), preview_image=grey)
    assert (selected.ui["image_width"], selected.ui["image_height"]) == ([64], [48])
    change = np.abs(_preview_pixels(selected.ui) - 127)
    np.testing.assert_array_equal(change, np.where(TRUTH.coverage[1][..., None] > 0, 40, 0).repeat(3, 2))
    assert not _warnings(caplog)


@pytest.mark.parametrize("shape", [(1, 96, 128, 3), (1, 24, 32, 4), (3, 48, 63, 3), (1, 1, 1, 3), (0, 48, 64, 3), (48, 64)])
def test_a_preview_of_another_size_only_warns(tmp_path, caplog, shape):
    """The click stays in the cryptomatte's pixels. A preview that is no image at all only warns too."""
    loaded = _load(crypto_object_exr(tmp_path))
    selected = _select(loaded.cryptomatte, GROUP, *_solid_pixel(1), preview_image=torch.zeros(shape))
    assert_bit_exact(selected.mask, TRUTH.coverage[1][None], "mask")
    if len(shape) == 4 and shape[0]:
        (message,) = _warnings(caplog)
        assert f"preview_image is {shape[2]}x{shape[1]} but the cryptomatte is 64x48" in message
        assert not _preview_pixels(selected.ui)[..., :3].any()  # no stripes: they would not fit
    else:
        assert _warnings(caplog) and selected.ui["preview_image"] == []


def test_ui_data_has_the_same_lists_on_every_run(tmp_path):
    """ComfyUI joins the first run's keys over all runs when an input is a list, such as ["CryptoObject00", "none"]."""
    loaded = _load(crypto_object_exr(tmp_path))
    runs = [
        _select(loaded.cryptomatte, name, x, 0, preview_image=preview).ui
        for name in (GROUP, "none", "")
        for x in (-1, 0)
        for preview in (None, torch.zeros(1, 48, 64, 3), torch.zeros(1, 48, 64, 7))
    ]
    assert {tuple(ui) for ui in runs} == {tuple(runs[0])}
    assert all(isinstance(value, list) for ui in runs for value in ui.values())
    json.dumps(runs)


def test_every_node_has_its_own_preview_file(tmp_path):
    """The ids are those of a plain node, of nodes in subgraphs, and of nodes that a node expanded into."""
    loaded = _load(crypto_object_exr(tmp_path))
    node = import_pack("modules.load_exr_layer_by_name").CryptomatteLayer()

    def filename(node, **inputs):
        ui = node.process_cryptomatte(loaded.cryptomatte, GROUP, preview_image=torch.zeros(1, 48, 64, 3), **inputs)["ui"]
        assert _preview_pixels(ui).shape == (48, 64, 3)
        return ui["preview_image"][0]["filename"]

    ids = ["7", "12:7", "12_7", "12.7", "1:27", "12:3:7", "12.0.0.a/b\\c"]
    names = [filename(node, node_id=node_id) for node_id in ids]
    assert names[0] == "cryptomatte_preview_7.png"
    assert len(set(names)) == len(ids)
    assert not set('<>:"/\\|?*') & set("".join(names))
    other = type(node)()
    assert filename(node) not in (*names, filename(other))  # plain Python calls, without an id


@pytest.mark.parametrize(("x", "y"), [(-1, -1), (10, 7), (500, 3)])
def test_ui_data_holds_the_pixel_that_was_run(tmp_path, x, y):
    """The status bar shows it: the widgets may have changed since the run was queued."""
    ui = _select(_load(crypto_object_exr(tmp_path)).cryptomatte, GROUP, x, y).ui
    assert (ui["x_coord"], ui["y_coord"]) == ([x], [y])


def test_the_inputs_are_not_changed(tmp_path):
    loaded = _load(crypto_object_exr(tmp_path))
    before = {key: tensor.clone() for key, tensor in loaded.cryptomatte.items()}
    _select(loaded.cryptomatte, "CryptoObject00", *_solid_pixel(1), preview_image=torch.from_numpy(beauty_values()[None]))
    for key, tensor in before.items():
        assert_bit_exact(loaded.cryptomatte[key], tensor, key)
