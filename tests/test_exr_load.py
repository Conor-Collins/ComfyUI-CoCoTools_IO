"""LoadExr returns what the T23 design says (ticket T30): utils/exr_utils.py and modules/load_exr.py.

References are OpenImageIO read directly (``read_exr``), put into the pixel
frame by this file's own ``_in_frame`` rather than the pack's ``place``. The
broad tests run over every audit layout and every EXR under ``img/``, in both
window modes; the E1-E11 tests are the design's §2 assertions.
"""

from __future__ import annotations

import hashlib
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from harness import (
    EXR_FIXTURES,
    ExrPart,
    assert_bit_exact,
    beauty_values,
    crypto_object_exr,
    crypto_object_truth,
    deep_exr,
    dw_offset_exr,
    dw_overscan_exr,
    import_pack,
    layers_dotted_exr,
    mixed_types_exr,
    multipart_exr,
    multipart_nobeautyfirst_exr,
    node_outputs,
    object_ids,
    pattern_values,
    read_exr,
    read_exr_header,
    rewrite_keeping_size_and_mtime,
    special_values,
    uint32_only_exr,
    write_exr,
)
from harness.comfy import REPO_ROOT

MODES = ("display", "data+display")
RGB, RGBA = ("R", "G", "B"), ("R", "G", "B", "A")
MULTIPART_0001 = "img/exr/multipart.0001.exr"
SINGLEPART_0001 = "img/exr/singlepart.0001.exr"
BUNNY = "img/cryptomatte/bunny_CryptoAsset.exr"
CORNELL = "img/cryptomatte/cornellBox_CryptoWildcard.0001.exr"

# Every file, with its image source: (part, channels, rule).
PART_0_RGB = (0, RGB, "rgb")
FILES = {
    **dict.fromkeys(EXR_FIXTURES, PART_0_RGB),
    "multipart_nobeautyfirst.exr": (1, RGB, "rgb"),
    "uint32_only.exr": (0, ("id",), "first_layer"),
    "img/exr/cocotools_rhino_demo.exr": PART_0_RGB,
    "img/exr/multichannel.exr": PART_0_RGB,
    MULTIPART_0001: PART_0_RGB,
    SINGLEPART_0001: PART_0_RGB,
    BUNNY: (0, ("uCryptoAsset.red", "uCryptoAsset.green", "uCryptoAsset.blue"), "first_layer"),
    CORNELL: PART_0_RGB,
    "img/cryptomatte/multichannel_beauty.exr": PART_0_RGB,
}


def _path(name, tmp_path):
    return EXR_FIXTURES[name](tmp_path) if name in EXR_FIXTURES else REPO_ROOT / name


def _strict_json(text):
    """Parse as a browser's JSON.parse does, which takes no NaN or Infinity."""

    def refuse(constant):
        raise ValueError(f"not JSON: {constant}")

    return json.loads(text, parse_constant=refuse)


def _load(path, normalize=False, **inputs):
    """LoadExr's outputs by name, with the metadata parsed (its text is kept as ``metadata_json``)."""
    outputs = node_outputs(import_pack("modules.load_exr").LoadExr().load_image(str(path), normalize, **inputs))
    names = ("image", "alpha", "cryptomatte", "layers", "layer_names", "raw", "metadata")
    loaded = SimpleNamespace(**dict(zip(names, outputs, strict=True)))
    assert isinstance(loaded.metadata, str)
    loaded.metadata_json = loaded.metadata
    loaded.metadata = _strict_json(loaded.metadata)
    return loaded


def _in_frame(pixels, data_window, frame):
    """``pixels`` (covering ``data_window``) as ``frame`` shows them, cut from a zero canvas that holds both."""
    (dx, dy, dw, dh), (fx, fy, fw, fh) = data_window, frame
    x, y = min(dx, fx), min(dy, fy)
    canvas = np.zeros((max(dy + dh, fy + fh) - y, max(dx + dw, fx + fw) - x, *pixels.shape[2:]), pixels.dtype)
    canvas[dy - y : dy - y + dh, dx - x : dx - x + dw] = pixels
    return canvas[fy - y : fy - y + fh, fx - x : fx - x + fw].copy()


def _frame(header, mode):
    """The design's W for ``mode``, as (x, y, width, height)."""
    windows = [header[0]["display_window"]]
    if mode == "data+display":
        windows += [part["data_window"] for part in header]
    x, y = min(w[0] for w in windows), min(w[1] for w in windows)
    return x, y, max(w[0] + w[2] for w in windows) - x, max(w[1] + w[3] for w in windows) - y


def _reference(path, mode="display"):
    """{(part, channel): plane in the frame} read with OpenImageIO: int64 for uint channels, float32 otherwise."""
    header = read_exr_header(path)
    planes = {}
    for index, part in enumerate(header):
        as_float, names = read_exr(path, index)
        types = [pixel_type for _, pixel_type in part["channels"]]
        as_uint = read_exr(path, index, "uint")[0].astype(np.int64) if "uint" in types else None
        for k, (name, pixel_type) in enumerate(zip(names, types, strict=True)):
            pixels = (as_uint if pixel_type == "uint" else as_float)[..., k]
            planes[index, name] = _in_frame(pixels, part["data_window"], _frame(header, mode))
    return planes


def _image_source(part, channels, rule):
    """``metadata.image_source`` when every channel is in one part."""
    return {"part": part, "channels": list(channels), "channel_parts": [part] * len(channels), "rule": rule}


def _assert_same(actual, expected, what):
    """Same dtype, shape and values; float32 bit for bit."""
    actual = actual.numpy() if isinstance(actual, torch.Tensor) else actual
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape), what
    if expected.dtype == np.float32:
        assert_bit_exact(actual, expected, what)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=what)


def _channel(tensor, index):
    """[h,w]: one channel of a layer or cryptomatte tensor of batch 1."""
    assert tensor.shape[0] == 1
    return tensor[0] if tensor.dim() == 3 else tensor[0, ..., index]


# ---------------------------------------------------------------- every file, both windows


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", sorted(FILES))
def test_every_channel_lands_once_and_unchanged(tmp_path, name, mode):
    path = _path(name, tmp_path)
    loaded = _load(path, window=mode)
    reference = _reference(path, mode)
    info = loaded.metadata["layer_info"]
    assert list(info) == list(loaded.layers)
    landed = []
    for key, tensor in loaded.layers.items():
        channels = info[key]["channels"]
        assert tensor.shape[3:] == (() if len(channels) == 1 else (len(channels),)), key
        for index, channel in enumerate(channels):
            ref = (info[key]["part"], channel)
            _assert_same(_channel(tensor, index), reference[ref], f"{key} {ref}")
            landed.append((ref, key))
    for type_name, found in loaded.metadata["cryptomatte"].items():
        group = loaded.cryptomatte[f"{type_name}_layer_group"]
        for index, channel in enumerate(found["preview_channels"]):
            ref = (found["part"], channel)
            _assert_same(loaded.cryptomatte[type_name][0, ..., index], reference[ref], f"{ref}")
            landed.append((ref, f"crypto:{type_name}"))
        assert group.shape[3] == len(found["rank_channels"]) == 4 * len(found["levels"])
        for index, channel in enumerate(found["rank_channels"]):
            ref, level = (found["part"], channel), f"{type_name}{found['levels'][index // 4]:02d}"
            _assert_same(group[0, ..., index], reference[ref], f"group {ref}")
            _assert_same(loaded.cryptomatte[level][0, ..., index % 4], reference[ref], f"{level} {ref}")
            assert loaded.cryptomatte[level].shape[3] == 4
            landed.append((ref, f"crypto:{level}"))
    assert len(landed) == len(dict(landed)) == len(reference), "each channel lands in exactly one key"
    recorded = {(p["index"], c["name"]): c["layer"] for p in loaded.metadata["parts"] for c in p["channels"]}
    assert recorded == dict(landed)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", sorted(FILES))
def test_image_and_alpha_are_the_source_parts_planes(tmp_path, name, mode):
    """The whole placed planes: RGB (or the channel x3), and A, or 1 inside the data window when there is no A."""
    path = _path(name, tmp_path)
    loaded = _load(path, window=mode)
    part, channels, rule = FILES[name]
    assert loaded.metadata["image_source"] == _image_source(part, channels, rule)
    header, reference = read_exr_header(path), _reference(path, mode)
    planes = [reference[part, channel] for channel in channels]
    expected = np.stack(planes * 3 if len(planes) == 1 else planes, -1).astype(np.float32)
    assert_bit_exact(loaded.image, expected[None], "image")
    x, y, width, height = data_window = header[part]["data_window"]
    ones = _in_frame(np.ones((height, width), np.float32), data_window, _frame(header, mode))
    assert_bit_exact(loaded.alpha, reference.get((part, "A"), ones)[None], "alpha")


@pytest.mark.parametrize("name", sorted(FILES))
def test_names_and_metadata(tmp_path, name):
    path = _path(name, tmp_path)
    loaded = _load(path)
    header, metadata = read_exr_header(path), loaded.metadata
    assert loaded.layer_names == sorted(loaded.layers) + [f"crypto:{key}" for key in loaded.cryptomatte]
    assert loaded.raw == [channel for part in header for channel, _ in part["channels"]]
    assert set(metadata) == {
        *("subimages", "is_multipart", "subimage_count", "file_path", "layer_types"),
        *("window", "display_window", "parts", "layer_info", "image_source", "cryptomatte"),
    }  # in particular not "layers", which js/load_exr_layer_by_name.js reads as an array
    for key, tensor in loaded.layers.items():
        assert metadata["layer_info"][key]["dtype"] == str(tensor.dtype).removeprefix("torch.")
        assert metadata["layer_types"][key] == ("MASK" if tensor.dim() == 3 else "IMAGE")
    assert metadata["layer_types"].keys() == loaded.layers.keys()
    assert metadata["file_path"] == str(path)
    assert (metadata["is_multipart"], metadata["subimage_count"]) == (len(header) > 1, len(header))
    for part, subimage, expected in zip(metadata["parts"], metadata["subimages"], header, strict=True):
        assert part["name"] == expected["name"]
        assert tuple(part["data_window"].values()) == expected["data_window"]
        assert [(c["name"], c["type"]) for c in part["channels"]] == list(expected["channels"])
        assert subimage["name"] == (expected["name"] or "default")
        assert (subimage["width"], subimage["height"]) == expected["data_window"][2:]
        assert subimage["channel_names"] == [channel for channel, _ in expected["channels"]]
        assert subimage["extra_attributes"]["compression"] == expected["compression"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", sorted(FILES))
def test_layer_info_meets_load_exr_layer_by_names_contract(tmp_path, name, mode):
    """LoadExrLayerByName (T31) raises unless ``layer_info`` describes exactly the ``layers`` tensors."""
    short_channel_name = import_pack("utils.exr_layers").short_channel_name
    loaded = _load(_path(name, tmp_path), window=mode)
    info = loaded.metadata["layer_info"]
    assert info.keys() == loaded.layers.keys()  # so no cryptomatte keys
    for key, tensor in loaded.layers.items():
        channels = info[key]["channels"]
        assert len(channels) == (1 if tensor.dim() == 3 else tensor.shape[3]), key
        assert info[key]["short_names"] == [short_channel_name(channel) for channel in channels], key


def test_metadata_is_strict_json_when_attributes_are_not_finite(tmp_path):
    attributes = {
        "cameraNear": float("inf"),
        "cameraFar": -float("inf"),
        "shutter": float("nan"),
        "worldToCamera": ("matrix", (1.0, float("nan"), float("inf"), *[0.0] * 13)),
        "center": ("vector", (0.5, -float("inf"), float("nan"))),
    }
    path = write_exr(tmp_path / "attributes.exr", ExrPart(special_values("float"), attributes=attributes))
    found = _load(path).metadata["subimages"][0]["extra_attributes"]  # _load parses strictly
    assert (found["cameraNear"], found["cameraFar"], found["shutter"]) == ("Infinity", "-Infinity", "NaN")
    assert found["worldToCamera"] == [1.0, "NaN", "Infinity", *[0.0] * 13]
    assert found["center"] == [0.5, "-Infinity", "NaN"]


def test_json_safe_reaches_into_numpy_values():
    """For header types OpenImageIO reads but does not write, such as double."""
    json_safe = import_pack("utils.exr_utils")._json_safe
    values = {"array": np.array([[1.5, np.nan], [np.inf, -np.inf]]), "double": np.float64("-inf"), "id": np.uint32(7)}
    assert json_safe(values) == {"array": [[1.5, "NaN"], ["Infinity", "-Infinity"]], "double": "-Infinity", "id": 7}


# ---------------------------------------------------------------- the node


def test_node_interface_only_gains_window_at_the_end():
    LoadExr = import_pack("modules.load_exr").LoadExr
    inputs = LoadExr.INPUT_TYPES()
    assert list(inputs) == ["required", "optional", "hidden"]
    assert list(inputs["required"]) == ["image_path", "normalize"]
    assert inputs["required"]["normalize"][1]["default"] is False
    assert list(inputs["optional"]) == ["window"]
    options, settings = inputs["optional"]["window"]
    assert tuple(options) == import_pack("utils.exr_read").WINDOW_MODES == MODES
    assert settings["default"] == "display"
    assert inputs["hidden"] == {"node_id": "UNIQUE_ID", "layer_data": "DICT"}
    assert LoadExr.RETURN_TYPES == ("IMAGE", "MASK", "CRYPTOMATTE", "LAYERS", "STRING", "STRING", "STRING")
    names = ("image", "alpha", "cryptomatte", "layers", "layer names", "raw layer info", "metadata")
    assert names == LoadExr.RETURN_NAMES


def test_is_changed_keys_on_window(tmp_path):
    LoadExr = import_pack("modules.load_exr").LoadExr
    path = str(dw_overscan_exr(tmp_path))
    display = LoadExr.IS_CHANGED(image_path=path, normalize=False, window="display")
    assert display == LoadExr.IS_CHANGED(image_path=path, normalize=False)  # a 0.4.2 workflow has no window
    assert display != LoadExr.IS_CHANGED(image_path=path, normalize=False, window="data+display")
    assert display != LoadExr.IS_CHANGED(image_path=path, normalize=True, window="display")


@pytest.mark.parametrize("in_place", [True, False], ids=["rewritten in place", "replaced"])
def test_is_changed_notices_a_rewrite_that_keeps_size_and_mtime(tmp_path, in_place):
    """T41: the key held only the modification time and the size, so a file rewritten within one
    modification-time tick, or given its old one back, kept its old outputs. The inode and the status-change
    time now count too."""
    LoadExr = import_pack("modules.load_exr").LoadExr
    path, other = (
        write_exr(tmp_path / name, ExrPart(pattern_values(4) + offset, RGBA, "float", "none"))
        for offset, name in ((0, "shot.exr"), (1, "other.exr"))
    )
    key = LoadExr.IS_CHANGED(image_path=str(path))
    assert key == LoadExr.IS_CHANGED(image_path=str(path))
    before, after = rewrite_keeping_size_and_mtime(path, other.read_bytes(), in_place)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert (after.st_ino == before.st_ino) is in_place
    assert LoadExr.IS_CHANGED(image_path=str(path)) != key
    assert_bit_exact(_load(path).image[0], (pattern_values(4) + 1)[..., :3], "the new pixels")


CRYPTO_ID = {
    "cryptomatte/abc/name": "Id",
    "cryptomatte/abc/hash": "MurmurHash3_32",
    "cryptomatte/abc/conversion": "uint32_to_float32",
}


def _id_exr(path, **fields):
    """A one-level cryptomatte ``Id`` with ``cryptomatte/abc/<field>`` attributes added from ``fields``."""
    attributes = {**CRYPTO_ID, **{f"cryptomatte/abc/{field}": value for field, value in fields.items()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_exr(path, ExrPart(pattern_values(4), [f"Id00.{c}" for c in RGBA], "float", attributes=attributes))


def test_is_changed_follows_the_manifest_sidecar(tmp_path):
    """T41: the key ignored the manif_file sidecar, so a new, changed or deleted manifest kept the old metadata."""
    LoadExr = import_pack("modules.load_exr").LoadExr
    path, sidecar = _id_exr(tmp_path / "id.exr", manif_file="ids.json"), tmp_path / "ids.json"

    def state():
        manifest = _load(path).metadata["cryptomatte"]["Id"]["manifest"]
        return LoadExr.IS_CHANGED(image_path=str(path)), manifest

    missing = state()
    assert missing[1] is None
    sidecar.write_text('{"cube": "3f800000"}')
    created = state()
    rewrite_keeping_size_and_mtime(sidecar, b'{"cone": "3f800000"}')
    rewritten = state()
    sidecar.unlink()
    assert [manifest for _, manifest in (created, rewritten)] == [{"cube": "3f800000"}, {"cone": "3f800000"}]
    assert len({missing[0], created[0], rewritten[0]}) == 3
    assert state() == missing


def test_is_changed_ignores_files_the_load_does_not_read(tmp_path):
    """Only a sidecar the load follows counts: not a refused manif_file, nor a JSON file nobody names."""
    LoadExr = import_pack("modules.load_exr").LoadExr
    refused = _id_exr(tmp_path / "shots" / "refused.exr", manif_file="../ids.json")
    plain = _id_exr(tmp_path / "shots" / "plain.exr", manifest='{"cube": "3f800000"}')
    keys = [LoadExr.IS_CHANGED(image_path=str(path)) for path in (refused, plain)]
    (tmp_path / "ids.json").write_text('{"cube": "3f800000"}')
    (tmp_path / "shots" / "ids.json").write_text('{"cube": "3f800000"}')
    assert [LoadExr.IS_CHANGED(image_path=str(path)) for path in (refused, plain)] == keys
    assert "leads outside the EXR's directory" in _load(refused).metadata["cryptomatte"]["Id"]["manifest_error"]


def test_is_changed_always_runs_a_file_it_cannot_read(tmp_path):
    LoadExr = import_pack("modules.load_exr").LoadExr
    path = tmp_path / "cut.exr"
    path.write_bytes(dw_offset_exr(tmp_path).read_bytes()[:100])
    for image_path in (path, tmp_path / "nope.exr", tmp_path):
        key = LoadExr.IS_CHANGED(image_path=str(image_path))
        assert key != key  # NaN


def test_layer_data_is_ignored(tmp_path):
    path = layers_dotted_exr(tmp_path)
    assert _load(path, layer_data={"subimages": []}).layer_names == _load(path).layer_names


def test_errors_name_the_problem(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"nope\.exr"):
        _load(tmp_path / "nope.exr")
    with pytest.raises(ValueError, match="deep data"):
        _load(deep_exr(tmp_path))
    with pytest.raises(ValueError, match="window mode"):
        _load(dw_offset_exr(tmp_path), window="union")


def test_outputs_share_no_memory(tmp_path):
    """A node that edits one output in place must not change another."""
    for path in (crypto_object_exr(tmp_path), write_exr(tmp_path / "a.exr", ExrPart(pattern_values(1), ("A",)))):
        loaded = _load(path)
        tensors = [loaded.image, loaded.alpha, *loaded.layers.values(), *loaded.cryptomatte.values()]
        assert len({tensor.untyped_storage().data_ptr() for tensor in tensors}) == len(tensors)


# The sha256 of the image bytes the 0.4.2 release (f456539) returned for these files, and their [h, w].
IMAGES_OF_0_4_2 = {
    "layers_dotted.exr": (48, 64, "11ca24be90db0b46c1e8e54faa4f30acbc9d2323782b3e456ac34ef85bed7e57"),
    "img/exr/cocotools_rhino_demo.exr": (
        *(144, 256),
        "936c0dc28c62272c743af01d26e3cf3527d8bc9801a17df9e780a0342eaca8b5",
    ),
    "img/exr/multichannel.exr": (128, 128, "1dde68a7be32176bde88b53bf42ff7dd271fbd31dd05eb6c47a6e863b66a5865"),
}


@pytest.mark.parametrize("name", IMAGES_OF_0_4_2)
def test_image_is_bit_equal_to_0_4_2(tmp_path, name):
    height, width, digest = IMAGES_OF_0_4_2[name]
    image = _load(_path(name, tmp_path)).image
    assert (image.dtype, image.shape) == (torch.float32, (1, height, width, 3))
    assert hashlib.sha256(image.numpy().tobytes()).hexdigest() == digest


# ---------------------------------------------------------------- the design's §2 assertions


@pytest.mark.parametrize(("name", "count"), [("multipart.exr", 23), (MULTIPART_0001, 20)])
def test_e1_every_channel_is_reachable_by_key_and_short_name(tmp_path, name, count):
    """The loader's half of E1's last assertion: what LoadExrLayerByName gets for ``<key>.<short name>``."""
    resolve_layer_name = import_pack("utils.exr_layers").resolve_layer_name
    path = _path(name, tmp_path)
    loaded, reference = _load(path), _reference(path)
    info = loaded.metadata["layer_info"]
    short_names = {key: layer["short_names"] for key, layer in info.items()}
    assert len(reference) == count
    for part in loaded.metadata["parts"]:
        for channel in part["channels"]:
            selected = f"{channel['layer']}.{channel['name'].rpartition('.')[2]}"
            key, index = resolve_layer_name(loaded.layers, short_names, selected)
            _assert_same(_channel(loaded.layers[key], index), reference[part["index"], channel["name"]], selected)


@pytest.mark.parametrize("name", sorted(FILES))
def test_load_exr_layer_by_name_reads_every_channel_from_the_real_outputs(tmp_path, name):
    """LoadExr's ``layers`` and ``metadata`` wired into LoadExrLayerByName, as in a workflow."""
    LoadExrLayerByName = import_pack("modules.load_exr_layer_by_name").LoadExrLayerByName
    path = _path(name, tmp_path)
    loaded, reference = _load(path), _reference(path)
    for key, info in loaded.metadata["layer_info"].items():
        for channel, short_name in zip(info["channels"], info["short_names"], strict=True):
            selected = f"{key}.{short_name}"
            _, mask = LoadExrLayerByName().process_layer(loaded.layers, selected, metadata=loaded.metadata_json)
            assert_bit_exact(mask[0], reference[info["part"], channel].astype(np.float32), selected)


def test_e1_parts_keep_their_channels(tmp_path):
    path = multipart_exr(tmp_path)
    layers, reference = _load(path).layers, _reference(path)
    assert layers["uv"].shape == (1, 48, 64, 2)
    assert_bit_exact(layers["specular.spec"][0, ..., 1], reference[2, "spec.G"], "spec.G")
    assert_bit_exact(layers["normals"][0, ..., 3], reference[5, "N.W"], "N.W")


def test_e2_layers_keep_their_channel_count(tmp_path):
    path = layers_dotted_exr(tmp_path)
    layers = _load(path).layers
    assert layers["motion"].shape == (1, 48, 64, 4)
    assert_bit_exact(layers["motion"][0, ..., 3], _reference(path)[0, "motion.w"], "motion.w")
    assert layers["uv"].shape == (1, 48, 64, 2)
    assert layers["Z"].shape == layers["width"].shape == (1, 48, 64)
    assert not [key for key in layers if key.endswith("_alpha")]


def test_e2_repo_files_keep_left_z_and_cryptomatte_alpha():
    layers = _load(REPO_ROOT / SINGLEPART_0001).layers
    assert layers["left"].shape == (1, 1556, 2048, 5)
    assert_bit_exact(layers["left"][0, ..., 4], _reference(REPO_ROOT / SINGLEPART_0001)[0, "left.Z"], "left.Z")
    group = _load(REPO_ROOT / BUNNY).cryptomatte["uCryptoAsset_layer_group"]
    assert group.shape == (1, 720, 1280, 12)
    assert_bit_exact(group[0, ..., 3], _reference(REPO_ROOT / BUNNY)[0, "uCryptoAsset00.alpha"], "alpha")


def test_e3_dw_offset(tmp_path):
    path = dw_offset_exr(tmp_path)
    data, loaded = read_exr(path)[0], _load(path)
    assert loaded.image.shape == (1, 48, 64, 3)
    assert_bit_exact(loaded.image[0, 5, 10], data[0, 0, :3], "image[0, 5, 10]")
    assert loaded.image[0, 0, 0].tolist() == [0, 0, 0]
    assert loaded.alpha[0, 0, 0] == 0
    assert loaded.metadata["window"] == {"mode": "display", "x": 0, "y": 0, "width": 64, "height": 48}


def test_e3_dw_overscan(tmp_path):
    path = dw_overscan_exr(tmp_path)
    data, display, union = read_exr(path)[0], _load(path), _load(path, window="data+display")
    assert display.image.shape == (1, 48, 64, 3)
    assert_bit_exact(display.image[0, 0, 0], data[8, 8, :3], "display image[0, 0, 0]")
    assert_bit_exact(display.alpha[0], data[8:56, 8:72, 3], "display alpha")
    assert_bit_exact(union.image[0], data[..., :3], "union image")
    assert_bit_exact(union.alpha[0], data[..., 3], "union alpha")
    assert union.metadata["window"] == {"mode": "data+display", "x": -8, "y": -8, "width": 80, "height": 64}
    assert union.metadata["display_window"] == {"x": 0, "y": 0, "width": 64, "height": 48}


def test_e3_multipart_0001_views_are_registered():
    path = REPO_ROOT / MULTIPART_0001
    layers = _load(path).layers
    for key, part, (y, x) in (("rgba_left", 4, (245, 688)), ("rgba_right", 0, (245, 654))):
        assert layers[key].shape == (1, 1556, 2048, 4)
        assert_bit_exact(layers[key][0, y, x], read_exr(path, part)[0][0, 0], key)


def test_e4_uint_ids_are_exact_int64(tmp_path):
    ids = _load(mixed_types_exr(tmp_path)).layers["objectId"]
    assert ids.dtype == torch.int64
    np.testing.assert_array_equal(ids[0].numpy(), object_ids().astype(np.int64))
    assert {7, 16777217, 4294967295} <= set(ids.unique().tolist())


def test_e6_cornell_box_is_detected_from_metadata():
    loaded = _load(REPO_ROOT / CORNELL)
    assert "uCryptoWildcard_layer_group" in loaded.cryptomatte
    assert not [key for key in loaded.layers if key.startswith("uCryptoWildcard")]
    assert len(loaded.metadata["cryptomatte"]["uCryptoWildcard"]["manifest"]) == 7


def test_e11_image_comes_from_the_first_part_with_rgb(tmp_path):
    path = multipart_nobeautyfirst_exr(tmp_path)
    beauty, loaded = read_exr(path, 1)[0], _load(path)
    assert_bit_exact(loaded.image[0], beauty[..., :3], "image")
    assert_bit_exact(loaded.alpha[0], beauty[..., 3], "alpha")
    assert loaded.metadata["image_source"]["part"] == 1


# ---------------------------------------------------------------- image source


def _parts_exr(tmp_path, *parts):
    """Float parts (name, channels); channel k of part p holds 100 * p + 10 * k + ramp."""
    exr_parts = [
        ExrPart(pattern_values(len(channels)) + 100 * p, channels, "float", name=name)
        for p, (name, channels) in enumerate(parts)
    ]
    return write_exr(tmp_path / "parts.exr", *exr_parts)


ZERO = object()


@pytest.mark.parametrize(
    ("parts", "source", "image"),
    [
        ([("uv", ("uv.u",)), ("lum", ("Y", "A")), ("c", RGBA)], (2, RGB, "rgb"), RGB),
        ([("uv", ("uv.u",)), ("lum", ("Y", "A")), ("d", ("Z",))], (1, ("Y",), "luminance"), ("Y", "Y", "Y")),
        ([("d", ("Z",)), ("layer", ("c.R", "c.G", "c.B"))], (0, ("Z",), "first_layer"), ("Z", "Z", "Z")),
        ([(None, ("uv.u", "uv.v"))], (0, ("uv.u", "uv.v"), "first_layer"), ("uv.u", "uv.v", ZERO)),
        (
            [(None, ("N.X", "N.Y", "N.Z", "N.W"))],
            (0, ("N.X", "N.Y", "N.Z"), "first_layer"),
            ("N.X", "N.Y", "N.Z"),
        ),
    ],
    ids=["rgb-beats-luminance", "luminance", "one-channel", "two-channels", "four-channels"],
)
def test_image_source_rules(tmp_path, parts, source, image):
    path = _parts_exr(tmp_path, *parts)
    loaded, reference = _load(path), _reference(path)
    part, channels, rule = source
    assert loaded.metadata["image_source"] == _image_source(part, channels, rule)
    zeros = np.zeros((48, 64), np.float32)
    expected = np.stack([zeros if channel is ZERO else reference[part, channel] for channel in image], -1)
    assert_bit_exact(loaded.image[0], expected, "image")
    assert_bit_exact(loaded.alpha[0], reference.get((part, "A"), np.ones_like(zeros)), "alpha")


@pytest.mark.parametrize("mode", MODES)
def test_alpha_without_a_channel_is_the_data_window(tmp_path, mode):
    """Decision D8: 1 inside the source part's data window, 0 outside it, whatever the pixels hold."""
    data_window = (40, -3, 32, 24)
    part = ExrPart(np.zeros((24, 32, 3)), RGB, origin=data_window[:2], display_window=(0, 0, 64, 48))
    path = write_exr(tmp_path / "rgb.exr", part)
    expected = _in_frame(np.ones((24, 32), np.float32), data_window, _frame(read_exr_header(path), mode))
    assert 0 < expected.sum() < expected.size
    assert_bit_exact(_load(path, window=mode).alpha[0], expected, "alpha")


def test_cryptomatte_without_preview_gives_its_first_level_as_image(tmp_path):
    """As in 0.4.2 (decision D5): a file holding only rank channels still gives an image."""
    values = special_values("float")
    path = write_exr(tmp_path / "ranks.exr", ExrPart(values, [f"CryptoObject00.{c}" for c in RGBA], "float"))
    loaded = _load(path, normalize=True)
    assert loaded.layers == {}
    assert_bit_exact(loaded.cryptomatte["CryptoObject00"][0], values, "CryptoObject00")
    assert_bit_exact(loaded.image[0], values[..., :3], "image")
    assert loaded.metadata["image_source"]["channels"] == [f"CryptoObject00.{c}" for c in RGB]


def test_image_source_records_each_channels_part(tmp_path):
    """A cryptomatte preview can be split over parts. ``part`` holds the file's first channel and gives alpha."""
    attributes = {"cryptomatte/abc/name": "Id"}
    path = write_exr(
        tmp_path / "split.exr",
        ExrPart(pattern_values(1), ("Id.G",), "float", name="a", attributes=attributes),
        ExrPart(pattern_values(2) + 100, ("Id.R", "Id.B"), "float", name="b"),
    )
    loaded, reference = _load(path), _reference(path)
    assert loaded.metadata["image_source"] == {
        "part": 0,
        "channels": ["Id.R", "Id.G", "Id.B"],
        "channel_parts": [1, 0, 1],
        "rule": "first_layer",
    }
    expected = np.stack([reference[1, "Id.R"], reference[0, "Id.G"], reference[1, "Id.B"]], -1)
    assert_bit_exact(loaded.image[0], expected, "image")


# ---------------------------------------------------------------- integers


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


def test_integer_image_warns_only_above_2_to_the_24(tmp_path, caplog):
    ids = np.full((4, 5, 4), 2**24)
    loaded = _load(write_exr(tmp_path / "exact.exr", ExrPart(ids, RGBA, "uint")), normalize=True)
    assert loaded.layers["rgba"].dtype == torch.int64
    assert loaded.image.unique().tolist() == loaded.alpha.unique().tolist() == [2**24]
    assert not _warnings(caplog)
    image = _load(uint32_only_exr(tmp_path)).image
    assert_bit_exact(image[0, ..., 1], object_ids().astype(np.float32), "id as float32")
    assert image[0, 5, 20, 0] == 7.0
    assert any("2^24" in message for message in _warnings(caplog))


def test_layer_mixing_uint_and_float_is_exact_float64(tmp_path):
    values = np.zeros((4, 5, 2))
    values[..., 0], values[..., 1] = 0.1, 4294967295
    values[0, 0] = -2.5, 16777217
    path = write_exr(tmp_path / "mixed.exr", ExrPart(values, ("m.depth", "m.id"), ("float", "uint")))
    loaded = _load(path)
    assert loaded.metadata["layer_info"]["m"]["dtype"] == "float64"
    _assert_same(loaded.layers["m"][0], np.dstack([values[..., 0].astype(np.float32), values[..., 1]]), "m")


# ---------------------------------------------------------------- cryptomatte metadata


def test_cryptomatte_metadata(tmp_path):
    truth = crypto_object_truth()
    found = _load(crypto_object_exr(tmp_path)).metadata["cryptomatte"]
    assert found == {
        "CryptoObject": {
            "key": "3ae39a5",
            "part": 0,
            "hash": "MurmurHash3_32",
            "conversion": "uint32_to_float32",
            "levels": [0, 1, 2],
            "rank_channels": [f"CryptoObject{level:02d}.{c}" for level in range(3) for c in RGBA],
            "preview_channels": [f"CryptoObject.{c}" for c in RGB],
            "manifest": {name: f"{value:08x}" for name, value in zip(truth.names, truth.hashes)},
            "manif_file": None,
            "manifest_error": None,
        }
    }


def test_cryptomatte_spanning_parts_with_a_gap_and_a_sidecar_manifest(tmp_path):
    """Amendment 13: ``part`` holds the first rank channel. A channel the file lacks is 0, in its place."""
    (tmp_path / "ids.json").write_text('{"cube": "3f800000"}')
    attributes = {"cryptomatte/abc/name": "Id", "cryptomatte/abc/manif_file": "ids.json"}
    path = write_exr(
        tmp_path / "span.exr",
        ExrPart(beauty_values(), RGBA, "float", name="beauty", attributes=attributes),
        ExrPart(pattern_values(3) + 100, [f"Id.{c}" for c in RGB], "float", name="preview"),
        ExrPart(pattern_values(4) + 200, [f"Id01.{c}" for c in RGBA], "float", name="late"),
        ExrPart(pattern_values(3) + 300, ("Id00.R", "Id00.B", "Id00.A"), "float", name="early"),
    )
    loaded, reference = _load(path), _reference(path)
    found = loaded.metadata["cryptomatte"]["Id"]
    assert (found["part"], found["levels"], found["manifest"]) == (3, [0, 1], {"cube": "3f800000"})
    level_0 = ["Id00.R", None, "Id00.B", "Id00.A"]
    assert found["rank_channels"] == level_0 + [f"Id01.{c}" for c in RGBA]
    zeros = np.zeros((48, 64), np.float32)
    expected = [zeros if c is None else reference[3, c] for c in level_0] + [reference[2, f"Id01.{c}"] for c in RGBA]
    assert list(loaded.cryptomatte) == ["Id", "Id00", "Id01", "Id_layer_group"]
    assert_bit_exact(loaded.cryptomatte["Id_layer_group"][0], np.stack(expected, -1), "group")
    assert_bit_exact(loaded.cryptomatte["Id00"][0], np.stack(expected[:4], -1), "Id00")
    assert list(loaded.layers) == ["beauty"]


@pytest.mark.parametrize(
    ("ids", "coverage"), [("half", "half"), ("half", "float"), ("float", "half"), ("float", "float")]
)
def test_half_float_rank_ids_are_warned_about_and_loaded_as_stored(tmp_path, caplog, ids, coverage):
    """T41: the specification requires rank ID channels in 32-bit float; a half-float ID has already lost bits, so
    its mattes can be wrong. The loader says so, naming the file and the type, and changes nothing."""
    channels = [f"Id{level:02d}.{c}" for level in range(2) for c in RGBA]
    types = [ids, coverage] * 4
    path = write_exr(tmp_path / "ids.exr", ExrPart(pattern_values(8), channels, types, attributes=CRYPTO_ID))
    with caplog.at_level(logging.WARNING):
        loaded = _load(path)
    reference = _reference(path)
    assert_bit_exact(loaded.cryptomatte["Id_layer_group"][0], np.stack([reference[0, c] for c in channels], -1), "Id")
    warned = [message for message in _warnings(caplog) if "half float" in message]
    if ids == "half":
        (message,) = warned
        assert str(path) in message and "'Id'" in message and "32-bit float" in message
        assert "(Id00.R, Id00.B, Id01.R, Id01.B)" in message
    else:
        assert not warned


def test_cryptomatte_types_that_need_the_same_key_raise(tmp_path):
    attributes = {"cryptomatte/a/name": "Id", "cryptomatte/b/name": "Id_layer_group"}
    channels = ("Id00.R", "Id00.G", "Id_layer_group.R", "Id_layer_group.G", "Id_layer_group.B")
    path = write_exr(tmp_path / "clash.exr", ExrPart(pattern_values(5), channels, "float", attributes=attributes))
    with pytest.raises(ValueError, match="'Id' and 'Id_layer_group' both need the output key 'Id_layer_group'"):
        _load(path)


def test_uint_cryptomatte_channels_stay_exact_in_the_layers(tmp_path, caplog):
    """float32 would round them, so they are int64 layers, and the cryptomatte reads them as missing."""
    ids = object_ids()[..., None]
    path = write_exr(
        tmp_path / "uint_ids.exr",
        ExrPart(ids, ("Id00.R",), "uint", name="ids", attributes={"cryptomatte/abc/name": "Id"}),
        ExrPart(pattern_values(1), ("Id00.G",), "float", name="coverage"),
    )
    loaded = _load(path)
    np.testing.assert_array_equal(loaded.layers["ids"][0].numpy(), ids[..., 0].astype(np.int64))
    assert_bit_exact(loaded.cryptomatte["Id00"][0, ..., 1], pattern_values(1)[..., 0], "coverage")
    assert not loaded.cryptomatte["Id00"][..., 0].any()
    assert any("stored as uint" in message and "Id00.R" in message for message in _warnings(caplog))


# ---------------------------------------------------------------- normalize


def _min_max(values):
    return (values - values.min()) / (values.max() - values.min())


@pytest.mark.parametrize("mode", MODES)
def test_normalize_uses_the_whole_data_window_and_leaves_the_rest_0(tmp_path, mode):
    for name, origin in (("inside", (10, 5)), ("overscan", (-8, -6))):
        size = (24, 32) if name == "inside" else (60, 80)
        values = pattern_values(4, *size) - 5
        values[0, 0, :3] = -100  # outside the display window in the overscan file
        values[..., 3] = np.linspace(-0.5, 1.5, values[..., 3].size, dtype=np.float32).reshape(size)
        part = ExrPart(values, RGBA, "float", origin=origin, display_window=(0, 0, 64, 48))
        path = write_exr(tmp_path / f"{name}.exr", part)
        loaded = _load(path, normalize=True, window=mode)
        expected = np.dstack([_min_max(values[..., :3]), values[..., 3].clip(0, 1)])
        expected = _in_frame(expected, (*origin, *size[::-1]), _frame(read_exr_header(path), mode))
        assert_bit_exact(loaded.image[0], expected[..., :3], f"{name} image")
        assert_bit_exact(loaded.alpha[0], expected[..., 3], f"{name} alpha")
        assert_bit_exact(loaded.layers["rgba"][0], expected, f"{name} rgba")


def test_normalize_leaves_cryptomattes_and_integers_alone(tmp_path):
    crypto = crypto_object_exr(tmp_path)
    stored, normalized = _load(crypto), _load(crypto, normalize=True)
    assert stored.cryptomatte.keys() == normalized.cryptomatte.keys()
    for key, tensor in stored.cryptomatte.items():
        assert_bit_exact(normalized.cryptomatte[key], tensor, key)
    bunny = REPO_ROOT / BUNNY  # its image is the cryptomatte preview
    assert_bit_exact(_load(bunny, normalize=True).image, _load(bunny).image, "bunny image")
    mixed = _load(mixed_types_exr(tmp_path), normalize=True).layers
    np.testing.assert_array_equal(mixed["objectId"][0].numpy(), object_ids().astype(np.int64))
    assert (mixed["Z"].min(), mixed["Z"].max()) == (0, 1)


def test_normalize_does_not_allocate_the_space_between_the_windows(tmp_path):
    """A data window far from the display window: their union would be 596 GiB."""
    part = ExrPart(pattern_values(4, 6, 7), RGBA, "float", origin=(400000, 400000), display_window=(0, 0, 64, 48))
    loaded = _load(write_exr(tmp_path / "far.exr", part), normalize=True)
    assert loaded.image.shape == (1, 48, 64, 3)
    assert not loaded.image.any()
    assert not loaded.alpha.any()


def _max_abs(values):
    return values / np.abs(values).max()


def _clamp(values):
    return values.clip(0, 1)


def _dotted(layer, *shorts):
    return tuple(f"{layer}.{short}" for short in shorts)


# (part name, channels) per part; _normalize_layout gives the values.
NORMALIZE_LAYOUTS = {
    "part 0 groups": (
        ("main", (*RGBA, *_dotted("N", *"XYZ"), *_dotted("motion", *"xyzw"))),
        ("geo", (*_dotted("N", *"XYZW"), *_dotted("P", *"XYZ"))),
    ),
    "part names": (
        ("normals", _dotted("N", *"XYZW")),
        ("P", _dotted("P", *"XYZ")),
        ("rgbz", ("R", "G", "B", "Z")),
        ("five", _dotted("five", "one", "six", "ten", "two", "zip")),
    ),
    "part 0 named as its group": (("N", _dotted("N", *"XYZW")), ("uv", _dotted("uv", *"uv"))),
    "single part": (
        (
            None,
            (
                *_dotted("N", *"XYZ"),
                *_dotted("c", *"RGBAZ"),
                *_dotted("uv", *"uv"),
                *_dotted("data", "one", "six", "ten", "two"),
            ),
        ),
    ),
    "unnamed part": ((None, _dotted("data", "one", "six", "ten", "two")),),
    "dropped by 0.4.2": (
        ("first", ("R", "G", "B")),
        ("later", (*_dotted("N", *"XYZ"), *_dotted("data", "one", "six", "ten", "two"))),
        ("lum", _dotted("lum", "Y", "A")),
        ("depths", ("Z", "ZBack")),
        ("mixed", (*_dotted("c", *"RGB"), *_dotted("mask", "alpha", "one", "six", "two"))),
        ("mattes", _dotted("m", "A", "alpha")),
    ),
    # Unprefixed channels of part 0: 0.4.2 also gave each one but R, G, B and A a layer of its own.
    "part 0 RGBZ": (("main", ("R", "G", "B", "Z")), ("uv", ("u", "v"))),
    "part 0 RGBAZ": (("main", (*RGBA, "Z")), ("uv", ("u", "v"))),
    "part 0 Z id": (("main", ("Z", "id")), ("uv", ("u", "v"))),
    "part 0 Z ZBack": (("main", ("Z", "ZBack")), ("uv", ("u", "v"))),
    "part 0 Z ZBack id": (("main", ("Z", "ZBack", "id")), ("uv", ("u", "v"))),
    "part 0 xyz id": (("main", (*"xyz", "id")), ("uv", ("u", "v"))),
    "part 0 red green blue alpha": (("main", ("red", "green", "blue", "alpha")), ("uv", ("u", "v"))),
    "part 0 alpha id": (("main", ("alpha", "id")), ("uv", ("u", "v"))),
    # Two prefixed channels in part 0: 0.4.2 had no layer of the part's name, only the group's.
    "part 0 depth.Z Zback": (("dpt", _dotted("depth", "Z", "Zback")), ("uv", ("u", "v"))),
    "part 0 lum.Y A": (("lum2", _dotted("lum", *"YA")), ("uv", ("u", "v"))),
    "one channel": (
        ("main", ("id", "mask")),
        ("matte", ("A",)),
        ("c", (*_dotted("c", *"RGB"), "mask")),
        ("d", (*_dotted("d", *"RGB"), "A")),
    ),
    "single part XYZA": (("main", (*"XYZ", "A", "m.A")),),
    "single part alpha": (("main", (*"XYZ", "alpha")),),
    # Blender's vector pass is two motion pairs: the 4th channel is data like the others.
    "Blender vector": (("VL.Combined", _dotted("VL.Combined", *RGBA)), ("VL.Vector", _dotted("VL.Vector", *"XYZW"))),
    "later motion": (("rgba", RGBA), ("motion", _dotted("motion", *"xyzw"))),
    "single part vector": (("Vector", _dotted("Vector", *"XYZW")),),
    "later RGB depth": (("rgba", RGBA), ("fg", ("R", "G", "B", "depth"))),
    "named RGA": (("main", ("R", "G", "A")),),
    "unnamed RGA": ((None, ("R", "G", "A")),),
}

# (layout, layer, channels, what normalize does to them, 0.4.2's key for them, sha256 of the values 0.4.2 gave).
# The digests are from running the 0.4.2 release (f456539) on these files; None where 0.4.2 had no such layer,
# or had it only under a wrong name: it clamped a part's 4th channel as <part>_alpha, whatever the channel was.
NORMALIZED = [
    ("part 0 groups", "main", "RGB", _min_max, "main", "afa719c73d656aba"),
    ("part 0 groups", "main", "A", _clamp, "main_alpha", "8691132eeaea978f"),
    ("part 0 groups", "main.N", "XYZ", _max_abs, "N", "e19e66acc906ea00"),
    ("part 0 groups", "main.motion", "xyz", _max_abs, "motion", "b4954bcf4eb62edd"),
    ("part 0 groups", "main.motion", "w", _min_max, None, None),
    ("part 0 groups", "geo.N", "XYZ", _min_max, "geo", "c70d192b81562038"),
    ("part 0 groups", "geo.N", "W", _min_max, None, None),
    ("part 0 groups", "geo.P", "XYZ", _min_max, None, None),
    ("part names", "normals", "XYZ", _min_max, "normals", "afa719c73d656aba"),
    ("part names", "normals", "W", _min_max, None, None),
    ("part names", "P", "XYZ", _min_max, "P", "c70d192b81562038"),
    ("part names", "rgbz", "RGB", _min_max, "rgbz", "fbb782b4cd75d121"),
    ("part names", "rgbz", "Z", _min_max, None, None),
    ("part names", "five", ("one", "six", "ten"), _min_max, "five", "4d93467c794594a9"),
    ("part names", "five", ("two",), _min_max, None, None),
    ("part names", "five", ("zip",), _min_max, None, None),
    ("part 0 named as its group", "N", "XYZ", _max_abs, "N", "7d14103aec7dee8b"),
    ("part 0 named as its group", "N", "W", _min_max, None, None),
    ("part 0 named as its group", "uv", "uv", _min_max, None, None),
    ("single part", "N", "XYZ", _max_abs, "N", "7d14103aec7dee8b"),
    ("single part", "c", "RGB", _min_max, "c", "d9022f991418b09b"),
    ("single part", "c", "A", _clamp, "c_alpha", "8ec9090d445f9958"),
    ("single part", "c", "Z", _min_max, None, None),
    ("single part", "uv", "uv", _min_max, "uv", "e895e0f7abb17727"),
    ("single part", "data", ("one", "six", "ten"), _min_max, "data", "3b5bddd52d6ba4af"),
    ("single part", "data", ("two",), _min_max, None, None),
    ("unnamed part", "data", ("one", "six", "ten"), _min_max, "data", "afa719c73d656aba"),
    ("unnamed part", "data", ("two",), _min_max, None, None),
    ("dropped by 0.4.2", "later.data", ("one", "six", "ten"), _min_max, None, None),
    ("dropped by 0.4.2", "later.data", ("two",), _min_max, None, None),
    ("dropped by 0.4.2", "lum", "Y", _min_max, None, None),
    ("dropped by 0.4.2", "lum", "A", _clamp, None, None),
    ("dropped by 0.4.2", "depths", "Z", _min_max, None, None),
    ("dropped by 0.4.2", "depths", ("ZBack",), _min_max, None, None),
    ("dropped by 0.4.2", "mixed.mask", ("one", "six", "two"), _min_max, None, None),
    ("dropped by 0.4.2", "mixed.mask", ("alpha",), _clamp, None, None),
    ("dropped by 0.4.2", "mattes", "A", _clamp, None, None),
    ("dropped by 0.4.2", "mattes", ("alpha",), _clamp, None, None),
    ("part 0 RGBZ", "main", "RGB", _min_max, "main", "afa719c73d656aba"),
    ("part 0 RGBZ", "main", "Z", _min_max, "Z", "52f56da976a45b78"),
    ("part 0 RGBAZ", "main", "RGB", _min_max, "main", "afa719c73d656aba"),
    ("part 0 RGBAZ", "main", "A", _clamp, "main_alpha", "8691132eeaea978f"),
    ("part 0 RGBAZ", "main", "Z", _min_max, "Z", "11987b1002b76c4b"),
    ("part 0 Z id", "main", "Z", _min_max, "Z", "744b58abce8811ab"),
    ("part 0 Z id", "main", ("id",), _min_max, "id", "3556133266656120"),
    ("part 0 Z ZBack", "main", "Z", _min_max, "Z", "744b58abce8811ab"),
    ("part 0 Z ZBack", "main", ("ZBack",), _min_max, "ZBack", "3556133266656120"),
    ("part 0 Z ZBack id", "main", "Z", _min_max, "Z", "744b58abce8811ab"),
    ("part 0 Z ZBack id", "main", ("ZBack",), _min_max, "ZBack", "3556133266656120"),
    ("part 0 Z ZBack id", "main", ("id",), _min_max, "id", "f7f8e2fc8bfafb44"),
    ("part 0 xyz id", "main", "xyz", _min_max, "main", "afa719c73d656aba"),
    ("part 0 xyz id", "main", ("id",), _min_max, "id", "52f56da976a45b78"),
    ("part 0 red green blue alpha", "main", ("red", "green", "blue"), _min_max, "main", "afa719c73d656aba"),
    ("part 0 red green blue alpha", "main", ("alpha",), _clamp, "main_alpha", "8691132eeaea978f"),
    ("part 0 alpha id", "main", ("alpha",), _min_max, "alpha", "744b58abce8811ab"),
    ("part 0 alpha id", "main", ("id",), _min_max, "id", "3556133266656120"),
    ("part 0 depth.Z Zback", "dpt", "Z", _min_max, "depth", "744b58abce8811ab"),
    ("part 0 depth.Z Zback", "dpt", ("Zback",), _min_max, None, None),
    ("part 0 lum.Y A", "lum2", "YA", _min_max, "lum", "5bb840c6b08b8ef1"),
    ("named RGA", "rgba", "RGA", _min_max, "main", "afa719c73d656aba"),
    ("unnamed RGA", "rgba", "RG", _min_max, None, None),
    ("unnamed RGA", "rgba", "A", _clamp, None, None),
    ("one channel", "main", ("id",), _min_max, "id", "744b58abce8811ab"),
    ("one channel", "main", ("mask",), _min_max, "mask", "3556133266656120"),
    ("one channel", "matte", "A", _min_max, "matte", "11987b1002b76c4b"),
    ("one channel", "c", ("mask",), _min_max, None, None),
    ("one channel", "d", "A", _clamp, None, None),
    ("single part XYZA", "Z", "Z", _min_max, "Z", "f7f8e2fc8bfafb44"),
    ("single part XYZA", "rgba", "A", _clamp, "main_alpha", "8691132eeaea978f"),
    ("single part XYZA", "m", "A", _min_max, "m", "11987b1002b76c4b"),
    ("single part alpha", "alpha", ("alpha",), _min_max, "alpha", "52f56da976a45b78"),
    ("Blender vector", "VL.Combined", "RGB", _min_max, "VL.Combined", "afa719c73d656aba"),
    ("Blender vector", "VL.Combined", "A", _clamp, "VL.Combined_alpha", "8691132eeaea978f"),
    ("Blender vector", "VL.Vector", "XYZ", _min_max, "VL.Vector", "c70d192b81562038"),
    ("Blender vector", "VL.Vector", "W", _min_max, None, None),
    ("later motion", "rgba", "A", _clamp, "rgba_alpha", "8691132eeaea978f"),
    ("later motion", "motion", "xyz", _min_max, "motion", "c70d192b81562038"),
    ("later motion", "motion", "w", _min_max, None, None),
    ("single part vector", "Vector", "XYZ", _max_abs, "Vector", "7d14103aec7dee8b"),
    ("single part vector", "Vector", "W", _min_max, None, None),
    ("later RGB depth", "rgba", "A", _clamp, "rgba_alpha", "8691132eeaea978f"),
    ("later RGB depth", "fg", "RGB", _min_max, "fg", "c70d192b81562038"),
    ("later RGB depth", "fg", ("depth",), _min_max, None, None),
]


def _normalize_layout(directory, layout, above=None):
    """Every channel has its own range. Each reaches below 0 and into 0-1, or with ``above`` is all over that."""
    ramp = pattern_values(1)[..., 0]
    parts = []
    for index, (name, channels) in enumerate(NORMALIZE_LAYOUTS[layout]):
        planes = [(ramp * (k + index + 2) - 0.5) * (-1) ** k for k in range(len(channels))]
        if above is not None:
            planes = [plane - plane.min() + above for plane in planes]
        parts.append(ExrPart(np.stack(planes, -1).astype(np.float32), channels, "float", name=name))
    return write_exr(directory / "layout.exr", *parts)


@pytest.mark.parametrize(
    ("layout", "key", "channels", "scale", "old_key", "digest"),
    NORMALIZED,
    ids=[f"{layout}-{key}.{''.join(channels)}" for layout, key, channels, *_ in NORMALIZED],
)
def test_normalize_gives_each_layer_what_0_4_2_gave(tmp_path, layout, key, channels, scale, old_key, digest):
    path = _normalize_layout(tmp_path, layout)
    loaded, reference = _load(path, normalize=True), _reference(path)
    info = loaded.metadata["layer_info"][key]
    indices = [info["short_names"].index(channel) for channel in channels]
    actual = np.stack([_channel(loaded.layers[key], index).numpy() for index in indices], -1)
    stored = np.stack([reference[info["part"], info["channels"][index]] for index in indices], -1)
    assert_bit_exact(actual, scale(stored), f"{key} {channels}")
    if digest:
        assert hashlib.sha256(actual.tobytes()).hexdigest().startswith(digest), f"0.4.2's {old_key}"


@pytest.mark.parametrize("layout", NORMALIZE_LAYOUTS)
def test_normalize_flattens_only_what_the_table_clamps(tmp_path, layout):
    """Depth and motion of 5 and up must not become 1 everywhere; only alpha may."""
    loaded = _load(_normalize_layout(tmp_path, layout, above=5), normalize=True)
    flat = {
        (key, short)
        for key, info in loaded.metadata["layer_info"].items()
        for index, short in enumerate(info["short_names"])
        if len(_channel(loaded.layers[key], index).unique()) == 1
    }
    assert {short for _, short in flat} <= {"A", "a", "alpha"}
    rows = [row for row in NORMALIZED if row[0] == layout]
    assert flat == {(key, short) for _, key, shorts, scale, *_ in rows if scale is _clamp for short in shorts}


# ---------------------------------------------------------------- what the sequence loader uses


def test_load_exr_takes_an_explicit_window(tmp_path):
    """For a sequence's common frame; ``normalize`` must place into the same one."""
    load_exr, Window = import_pack("utils.exr_utils").load_exr, import_pack("utils.exr_read").Window
    path = dw_offset_exr(tmp_path)
    data = read_exr(path)[0]
    frame = (-4, 2, 90, 50)
    loaded = load_exr(path, window=Window(*frame))
    assert_bit_exact(loaded.layers["rgba"][0], _in_frame(data, (10, 5, 32, 24), frame), "rgba")
    assert loaded.metadata["window"] == {"mode": None, "x": -4, "y": 2, "width": 90, "height": 50}
    normalized = load_exr(path, normalize=True, window=Window(*frame))
    assert_bit_exact(normalized.alpha[0], _in_frame(data[..., 3].clip(0, 1), (10, 5, 32, 24), frame), "alpha")


def test_sequence_loader_still_loads_the_repo_sequence():
    """Its data windows differ between frames, which crashed before (E9); T32 tests the rest."""
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    pattern = str(REPO_ROOT / "img" / "sequence" / "multipart.####.exr")
    image, alpha, _, layers, *_ = node_outputs(LoadExrSequence().load_sequence(pattern, 1, 2, 1))
    assert (image.shape, alpha.shape) == ((2, 1556, 2048, 3), (2, 1556, 2048))
    second = _load(REPO_ROOT / "img" / "sequence" / "multipart.0002.exr")
    assert_bit_exact(image[1:], second.image, "frame 2")
    assert_bit_exact(layers["forward_left"][1:], second.layers["forward_left"], "frame 2 forward_left")
