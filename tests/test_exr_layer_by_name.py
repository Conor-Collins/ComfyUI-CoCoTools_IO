"""The LoadExrLayerByName node (T31): the named layer or channel exactly, or an error.

The T23 design, §1 "LoadExrLayerByName" and Amendment 10 (the ``metadata``
input). The loader that gives ``layers`` and ``metadata`` in this shape is T30,
so ``_loaded`` builds both from a file with the pack's ``exr_read`` and
``group_channels``; the pixels are compared with a plain OpenImageIO read. The
0.4.2 values are those its loader stored: the file's own A and Z planes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from harness import (
    assert_bit_exact,
    import_pack,
    layers_dotted_exr,
    mixed_types_exr,
    multipart_exr,
    read_exr,
    special_values,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE = "modules.load_exr_layer_by_name"
HEIGHT, WIDTH = 3, 5
NO_IMAGE = torch.zeros(1, 1, 1, 3)
NO_MASK = torch.zeros(1, 1, 1)


def _select(layers, name, *args, **kwargs):
    return import_pack(MODULE).LoadExrLayerByName().process_layer(layers, name, *args, **kwargs)


def _layer(channels, batch=1, dtype=torch.float32):
    """A layer as the loader gives it: [B,H,W] for 1 channel, else [B,H,W,C]. Every value is distinct."""
    values = torch.arange(batch * HEIGHT * WIDTH * channels, dtype=dtype).reshape(batch, HEIGHT, WIDTH, channels)
    return values[..., 0] if channels == 1 else values


def _metadata(channels_by_key, **extra):
    """The loader's metadata JSON (T23 §1) for ``{key: full channel names}``."""
    layer_info = {
        key: {
            "part": 0,
            "channels": list(channels),
            "short_names": [channel.rpartition(".")[2] for channel in channels],
            "dtype": "float32",
        }
        for key, channels in channels_by_key.items()
    }
    return json.dumps({"is_multipart": False, "layer_info": layer_info, **extra})


def _loaded(path):
    """``(layers, metadata, {key: LayerChannels})`` of a file, as T23 §1 says ``LoadExr`` gives them."""
    placed = import_pack("utils.exr_read").read_placed(path)
    grouped = import_pack("utils.exr_layers").group_channels([(p.name, p.channel_names) for p in placed.parts])
    layers = {}
    for key, (part, channels) in grouped.items():
        planes = [torch.from_numpy(placed.planes[(part, channel)].copy()) for channel in channels]
        dtypes = {plane.dtype for plane in planes}
        dtype = dtypes.pop() if len(dtypes) == 1 else torch.float64
        stacked = torch.stack([plane.to(dtype) for plane in planes], -1)[None]
        layers[key] = stacked[..., 0] if len(channels) == 1 else stacked
    return layers, _metadata({key: layer.channels for key, layer in grouped.items()}), grouped


def _oiio_plane(path, part, channel):
    """One channel as OpenImageIO reads it, [1, H, W], over its data window."""
    pixels, names = read_exr(path, part)
    return pixels[None, ..., names.index(channel)]


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


# ---------------------------------------------------------------- node interface


def test_inputs_and_outputs_are_those_of_0_4_2_plus_metadata_last():
    node = import_pack(MODULE).LoadExrLayerByName
    inputs = node.INPUT_TYPES()

    assert list(inputs) == ["required", "optional"]
    assert list(inputs["required"]) == ["layers", "layer_name"]
    assert list(inputs["optional"]) == ["conversion", "metadata"]
    assert inputs["required"]["layers"] == ("LAYERS",)
    assert (inputs["required"]["layer_name"][0], inputs["required"]["layer_name"][1]["default"]) == ("STRING", "none")
    assert inputs["optional"]["conversion"] == (["Auto", "To RGB", "To Mask"], {"default": "Auto"})
    # forceInput: a socket and no widget, so a saved workflow's widgets_values still line up.
    metadata_type, metadata_options = inputs["optional"]["metadata"]
    assert (metadata_type, metadata_options["forceInput"]) == ("STRING", True)
    assert (node.RETURN_TYPES, node.RETURN_NAMES, node.FUNCTION) == (
        ("IMAGE", "MASK"),
        ("image", "mask"),
        "process_layer",
    )


# ---------------------------------------------------------------- the C -> output table


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5, 8])
def test_output_table(channels, batch):
    """T23 §1: what each channel count gives under each conversion; the batch size is kept."""
    layer = _layer(channels, batch) - 7.5  # negative values and values above 1 pass through
    planes = layer[..., None] if channels == 1 else layer
    if channels == 1:
        image, mask = torch.cat([planes] * 3, 3), layer
    elif channels == 2:
        image, mask = torch.cat([planes, torch.zeros(batch, HEIGHT, WIDTH, 1)], 3), NO_MASK
    else:
        image, mask = planes[..., :3], NO_MASK if channels == 3 else planes[..., 3]
    mean = layer if channels == 1 else planes[..., :3].clone().mean(3)

    for conversion, expected in {
        "Auto": (image, mask),
        "To RGB": (image, NO_MASK),
        "To Mask": (NO_IMAGE, mean),
    }.items():
        actual = _select({"other": _layer(3), "x": layer}, "x", conversion)
        assert_bit_exact(actual[0], expected[0], f"{conversion} image")
        assert_bit_exact(actual[1], expected[1], f"{conversion} mask")
        assert actual[0].is_contiguous() and actual[1].is_contiguous()
    assert_bit_exact(_select({"x": layer}, "x")[0], image, "Auto is the default")


def test_the_layer_name_does_not_change_what_a_layer_gives():
    """0.4.2 treated names holding "alpha", "depth" or "z" specially; the table goes by channel count only."""
    for name in ("my_alpha", "depth", "z", "x"):
        image, mask = _select({name: _layer(1)}, name, "To Mask")
        assert_bit_exact(image, NO_IMAGE, name)
        assert_bit_exact(mask, _layer(1), name)
        assert_bit_exact(_select({name: _layer(3)}, name)[0], _layer(3), name)


def test_values_pass_through_bit_for_bit():
    """NaN, +-Inf, -0.0, denormals and +-FLT_MAX: never clipped, scaled or cleaned up."""
    special = torch.from_numpy(special_values("float").copy())[None]
    assert special.shape[-1] == 4

    image, mask = _select({"rgba": special}, "rgba")
    assert_bit_exact(image, special[..., :3])
    assert_bit_exact(mask, special[..., 3])

    image, mask = _select({"a": special[..., 3]}, "a")
    assert_bit_exact(mask, special[..., 3])
    assert_bit_exact(image, np.repeat(special[..., 3:].numpy(), 3, 3))


def test_five_or_more_channels_warn_naming_the_unreached_ones(caplog):
    layers = {"left": _layer(6)}
    metadata = _metadata({"left": [f"left.{c}" for c in ("R", "G", "B", "A", "Z", "id")]})

    _select(layers, "left", metadata=metadata)
    (warning,) = _warnings(caplog)
    assert "'left.Z'" in warning and "'left.id'" in warning and "'left.A'" not in warning

    caplog.clear()
    _select({"left": _layer(5)}, "left")
    (warning,) = _warnings(caplog)
    assert "'left' has 5 channels" in warning and "metadata" in warning

    caplog.clear()
    _select(layers, "left.Z", metadata=metadata)
    _select(layers, "left_alpha")
    _select({"rgba": _layer(4)}, "rgba")
    assert _warnings(caplog) == []


def test_the_warning_does_not_recommend_a_name_that_is_itself_a_layer(caplog):
    """``left.Z`` selects the layer ``left.Z``, so it must not be offered for channel Z of ``left``."""
    rgbaz = ["left.R", "left.G", "left.B", "left.A", "left.Z"]

    metadata = _metadata({"left": rgbaz, "left.Z": ["left.Z.V"]})
    _select({"left": _layer(5), "left.Z": _layer(1)}, "left", metadata=metadata)
    (warning,) = _warnings(caplog)
    assert "left.Z" not in warning and "Select" not in warning and "channel Z" in warning

    caplog.clear()
    metadata = _metadata({"left": [*rgbaz, "left.id"], "left.Z": ["left.Z.V"]})
    _select({"left": _layer(6), "left.Z": _layer(1)}, "left", metadata=metadata)
    (warning,) = _warnings(caplog)
    assert "left.Z" not in warning and "'left.id'" in warning and "channel Z" in warning


def test_an_unsupported_tensor_shape_raises():
    """0.4.2 logged an error and gave a black pixel."""
    with pytest.raises(ValueError, match="unsupported shape"):
        _select({"flat": torch.zeros(4, 4), "rgb": _layer(3)}, "flat")


# ---------------------------------------------------------------- integer and mixed layers


def test_uint_layer_keeps_small_ids_and_warns_above_2_to_the_24(tmp_path, caplog):
    """T23 §2 E4: the mask is 7.0 where the ID is 7."""
    path = mixed_types_exr(tmp_path)
    layers, metadata, _ = _loaded(path)
    assert layers["objectId"].dtype == torch.int64
    pixels, names = read_exr(path, 0, "uint")
    ids = pixels[None, ..., names.index("objectId")]

    image, mask = _select(layers, "objectId", metadata=metadata)

    assert (mask[torch.from_numpy(ids == 7)] == 7.0).all() and (ids == 7).any()
    assert_bit_exact(mask, ids.astype(np.float32))
    assert_bit_exact(image, np.repeat(ids[..., None], 3, 3).astype(np.float32))
    (warning,) = _warnings(caplog)
    assert "2^24" in warning and "objectId" in warning


@pytest.mark.parametrize("dtype", [torch.int64, torch.float64])
@pytest.mark.parametrize("value, warns", [(2**24, False), (2**24 + 1, True), (-(2**24) - 1, True), (2**32 - 1, True)])
def test_the_2_to_the_24_warning_is_exact(caplog, dtype, value, warns):
    layer = torch.tensor([7, value], dtype=dtype).reshape(1, 1, 2)

    _, mask = _select({"id": layer}, "id")

    assert_bit_exact(mask, np.array([[[7, value]]], np.float64).astype(np.float32))
    assert ["2^24" in warning for warning in _warnings(caplog)] == [True] * warns


def test_mixed_layer_becomes_float32_and_warns_only_for_the_channels_given(caplog):
    layer = _layer(4, dtype=torch.float64) + 0.1
    layer[0, 0, 0, 3] = 2.0**32 - 1
    layers = {"mix": layer}

    for name, conversion in (("mix", "To RGB"), ("mix", "To Mask")):
        for output in _select(layers, name, conversion):
            assert output.dtype == torch.float32
    assert _warnings(caplog) == []

    image, mask = _select(layers, "mix")
    assert_bit_exact(image, layer[..., :3].float())
    assert_bit_exact(mask, layer[..., 3].float())
    assert len(_warnings(caplog)) == 1


def test_inf_and_nan_alone_do_not_warn_about_2_to_the_24(caplog):
    layer = torch.tensor([7.0, np.inf, -np.inf, np.nan], dtype=torch.float64).reshape(1, 1, 4)

    _, mask = _select({"mix": layer}, "mix")
    assert_bit_exact(mask, layer.float())
    assert _warnings(caplog) == []

    layer[0, 0, 0] = 2**24 + 1
    _select({"mix": layer}, "mix")
    assert len(_warnings(caplog)) == 1


def test_float32_layers_never_warn_about_2_to_the_24(caplog):
    _select({"Z": torch.full((1, 2, 2), 1e30)}, "Z")

    assert _warnings(caplog) == []


# ---------------------------------------------------------------- names, without metadata


@pytest.mark.parametrize("name", ["none", ""])
@pytest.mark.parametrize("layers", [{}, {"rgb": torch.ones(1, 2, 2, 3)}])
def test_none_gives_the_placeholders(layers, name):
    image, mask = _select(layers, name)

    assert_bit_exact(image, NO_IMAGE)
    assert_bit_exact(mask, NO_MASK)


@pytest.mark.parametrize("name", ["beauty", "diff", "spec", "None", " diffuse"])
def test_unknown_name_raises_listing_the_layers(name):
    """T23 §2 E17: no substring or hierarchical match, and no fall back to the first layer."""
    with pytest.raises(ValueError) as raised:
        _select({"diffuse": _layer(3), "specular": _layer(4)}, name)

    assert "'diffuse'" in str(raised.value) and "'specular'" in str(raised.value)


def test_a_name_with_no_layers_raises():
    with pytest.raises(ValueError, match="no layers"):
        _select({}, "beauty")


def test_a_key_matches_ignoring_case_only_when_one_does(caplog):
    caplog.set_level(logging.INFO)
    both = {"ao": _layer(3), "AO": _layer(3) + 1}

    assert_bit_exact(_select({"rgb": _layer(3) + 9, "AO": _layer(3)}, "ao")[0], _layer(3))
    assert "'ao' selects layer 'AO'" in caplog.text
    assert_bit_exact(_select(both, "AO")[0], _layer(3) + 1)
    with pytest.raises(ValueError, match="ambiguous"):
        _select(both, "Ao")


def test_0_4_2_names_give_0_4_2_values_without_metadata(tmp_path):
    """``specular_alpha``, ``beauty_alpha`` and ``Z``: the planes 0.4.2's loader stored under those keys."""
    dotted, multipart = layers_dotted_exr(tmp_path), multipart_exr(tmp_path)

    _, mask = _select(_loaded(dotted)[0], "specular_alpha")
    assert_bit_exact(mask, _oiio_plane(dotted, 0, "specular.A"))
    _, mask = _select(_loaded(multipart)[0], "beauty_alpha")
    assert_bit_exact(mask, _oiio_plane(multipart, 0, "A"))
    depth = _oiio_plane(dotted, 0, "Z")
    for conversion in ("Auto", "To RGB"):
        image, _ = _select(_loaded(dotted)[0], "Z", conversion)
        assert_bit_exact(image, np.repeat(depth[..., None], 3, 3))


def test_uv_gives_a_zero_third_channel(tmp_path):
    """T23 §2 E2: 0.4.2 repeated v."""
    path = layers_dotted_exr(tmp_path)

    image, mask = _select(_loaded(path)[0], "uv")

    assert_bit_exact(image[..., 0], _oiio_plane(path, 0, "uv.u"))
    assert_bit_exact(image[..., 1], _oiio_plane(path, 0, "uv.v"))
    assert (image[..., 2] == 0).all()
    assert_bit_exact(mask, NO_MASK)


@pytest.mark.parametrize("name", ["specular.G", "Specular.g", "N_alpha", "N.X", "Z.Z"])
def test_a_name_that_needs_channel_names_says_to_connect_metadata(name):
    layers = {"specular": _layer(4), "N": _layer(3), "Z": _layer(1)}

    with pytest.raises(ValueError, match="connect the EXR loader's 'metadata' output") as raised:
        _select(layers, name)

    assert "'specular'" in str(raised.value)


def test_a_case_insensitive_key_still_resolves_next_to_a_layer_it_could_be_a_channel_of(caplog):
    """Amendment 10: without metadata keys resolve as before, so 0.4.2's ``left.depth`` still finds ``left.Depth``.

    With metadata a channel spelled exactly so would win (Amendment 2); the log names the layer taken.
    """
    caplog.set_level(logging.INFO)
    layers = {"left": _layer(5), "left.Depth": _layer(1) + 100}

    assert_bit_exact(_select(layers, "left.depth")[1], _layer(1) + 100)
    assert "'left.depth' selects layer 'left.Depth'" in caplog.text

    metadata = _metadata({"left": ["left.R", "left.G", "left.B", "left.A", "left.depth"], "left.Depth": ["Depth.Z"]})
    assert_bit_exact(_select(layers, "left.depth", metadata=metadata)[1], _layer(5)[..., 4])


# ---------------------------------------------------------------- names, with metadata


@pytest.mark.parametrize(
    "source", [multipart_exr, layers_dotted_exr, "img/exr/multipart.0001.exr", "img/exr/singlepart.0001.exr"]
)
def test_every_channel_is_reachable_by_key_dot_channel(tmp_path, source):
    """T23 §2 E1 at the node: each name gives its own plane, whole layers included."""
    path = REPO_ROOT / source if isinstance(source, str) else source(tmp_path)
    layers, metadata, grouped = _loaded(path)
    parts = import_pack("utils.exr_read").read_parts(path)
    place = import_pack("utils.exr_read").place

    reached = 0
    for key, (part, channels) in grouped.items():
        pixels, names = read_exr(path, part)
        for channel in channels:
            name = f"{key}.{channel.rpartition('.')[2]}"
            plane = place(pixels[..., names.index(channel)], parts[part].data_window, parts[part].display_window)[None]
            _, mask = _select(layers, name, metadata=metadata)
            assert_bit_exact(mask, plane, name)
            reached += 1
    assert reached == sum(len(part.channels) for part in parts)


def test_metadata_finds_the_alpha_by_name():
    """The 4th channel is only the fallback: OpenImageIO orders a, x, y, z with the alpha first."""
    layers = {"P": _layer(4), "m": _layer(2)}
    metadata = _metadata({"P": ["P.a", "P.x", "P.y", "P.z"], "m": ["m.v", "m.alpha"]})

    assert_bit_exact(_select(layers, "P_alpha", metadata=metadata)[1], _layer(4)[..., 0])
    assert_bit_exact(_select(layers, "m_alpha", metadata=metadata)[1], _layer(2)[..., 1])


def test_one_channel_converts_like_a_one_channel_layer():
    layers = {"N": _layer(3)}
    metadata = _metadata({"N": ["N.X", "N.Y", "N.Z"]})
    plane = _layer(3)[..., 1]

    image, mask = _select(layers, "N.Y", "Auto", metadata)
    assert_bit_exact(image, torch.stack([plane] * 3, 3))
    assert_bit_exact(mask, plane)
    image, mask = _select(layers, "N.Y", "To RGB", metadata)
    assert_bit_exact(image, torch.stack([plane] * 3, 3))
    assert_bit_exact(mask, NO_MASK)
    image, mask = _select(layers, "N.Y", "To Mask", metadata)
    assert_bit_exact(image, NO_IMAGE)
    assert_bit_exact(mask, plane)


def test_sequence_metadata_works_the_same_way():
    """B frames and metadata with ``sequence_info``. ``layer_info`` covers every key, also one frame 0 lacks."""
    layers = {"rgba": _layer(4, batch=3), "spec": _layer(3, batch=3), "Z": _layer(1, batch=3)}
    channels = {"rgba": ["R", "G", "B", "A"], "spec": ["spec.R", "spec.G", "spec.B"], "Z": ["Z"]}
    sequence_info = {"is_sequence": True, "total_frames": 3, "layers_missing": {"spec": [0]}}
    metadata = _metadata(channels, sequence_info=sequence_info)

    assert_bit_exact(_select(layers, "spec.G", metadata=metadata)[1], layers["spec"][..., 1])
    assert_bit_exact(_select(layers, "rgba_alpha", metadata=metadata)[1], layers["rgba"][..., 3])
    assert_bit_exact(_select(layers, "Z.Z", metadata=metadata)[1], layers["Z"])
    assert_bit_exact(_select(layers, "spec", metadata=metadata)[0], layers["spec"])
    with pytest.raises(ValueError, match="1 channel"):
        _select(layers, "Z", metadata=_metadata({**channels, "rgba": ["R"]}))


GOOD = {"rgb": ["R", "G", "B"], "Z": ["Z"]}


def _edited(edit):
    metadata = json.loads(_metadata(GOOD))
    edit(metadata["layer_info"])
    return json.dumps(metadata)


@pytest.mark.parametrize(
    "metadata, problem",
    [
        ("", "not valid JSON"),
        ("{", "not valid JSON"),
        (["rgb", "Z"], "not valid JSON"),  # the loaders' other STRING outputs are Python lists
        ("[]", "no 'layer_info'"),
        ('{"layer_types": {"rgb": "IMAGE"}}', "no 'layer_info'"),  # 0.4.2's metadata
        ('{"layer_info": ["rgb", "Z"]}', "no 'layer_info'"),
        (_metadata({"rgb": GOOD["rgb"]}), "does not match 'layers'"),
        (_metadata({**GOOD, "N": ["N.X"]}), "does not match 'layers'"),
        (_metadata({**GOOD, "rgb": ["R", "G", "B", "A"]}), "4 channel.* layer 'rgb', which has 3"),
        (_metadata({**GOOD, "Z": ["Z", "Zback"]}), "2 channel.* layer 'Z', which has 1"),
        (_edited(lambda info: info["rgb"].pop("channels")), "does not list the channels of layer 'rgb'"),
        (_edited(lambda info: info["rgb"].update(channels="RGB")), "does not list the channels of layer 'rgb'"),
        (_edited(lambda info: info["rgb"].update(channels=["R", "G", 3])), "does not list the channels of layer 'rgb'"),
        (_edited(lambda info: info.update(rgb=None)), "does not list the channels of layer 'rgb'"),
        (_edited(lambda info: info["rgb"].update(short_names=["B", "G", "R"])), "contradicts itself"),
        (_edited(lambda info: info["rgb"].pop("short_names")), "has no 'short_names' for layer 'rgb'"),
    ],
)
@pytest.mark.parametrize("name", ["rgb", "Z", "rgb.R", "none"])
def test_invalid_or_disagreeing_metadata_raises(metadata, problem, name):
    """Whatever is selected, even a name that does not need it: never guess."""
    layers = {"rgb": _layer(3), "Z": _layer(1)}

    with pytest.raises(ValueError, match=problem) as raised:
        _select(layers, name, metadata=metadata)

    assert "'metadata'" in str(raised.value)


# ---------------------------------------------------------------- a key typed exactly is never swapped for another case


def test_alpha_of_an_exact_key_never_comes_from_a_key_in_another_case():
    layers = {"m": _layer(2), "M": _layer(4)}
    metadata = _metadata({"m": ["m.u", "m.v"], "M": ["M.R", "M.G", "M.B", "M.A"]})

    for name in ("m_alpha", "m_ALPHA"):
        with pytest.raises(ValueError, match="connect the EXR loader's 'metadata' output"):
            _select(layers, name)
        with pytest.raises(ValueError, match="No layer matches"):
            _select(layers, name, metadata=metadata)
    assert_bit_exact(_select(layers, "M_alpha")[1], _layer(4)[..., 3])
    # With no key typed exactly, a unique match ignoring case still counts.
    assert_bit_exact(_select({"Specular": _layer(4)}, "specular_alpha")[1], _layer(4)[..., 3])


def test_channel_of_an_exact_key_never_comes_from_a_key_in_another_case():
    layers = {"n": _layer(2), "N": _layer(3)}
    metadata = _metadata({"n": ["n.U", "n.v"], "N": ["N.X", "N.Y", "N.Z"]})

    for name in ("n.X", "n.x", "N.U", "N.v"):
        with pytest.raises(ValueError, match="No layer matches"):
            _select(layers, name, metadata=metadata)
    assert_bit_exact(_select(layers, "N.x", metadata=metadata)[1], _layer(3)[..., 0])
    assert_bit_exact(_select(layers, "n.u", metadata=metadata)[1], _layer(2)[..., 0])


def test_the_exact_key_rule_leaves_exact_names_and_other_layers_alone():
    resolve = import_pack("utils.exr_layers").resolve_layer_name

    # "x.m" has no alpha, but "x" has a channel spelled exactly "m_alpha"; ignoring case is not enough.
    assert resolve(["x.m", "x"], {"x.m": ["u", "v"], "x": ["m_alpha"]}, "x.m_alpha") == ("x", 0)
    with pytest.raises(ValueError, match="No layer matches"):
        resolve(["x.m", "X"], {"x.m": ["u", "v"], "X": ["m_alpha"]}, "x.m_alpha")
    # "left.Diffuse" is another layer, not "left" in another case: 0.4.2's "left.diffuse_alpha" still finds it.
    for channels in ({"left": 4, "left.Diffuse": 4}, {"left": "RGBA", "left.Diffuse": "RGBA"}):
        channels = {key: value if isinstance(value, int) else list(value) for key, value in channels.items()}
        assert resolve(channels, channels, "left.diffuse_alpha") == ("left.Diffuse", 3)
    # A whole key ignoring case still comes first.
    assert resolve(["m", "M_Alpha"], {"m": 2, "M_Alpha": 1}, "m_alpha") == ("M_Alpha", None)
    # Both keys have the channel ignoring case: still ambiguous (Amendment 2).
    with pytest.raises(ValueError, match="ambiguous"):
        resolve(["m", "M"], {"m": 4, "M": 4}, "m_ALPHA")


# ---------------------------------------------------------------- the resolver with channel counts only


def test_resolver_with_a_channel_count_instead_of_names():
    resolve = import_pack("utils.exr_layers").resolve_layer_name
    counts = {"beauty": 4, "left": 5, "N": 3}

    assert resolve(counts, counts, "beauty") == ("beauty", None)
    assert resolve(counts, counts, "n") == ("N", None)
    assert resolve(counts, counts, "beauty_alpha") == ("beauty", 3)
    assert resolve(counts, counts, "LEFT_alpha") == ("left", 3)
    for name in ("N_alpha", "beauty.A", "beauty.None", "beauty."):
        with pytest.raises(ValueError, match="No layer matches .* connect the EXR loader's 'metadata' output"):
            resolve(counts, counts, name)
    with pytest.raises(ValueError, match=r"ambiguous: it could mean 'a_alpha', 'A_alpha'\."):
        resolve(["a", "A"], {"a": 4, "A": 4}, "A_ALPHA")
    with pytest.raises(ValueError) as raised:
        resolve(["N"], {"N": ["X", "Y", "Z"]}, "N.W")
    assert "metadata" not in str(raised.value)
