"""LoadExrSequence returns what the T23 design says (ticket T32): utils/exr_sequence.py and the node.

The reference for a loaded frame is LoadExr on the same file, which
tests/test_exr_load.py checks against OpenImageIO. The E7-E10 tests are the
design's §2 assertions.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from harness import (
    EXR_FIXTURES,
    ExrPart,
    assert_bit_exact,
    crypto_seq_exrs,
    deep_exr,
    import_pack,
    node_outputs,
    pattern_values,
    read_exr,
    rewrite_keeping_size_and_mtime,
    seq_exrs,
    seq_sameres_exrs,
    write_exr,
)
from harness.comfy import COMFY_STUBS, REPO_ROOT

MODES = ("display", "data+display")
RGB, RGBA = ("R", "G", "B"), ("R", "G", "B", "A")
OUTPUTS = ("image", "alpha", "cryptomatte", "layers", "layer_names", "raw", "metadata")

# The design's fill table, with "wide" for a float layer of 3 or more channels
# (channels 0-2, then every other one) and "narrow" for one of 1 or 2.
EXPECTED_FILLS = {
    "magenta": {"image": (1, 0, 1), "alpha": 1, "wide": (1, 0, 1, 1), "narrow": 0, "ids": 0},
    "white": {"image": (1, 1, 1), "alpha": 1, "wide": (1, 1, 1, 1), "narrow": 1, "ids": 0},
    "black": {"image": (0, 0, 0), "alpha": 0, "wide": (0, 0, 0, 0), "narrow": 0, "ids": 0},
}


def _parsed(result):
    """A loader's outputs by name, with the metadata parsed as a browser does: no NaN or Infinity."""

    def refuse(constant):
        raise ValueError(f"not JSON: {constant}")

    loaded = SimpleNamespace(**dict(zip(OUTPUTS, node_outputs(result), strict=True)))
    loaded.metadata_json = loaded.metadata
    loaded.metadata = json.loads(loaded.metadata, parse_constant=refuse)
    return loaded


def _load(pattern, start, end, step=1, normalize=False, **inputs):
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    loaded = _parsed(LoadExrSequence().load_sequence(str(pattern), start, end, step, normalize, **inputs))
    loaded.info = loaded.metadata["sequence_info"]
    return loaded


def _load_frame(path, normalize=False, window="display"):
    return _parsed(import_pack("modules.load_exr").LoadExr().load_image(str(path), normalize, window=window))


def _write(directory, frames):
    """``shot.####.exr`` from {frame number: a part, or a list of parts}; returns the pattern."""
    for frame, parts in frames.items():
        write_exr(directory / f"shot.{frame:04d}.exr", *(parts if isinstance(parts, list) else [parts]))
    return directory / "shot.####.exr"


def _path(pattern, frame):
    return Path(str(pattern).replace("####", f"{frame:04d}"))


def _cut(path):
    """Cut the file in half: the header still reads, the pixels do not."""
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    import_pack("utils.exr_read").read_parts(path)


def _assert_same(actual, expected, what):
    """Same dtype, shape and values; float32 bit for bit."""
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape), what
    if expected.dtype == torch.float32:
        assert_bit_exact(actual, expected, what)
    else:
        assert torch.equal(actual, expected), what


def _fill_value(tensor, mode, kind=None):
    """One batch entry of ``tensor`` as the design fills it."""
    fills = EXPECTED_FILLS[mode]
    channels = tensor.shape[3] if tensor.dim() == 4 else 1
    if kind is None:
        kind = "ids" if tensor.dtype == torch.int64 else "wide" if channels >= 3 else "narrow"
    value = fills[kind]
    if kind == "wide":
        value = [*value[:3], *[value[3]] * channels][:channels]
    return torch.tensor(value, dtype=tensor.dtype).expand(tensor.shape[1:])


def _assert_frame(sequence, index, path, mode="display", normalize=False):
    """Batch entry ``index`` is LoadExr's result for ``path``: equal in the file's own window, 0 outside it."""
    frame = _load_frame(path, normalize, mode)
    window, own = sequence.metadata["window"], frame.metadata["window"]
    x, y = own["x"] - window["x"], own["y"] - window["y"]

    def check(batch, alone, what):
        expected = torch.zeros_like(batch[index])
        expected[y : y + own["height"], x : x + own["width"]] = alone[0]
        assert batch.dtype == alone.dtype, what
        _assert_same(batch[index], expected, f"{what} of {path.name}")

    check(sequence.image, frame.image, "image")
    check(sequence.alpha, frame.alpha, "alpha")
    for key, tensor in frame.layers.items():
        check(sequence.layers[key], tensor, key)
    for key, tensor in frame.cryptomatte.items():
        check(sequence.cryptomatte[key], tensor, key)
    return frame


def _assert_filled(sequence, index, mode="magenta"):
    """Every output at batch entry ``index`` holds the fill."""
    _assert_same(sequence.image[index], _fill_value(sequence.image, mode, "image"), "image")
    _assert_same(sequence.alpha[index], _fill_value(sequence.alpha, mode, "alpha"), "alpha")
    for key, tensor in sequence.layers.items():
        _assert_same(tensor[index], _fill_value(tensor, mode), key)
    for key, tensor in sequence.cryptomatte.items():
        _assert_same(tensor[index], _fill_value(tensor, mode, "ids"), key)


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


# ---------------------------------------------------------------- the node


def test_node_interface_only_gains_inputs_at_the_end():
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    inputs = LoadExrSequence.INPUT_TYPES()
    assert list(inputs) == ["required", "optional", "hidden"]
    assert list(inputs["required"]) == ["sequence_path", "start_frame", "end_frame", "frame_step", "normalize"]
    assert list(inputs["optional"]) == ["window", "missing_frame_fill"]
    assert tuple(inputs["optional"]["window"][0]) == MODES
    assert inputs["optional"]["window"][1]["default"] == "display"
    fill_modes = import_pack("utils.exr_sequence").FILL_MODES
    assert tuple(inputs["optional"]["missing_frame_fill"][0]) == fill_modes == ("magenta", "white", "black", "error")
    assert inputs["optional"]["missing_frame_fill"][1]["default"] == "magenta"
    assert inputs["hidden"] == {"node_id": "UNIQUE_ID", "layer_data": "DICT"}
    assert LoadExrSequence.RETURN_TYPES == ("IMAGE", "MASK", "CRYPTOMATTE", "LAYERS", "STRING", "STRING", "STRING")
    names = ("sequence", "alpha", "cryptomatte", "layers", "layer names", "raw layer info", "metadata")
    assert names == LoadExrSequence.RETURN_NAMES
    # ComfyUI leaves out an optional input that an API workflow does not have.
    defaults = inspect.signature(LoadExrSequence.load_sequence).parameters
    assert (defaults["window"].default, defaults["missing_frame_fill"].default) == ("display", "magenta")


def test_saved_0_4_2_workflow_still_loads(tmp_path):
    """A saved workflow stores widget values by position; a 0.4.2 one has only the first five."""
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    # The node's widgets_values in workflows/cocotools_Load_EXR_Sequences.json as 0.4.2 saved it (T42 updated the file).
    saved_by_0_4_2 = ["path/to/sequence_####.exr", 1, 100, 1, False]
    inputs = LoadExrSequence.INPUT_TYPES()
    widgets = [*inputs["required"], *inputs["optional"]]
    values = dict(zip(widgets, saved_by_0_4_2))
    assert values == {
        "sequence_path": "path/to/sequence_####.exr",
        "start_frame": 1,
        "end_frame": 100,
        "frame_step": 1,
        "normalize": False,
    }
    values.update(sequence_path=seq_sameres_exrs(tmp_path).pattern, end_frame=5)
    assert _parsed(LoadExrSequence().load_sequence(**values)).image.shape == (5, 48, 64, 3)


def test_is_changed(tmp_path):
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    sequence = seq_exrs(tmp_path)

    def key(**inputs):
        values = {"sequence_path": sequence.pattern, "start_frame": 1, "end_frame": 6, "frame_step": 1, **inputs}
        return LoadExrSequence.IS_CHANGED(**values)

    unchanged = key()
    assert unchanged == key() == key(normalize=False, window="display", missing_frame_fill="magenta")
    changed = [
        key(window="data+display"),
        *(key(missing_frame_fill=fill) for fill in ("white", "black", "error")),
        key(normalize=True),
        key(start_frame=2),
        key(end_frame=5),
        key(frame_step=2),
    ]
    os.utime(sequence.frames[5], ns=(1, 1))
    changed.append(key())
    shutil.copy(sequence.frames[5], Path(sequence.pattern).with_name("shot.0006.exr"))  # the gap is closed
    changed.append(key())
    assert len({unchanged, *changed}) == 1 + len(changed)
    for nothing_to_stat in (key(start_frame=50, end_frame=60), key(sequence_path="shot.exr"), key(end_frame=None)):
        assert nothing_to_stat != nothing_to_stat  # NaN: always run


@pytest.mark.parametrize("in_place", [True, False], ids=["rewritten in place", "replaced"])
def test_is_changed_notices_a_frame_rewritten_with_its_size_and_mtime(tmp_path, in_place):
    """T41: the key held each frame's st_mtime_ns and size only, which a rewrite within one modification-time tick
    (or one that sets the time back) keeps. The inode and the status-change time now count too."""
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    sequence = seq_sameres_exrs(tmp_path)
    key = LoadExrSequence.IS_CHANGED(sequence.pattern, 1, 5, 1)
    before, after = rewrite_keeping_size_and_mtime(sequence.frames[3], sequence.frames[3].read_bytes(), in_place)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert LoadExrSequence.IS_CHANGED(sequence.pattern, 1, 5, 1) != key


def test_is_changed_follows_the_manifest_sidecar_of_each_frame(tmp_path):
    """T41 review: the key held each frame's own file only, so a new, changed or deleted manif_file sidecar kept
    the old manifest in the metadata."""
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    attributes = {"cryptomatte/a/name": "Id", "cryptomatte/a/manif_file": "ids.json"}
    channels = (*RGB, *(f"Id00.{c}" for c in RGBA))
    part = ExrPart(pattern_values(len(channels)), channels, "float", attributes=attributes)
    pattern, sidecar = _write(tmp_path, {1: part, 2: part}), tmp_path / "ids.json"

    def state():
        manifest = _load(pattern, 1, 2).metadata["cryptomatte"]["Id"]["manifest"]
        return LoadExrSequence.IS_CHANGED(str(pattern), 1, 2, 1), manifest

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


def test_is_changed_keys_a_frame_it_cannot_read_by_its_file(tmp_path):
    """Frame 3's header cannot be read: it counts by its file alone, which still notices a rewrite, rather than
    making the whole key NaN. Frame 6, which is not there, counts as "missing"."""
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    exr_utils = import_pack("utils.exr_utils")
    sequence = seq_exrs(tmp_path)
    with pytest.raises(OSError):
        import_pack("utils.exr_read").read_parts(sequence.frames[3])
    key = LoadExrSequence.IS_CHANGED(sequence.pattern, 1, 7, 1)
    frames = {frame: exr_utils.source_signature(path) for frame, path in sequence.frames.items() if frame != 3}
    frames.update({3: exr_utils.file_signature(sequence.frames[3]), 6: "missing"})
    assert key.endswith("_".join(frames[frame] for frame in range(1, 8)))
    rewrite_keeping_size_and_mtime(sequence.frames[3], sequence.frames[3].read_bytes())
    rewritten = LoadExrSequence.IS_CHANGED(sequence.pattern, 1, 7, 1)
    assert rewritten == rewritten != key  # not NaN, and changed


def test_invalid_inputs_raise_and_are_not_failed_frames(tmp_path):
    pattern = seq_sameres_exrs(tmp_path).pattern
    with pytest.raises(ValueError, match="window mode is one of"):
        _load(pattern, 1, 2, window="union")
    with pytest.raises(ValueError, match="missing_frame_fill is one of"):
        _load(pattern, 1, 2, missing_frame_fill="pink")
    with pytest.raises(ValueError, match="must contain ####"):
        _load(tmp_path / "shot.exr", 1, 2)


def test_one_preview_per_sequence(tmp_path):
    """The preview shows batch index 0, also when that is a fill."""
    LoadExrSequence = import_pack("modules.load_exr_sequence").LoadExrSequence
    temp = Path(COMFY_STUBS["folder_paths"].get_temp_directory())
    before = set(temp.iterdir())
    result = LoadExrSequence().load_sequence(seq_sameres_exrs(tmp_path).pattern, 0, 5, 1)
    (preview,) = set(temp.iterdir()) - before
    assert [image["filename"] for image in result["ui"]["images"]] == [preview.name]
    pixels = import_pack("utils.preview_utils").Image.open(preview)
    assert pixels.getpixel((10, 10)) == (255, 0, 255)


# ---------------------------------------------------------------- which file is which batch index


def test_batch_indices_follow_start_and_step(tmp_path):
    sequence = seq_sameres_exrs(tmp_path)
    for start, end, step, frames in ((1, 5, 1, (1, 2, 3, 4, 5)), (2, 5, 2, (2, 4)), (3, 3, 1, (3,)), (4, 1, 1, (4,))):
        loaded = _load(sequence.pattern, start, end, step)
        assert loaded.info["loaded_frames"] == [str(sequence.frames[frame]) for frame in frames]
        assert loaded.info["total_frames"] == len(loaded.image) == len(frames)
        assert loaded.image[:, 0, 0, 0].tolist() == [10 + frame for frame in frames]


@pytest.mark.parametrize(
    ("directory", "name", "files", "frames"),
    [
        ("pad", "a_v002.##.beauty_1080.exr", ("a_v002.99.beauty_1080.exr", "a_v002.100.beauty_1080.exr"), (99, 100)),
        ("long", "a.####.exr", ("a.9999.exr", "a.10000.exr"), (9999, 10000)),
        ("[v1] *#? ##", "take#2.###.exr", ("take#2.007.exr", "take#2.008.exr"), (7, 8)),
    ],
    ids=["digits-in-name", "more-digits-than-hashes", "special-characters"],
)
def test_frame_files_are_found_by_number(tmp_path, directory, name, files, frames):
    """The #### gives the minimum width, as the Saver writes it. Nothing else in the path is a pattern."""
    folder = tmp_path / directory
    folder.mkdir()
    paths = [write_exr(folder / file, ExrPart(pattern_values(4) + frame)) for file, frame in zip(files, frames)]
    loaded = _load(folder / name, *frames)
    assert loaded.info["loaded_frames"] == [str(path) for path in paths]
    for index, path in enumerate(paths):
        _assert_frame(loaded, index, path)


# ---------------------------------------------------------------- loaded frames are LoadExr's


def _changing_frames(directory):
    """Each frame has another data window, another value range and special values; ``id`` is uint."""
    frames = {}
    for frame, (origin, size) in enumerate([((4, 3), (20, 30)), ((-8, -6), (60, 80)), ((60, 40), (30, 20))], 1):
        values = np.dstack([pattern_values(5, *size) * frame - 3, np.arange(size[0] * size[1]).reshape(size) + 2**24])
        values[1, 1, 0], values[1, 2, 3] = np.nan, -np.inf
        channels, types = (*RGBA, "depth.Z", "id"), ("half", "half", "half", "half", "float", "uint")
        frames[frame] = ExrPart(values, channels, types, origin=origin, display_window=(0, 0, 64, 48))
    return _write(directory, frames)


SEQUENCES = {
    "seq_sameres": (lambda directory: seq_sameres_exrs(directory).pattern, 5),
    "crypto_seq": (lambda directory: crypto_seq_exrs(directory).pattern, 2),
    "changing": (_changing_frames, 3),
    "cornellBox": (lambda _: REPO_ROOT / "img" / "cryptomatte" / "cornellBox_CryptoWildcard.####.exr", 2),
    "img/sequence": (lambda _: REPO_ROOT / "img" / "sequence" / "multipart.####.exr", 2),
}


@pytest.mark.parametrize("normalize", [False, True], ids=["stored", "normalize"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", SEQUENCES)
def test_every_frame_is_what_load_exr_gives(tmp_path, name, mode, normalize):
    """Every layer and cryptomatte key, bit for bit. ``normalize`` scales each frame by its own values."""
    build, count = SEQUENCES[name]
    pattern = build(tmp_path)
    loaded = _load(pattern, 1, count, 1, normalize, window=mode)
    frames = [_assert_frame(loaded, i, _path(pattern, i + 1), mode, normalize) for i in range(count)]
    assert loaded.layers.keys() == {key for frame in frames for key in frame.layers}
    assert loaded.cryptomatte.keys() == {key for frame in frames for key in frame.cryptomatte}
    assert loaded.info["loaded_frames"] == [str(_path(pattern, i + 1)) for i in range(count)]
    assert loaded.info["missing_frames"] == loaded.info["failed_frames"] == []


@pytest.mark.parametrize("name", [*EXR_FIXTURES, "img/exr/multichannel.exr"])
def test_every_layout_around_a_gap(tmp_path, name):
    source = EXR_FIXTURES[name](tmp_path) if name in EXR_FIXTURES else REPO_ROOT / name
    pattern = tmp_path / "shot.####.exr"
    for frame in (1, 3):
        shutil.copy(source, _path(pattern, frame))
    loaded = _load(pattern, 1, 3)
    alone = _assert_frame(loaded, 0, _path(pattern, 1))
    _assert_frame(loaded, 2, _path(pattern, 3))
    _assert_filled(loaded, 1)
    assert (loaded.layer_names, loaded.raw) == (alone.layer_names, alone.raw)
    assert list(loaded.cryptomatte) == list(alone.cryptomatte)
    assert loaded.metadata.pop("sequence_info") == {
        "is_sequence": True,
        "pattern": str(pattern),
        "start_frame": 1,
        "end_frame": 3,
        "frame_step": 1,
        "total_frames": 3,
        "loaded_frames": [str(_path(pattern, 1)), str(_path(pattern, 3))],
        "missing_frames": [1],
        "failed_frames": [],
        "layers_missing": {},
        "fill": "magenta",
        "window": alone.metadata["window"],
    }
    assert loaded.metadata == alone.metadata


def test_outputs_share_no_memory(tmp_path):
    """A node that edits one output in place must not change another."""
    loaded = _load(crypto_seq_exrs(tmp_path).pattern, 1, 2)
    tensors = [loaded.image, loaded.alpha, *loaded.layers.values(), *loaded.cryptomatte.values()]
    assert len({tensor.untyped_storage().data_ptr() for tensor in tensors}) == len(tensors)


def test_a_frame_is_released_before_the_next_is_read(tmp_path, monkeypatch):
    """So the peak is the output plus one frame, not twice the output."""
    module = import_pack("utils.exr_sequence")
    load_exr, alive = module.load_exr, []

    def tracking(*args):
        assert [ref for ref in alive if ref() is not None] == []
        loaded = load_exr(*args)
        tensors = [loaded.image, loaded.alpha, *loaded.layers.values(), *loaded.cryptomatte.values()]
        alive.extend(weakref.ref(tensor) for tensor in tensors)
        return loaded

    monkeypatch.setattr(module, "load_exr", tracking)
    assert len(_load(seq_sameres_exrs(tmp_path).pattern, 1, 5).image) == 5
    assert len(alive) == 4 * 5 + 4  # image, alpha, rgba, diffuse, and spec in 4 frames


# ---------------------------------------------------------------- fills


@pytest.mark.parametrize("mode", EXPECTED_FILLS)
def test_fill_table(tmp_path, mode):
    """Every kind of layer, in a missing frame, in a failed one and in a loaded one that has only RGBA."""
    layers = {
        "one.Z": "float",
        **dict.fromkeys(("two.u", "two.v"), "half"),
        **dict.fromkeys(("three.x", "three.y", "three.z"), "float"),
        **dict.fromkeys((f"five.c{k}" for k in range(5)), "half"),
        "id": "uint",
        **dict.fromkeys(("ids.a", "ids.b", "ids.c", "ids.d"), "uint"),
        **{"mixed2.a": "float", "mixed2.id": "uint"},
        **{"mixed4.a": "float", "mixed4.b": "float", "mixed4.c": "float", "mixed4.id": "uint"},
        **dict.fromkeys((f"Id{level}.{c}" for level in ("", "00", "01") for c in RGBA), "float"),
    }
    channels = (*RGBA, *layers)
    values = np.floor(pattern_values(len(channels))) + 2
    full = ExrPart(values, channels, ("half",) * 4 + tuple(layers.values()), attributes={"cryptomatte/a/name": "Id"})
    pattern = _write(tmp_path, {1: full, 2: ExrPart(pattern_values(4)), 4: full})
    _cut(_path(pattern, 4))
    loaded = _load(pattern, 1, 4, missing_frame_fill=mode)
    _assert_frame(loaded, 0, _path(pattern, 1))
    _assert_filled(loaded, 2, mode)
    _assert_filled(loaded, 3, mode)
    _assert_frame(loaded, 1, _path(pattern, 2))
    absent = loaded.layers.keys() - {"rgba"}
    assert absent == {"one", "two", "three", "five", "id", "ids", "mixed2", "mixed4"}
    for key in absent:
        _assert_same(loaded.layers[key][1], _fill_value(loaded.layers[key], mode), key)
    assert loaded.cryptomatte.keys() == {"Id", "Id00", "Id01", "Id_layer_group"}
    for key, tensor in loaded.cryptomatte.items():
        assert not tensor[1:].any(), key
    dtypes = {key: str(tensor.dtype) for key, tensor in loaded.layers.items()}
    assert (dtypes["ids"], dtypes["mixed2"], dtypes["mixed4"]) == ("torch.int64", "torch.float64", "torch.float64")
    info = loaded.info
    assert (info["missing_frames"], [f["index"] for f in info["failed_frames"]], info["fill"]) == ([2], [3], mode)
    assert info["layers_missing"] == {**{key: [1] for key in absent}, **{f"crypto:{k}": [1] for k in loaded.cryptomatte}}


def test_each_output_takes_its_own_fill_value(tmp_path, monkeypatch):
    """With values that all differ, so that a fill value the owner changes reaches what its name says."""
    values = {"image": (2, 3, 4), "alpha": 5, "wide": (6, 7, 8, 9), "narrow": 10, "ids": 11}
    module = import_pack("utils.exr_sequence")
    monkeypatch.setitem(module.FILLS, "magenta", module.Fill(**values))
    monkeypatch.setitem(EXPECTED_FILLS, "magenta", values)
    channels = (*RGBA, "Z", "uv.u", "uv.v", "N.X", "N.Y", "N.Z", *(f"five.c{k}" for k in range(5)), "id", "Id00.R")
    types = ("float",) * (len(channels) - 2) + ("uint", "float")
    part = ExrPart(np.ones((4, 5, len(channels))), channels, types, attributes={"cryptomatte/a/name": "Id"})
    loaded = _load(_write(tmp_path, {1: part}), 1, 2)
    assert loaded.layers.keys() == {"rgba", "Z", "uv", "N", "five", "id"}
    assert loaded.cryptomatte.keys() == {"Id00", "Id_layer_group"}
    _assert_filled(loaded, 1)


def test_e7_a_layer_missing_from_one_frame_shifts_nothing(tmp_path):
    sequence = seq_sameres_exrs(tmp_path)
    loaded = _load(sequence.pattern, 1, 5)
    spec = loaded.layers["spec"]
    assert spec.shape == (5, 48, 64, 3)
    assert (spec[1] == torch.tensor([1.0, 0.0, 1.0])).all()
    for index in (0, 2, 3, 4):
        pixels, names = read_exr(sequence.frames[index + 1])
        assert_bit_exact(spec[index], pixels[..., [names.index(f"spec.{c}") for c in RGB]], f"spec[{index}]")
    assert loaded.info["layers_missing"] == {"spec": [1]}
    assert (_load(sequence.pattern, 1, 5, missing_frame_fill="white").layers["spec"][1] == 1).all()


def test_e8_a_failed_frame_is_not_a_loaded_one(tmp_path, caplog):
    sequence = seq_exrs(tmp_path)
    loaded = _load(sequence.pattern, 1, 3)
    (failed,) = loaded.info["failed_frames"]
    assert (failed["index"], failed["path"]) == (2, str(sequence.frames[3]))
    assert "shot.0003.exr" in failed["error"]
    assert loaded.info["loaded_frames"] == [str(sequence.frames[1]), str(sequence.frames[2])]
    assert loaded.info["missing_frames"] == []
    assert (loaded.image[2] == torch.tensor([1.0, 0.0, 1.0])).all()
    assert (loaded.alpha[2] == 1).all()
    assert any("shot.0003.exr cannot be loaded" in message for message in _warnings(caplog))
    with pytest.raises(ValueError, match=r"shot\.0003\.exr"):
        _load(sequence.pattern, 1, 3, missing_frame_fill="error")


def test_error_names_the_frame_and_the_layer(tmp_path):
    sequence = seq_sameres_exrs(tmp_path)
    assert _load(sequence.pattern, 3, 5, missing_frame_fill="error").info["fill"] == "error"
    with pytest.raises(ValueError, match=r"shot\.0006\.exr does not exist"):
        _load(sequence.pattern, 3, 6, missing_frame_fill="error")
    for start in (1, 2):  # the layer is missing after, or before, a frame that has it
        with pytest.raises(ValueError, match=r"shot\.0002\.exr has no 'spec'"):
            _load(sequence.pattern, start, 3, missing_frame_fill="error")
    _cut(sequence.frames[4])
    with pytest.raises(ValueError, match=r"shot\.0004\.exr cannot be loaded"):
        _load(sequence.pattern, 3, 5, missing_frame_fill="error")


def test_a_sequence_without_any_frame_raises(tmp_path):
    """FileNotFoundError, as LoadExr raises for a missing file; the message names the pattern and the frames
    (T41: it named only the first file)."""
    sequence = seq_sameres_exrs(tmp_path)
    with pytest.raises(FileNotFoundError):
        import_pack("modules.load_exr").LoadExr().load_image(str(_path(sequence.pattern, 10)), False)
    folder, pattern = str(Path(sequence.pattern).parent), re.escape(sequence.pattern)
    for (start, end, step), looked_for in {
        (10, 12, 1): "shot.0010.exr to shot.0012.exr",
        (10, 15, 2): "shot.0010.exr to shot.0014.exr",
        (10, 10, 1): "shot.0010.exr",
    }.items():
        message = f"No frame of {pattern} exists from frame {start} to {end} \\(step {step}\\); "
        message += f"looked for {re.escape(os.path.join(folder, looked_for))}$"
        with pytest.raises(FileNotFoundError, match=message):
            _load(sequence.pattern, start, end, step)
    shutil.copy(deep_exr(tmp_path), sequence.frames[3])  # the header does not read
    _cut(sequence.frames[4])  # it does, but the pixels do not
    with pytest.raises(ValueError, match=r"shot\.0003\.exr.*deep data"):
        _load(sequence.pattern, 3, 4)


def test_running_out_of_memory_is_not_a_failed_frame(tmp_path, monkeypatch):
    def no_memory(*args):
        raise MemoryError

    monkeypatch.setattr(import_pack("utils.exr_sequence"), "load_exr", no_memory)
    with pytest.raises(MemoryError):
        _load(seq_sameres_exrs(tmp_path).pattern, 1, 5)


# ---------------------------------------------------------------- windows


def test_e9_repo_sequence_with_changing_data_windows_loads():
    loaded = _load(REPO_ROOT / "img" / "sequence" / "multipart.####.exr", 1, 2)
    assert (loaded.image.shape, loaded.alpha.shape) == ((2, 1556, 2048, 3), (2, 1556, 2048))


def test_e9_display_windows_must_agree_or_are_united(tmp_path):
    sequence = seq_exrs(tmp_path)
    with pytest.raises(ValueError, match=r"shot\.0004\.exr") as error:
        _load(sequence.pattern, 4, 5)
    for part in ("shot.0005.exr", "'width': 32, 'height': 24", "'width': 64, 'height': 48", "data+display"):
        assert part in str(error.value)
    loaded = _load(sequence.pattern, 4, 5, window="data+display")
    assert loaded.image.shape == (2, 48, 64, 3)
    assert_bit_exact(loaded.image[0, :24, :32], read_exr(sequence.frames[4])[0][..., :3], "frame 4")
    outside = torch.ones(48, 64, dtype=torch.bool)
    outside[:24, :32] = False
    assert not loaded.image[0][outside].any()
    assert not loaded.alpha[0][outside].any()
    window = {"mode": "data+display", "x": 0, "y": 0, "width": 64, "height": 48}
    assert loaded.metadata["window"] == loaded.info["window"] == window
    _assert_frame(loaded, 1, sequence.frames[5], "data+display")


def _rgba(origin, size, display):
    return ExrPart(pattern_values(4, *size), RGBA, "float", origin=origin, display_window=display)


@pytest.mark.parametrize("frames", [(1, 2, 3), (2, 1, 3), (3, 2, 1)], ids=["failed-first", "middle", "last"])
def test_a_frame_whose_pixels_fail_does_not_affect_the_window(tmp_path, frames):
    """Its header reads, and has another display window and a larger data window."""
    bad, *good = frames
    shot = _rgba((4, 3), (20, 30), (0, 0, 64, 48))
    pattern = _write(tmp_path, {bad: _rgba((-9, -7), (90, 99), (-5, -5, 80, 80)), **dict.fromkeys(good, shot)})
    _cut(_path(pattern, bad))
    for mode in MODES:
        loaded = _load(pattern, 1, 3, window=mode)
        assert loaded.metadata["window"] == {"mode": mode, "x": 0, "y": 0, "width": 64, "height": 48}
        assert [failed["index"] for failed in loaded.info["failed_frames"]] == [bad - 1]
        _assert_filled(loaded, bad - 1)
        for frame in good:
            _assert_frame(loaded, frame - 1, _path(pattern, frame), mode)


def test_display_windows_disagree_after_a_failed_frame(tmp_path):
    frames = {frame: _rgba((0, 0), (20, 30), (0, 0, width, 48)) for frame, width in ((1, 64), (2, 64), (3, 50), (4, 50))}
    pattern = _write(tmp_path, frames)
    _cut(_path(pattern, 1))
    _cut(_path(pattern, 3))
    with pytest.raises(ValueError, match=r"shot\.0002\.exr has .*'width': 64.*shot\.0004\.exr has .*'width': 50"):
        _load(pattern, 1, 4)


def test_same_size_at_another_position_is_another_display_window(tmp_path):
    pattern = _write(tmp_path, {1: _rgba((0, 0), (20, 30), None), 2: _rgba((5, 0), (20, 30), None)})
    with pytest.raises(ValueError, match="different display windows"):
        _load(pattern, 1, 2)
    loaded = _load(pattern, 1, 2, window="data+display")
    assert loaded.image.shape == (2, 20, 35, 3)
    assert_bit_exact(loaded.image[0, :, :30], loaded.image[1, :, 5:], "the same picture, 5 pixels to the right")


# ---------------------------------------------------------------- frames that differ


@pytest.mark.parametrize(
    ("first", "second", "key"),
    [
        (RGBA, RGB, "rgba"),
        ((*RGB, "misc.depth", "misc.id"), (*RGB, "misc.fog", "misc.id"), "misc"),
        ((*RGB, "N.X", "N.Y"), (*RGB, "N.X", "N.Y", "N.Z"), "N"),
    ],
    ids=["no-alpha", "same-count-other-channel", "more-channels"],
)
def test_a_layer_with_other_channels_raises(tmp_path, first, second, key):
    """Stacked by position, one channel's name would stand for two kinds of data."""
    channels = {1: RGBA if key == "rgba" else first, 2: first, 3: second}
    pattern = _write(tmp_path, {frame: ExrPart(pattern_values(len(c)), c) for frame, c in channels.items()})
    with pytest.raises(ValueError, match=rf"'{key}' .*shot\.0001\.exr.*shot\.0003\.exr"):
        _load(pattern, 1, 3)


@pytest.mark.parametrize("types", [("uint", "float"), ("float", "uint")], ids="-then-".join)
@pytest.mark.parametrize("layer", ["id", "ids"])
def test_a_layer_that_is_uint_in_one_frame_and_float_in_another_is_exact(tmp_path, caplog, types, layer):
    stored = {"uint": [0, 7, 16777217, 4294967295], "float": [-2.5, np.float32(0.1), np.inf, 1e30]}
    channels = ("id",) if layer == "id" else ("ids.a", "ids.b")
    values = {t: np.tile(np.array(v, np.float64)[None, :, None], (3, 1, len(channels))) for t, v in stored.items()}
    pattern = _write(
        tmp_path,
        {
            frame: ExrPart(np.dstack([np.ones((3, 4, 3)), values[t]]), (*RGB, *channels), ("float",) * 3 + (t,) * len(channels))
            for frame, t in enumerate((*types, types[0]), 1)
        },
    )
    loaded = _load(pattern, 1, 4)
    tensor = loaded.layers[layer]
    assert tensor.dtype == torch.float64
    assert loaded.metadata["layer_info"][layer]["dtype"] == "float64"
    for index, t in enumerate((*types, types[0])):
        expected = values[t].astype(np.float32).astype(np.float64) if t == "float" else values[t]
        np.testing.assert_array_equal(tensor[index].numpy().reshape(expected.shape), expected, err_msg=f"frame {index}")
    assert any(f"Layer '{layer}' is" in message and "float64" in message for message in _warnings(caplog))


def test_half_and_float_frames_stay_float32(tmp_path, caplog):
    pattern = _write(tmp_path, {1: ExrPart(pattern_values(4), RGBA, "half"), 2: ExrPart(pattern_values(4), RGBA, "float")})
    loaded = _load(pattern, 1, 2)
    for index in (0, 1):
        _assert_frame(loaded, index, _path(pattern, index + 1))
    assert not _warnings(caplog)


def test_parts_in_another_order_keep_their_layers_and_warn_about_the_image(tmp_path, caplog):
    """``image`` is the first part with RGB, as LoadExr has it, so frame 2 shows another layer."""
    beauty = ExrPart(pattern_values(4), RGBA, "float", name="beauty")
    diffuse = ExrPart(pattern_values(3) + 100, RGB, "float", name="diffuse")
    depth = ExrPart(pattern_values(1) + 200, ("Z",), "float", name="depth")
    pattern = _write(tmp_path, {1: [beauty, diffuse, depth], 2: [depth, beauty, diffuse], 3: [diffuse, beauty, depth]})
    loaded = _load(pattern, 1, 3)
    for index in range(3):
        _assert_frame(loaded, index, _path(pattern, index + 1))
        assert_bit_exact(loaded.layers["beauty"][index], pattern_values(4), "beauty")
    (warning,) = _warnings(caplog)  # frame 2 differs only in part numbers
    assert "beauty.R" in warning and "diffuse.R" in warning and "shot.0003.exr" in warning


# ---------------------------------------------------------------- cryptomatte


def test_e10_frames_are_on_the_batch_axis_and_ranks_on_the_channel_axis(tmp_path):
    sequence = crypto_seq_exrs(tmp_path)
    group = _load(sequence.pattern, 1, 2).cryptomatte["CryptoObject_layer_group"]
    assert group.shape == (2, 48, 64, 12)
    for index, path in enumerate(sequence.frames.values()):
        pixels, names = read_exr(path)
        ranks = [names.index(f"CryptoObject{level:02d}.{c}") for level in range(3) for c in RGBA]
        assert_bit_exact(group[index], pixels[..., ranks], f"frame {index + 1}")


def _crypto(*layers, offset=0.0, components=RGBA):
    """RGB and the named layers of cryptomatte ``Id``; every channel differs."""
    channels = (*RGB, *(f"{layer}.{c}" for layer in layers for c in components))
    attributes = {"cryptomatte/a/name": "Id", "cryptomatte/a/manifest": json.dumps({f"o{offset}": "3f800000"})}
    return ExrPart(pattern_values(len(channels)) + offset, channels, "float", attributes=attributes)


def test_levels_that_a_frame_lacks_are_0_and_move_no_other_level(tmp_path):
    """Frame 1 has level 00, frame 2 has 00-02, frame 3 has 00 and 02, frame 4 no cryptomatte."""
    levels = {1: ["Id00"], 2: ["Id00", "Id01", "Id02"], 3: ["Id00", "Id02"]}
    frames = {frame: _crypto(*names, offset=100 * frame) for frame, names in levels.items()}
    pattern = _write(tmp_path, {**frames, 4: ExrPart(pattern_values(3), RGB, "float")})
    loaded = _load(pattern, 1, 4)
    assert list(loaded.cryptomatte) == ["Id00", "Id01", "Id02", "Id_layer_group"]
    assert loaded.layer_names == ["rgba", *(f"crypto:{key}" for key in loaded.cryptomatte)]
    group = loaded.cryptomatte["Id_layer_group"]
    assert group.shape == (4, 48, 64, 12)
    for index in range(4):
        pixels, names = read_exr(_path(pattern, index + 1))
        for number in range(3):
            key = f"Id{number:02d}"
            expected = np.zeros((48, 64, 4), np.float32)
            if key in levels.get(index + 1, ()):
                expected = pixels[..., [names.index(f"{key}.{c}") for c in RGBA]]
            assert_bit_exact(loaded.cryptomatte[key][index], expected, f"{key}[{index}]")
            assert_bit_exact(group[index, ..., 4 * number : 4 * number + 4], expected, f"group {key}[{index}]")
    missing = {"crypto:Id00": [3], "crypto:Id01": [0, 2, 3], "crypto:Id02": [0, 3], "crypto:Id_layer_group": [3]}
    assert loaded.info["layers_missing"] == missing
    found = loaded.metadata["cryptomatte"]["Id"]
    assert (found["levels"], found["manifest"]) == ([0, 1, 2], {"o100": "3f800000"})
    assert found["rank_channels"] == [f"Id{level:02d}.{c}" for level in range(3) for c in RGBA]


def test_a_later_level_that_comes_first(tmp_path):
    """T41: frame 1 has only level 01, frame 2 has 00 and 01. Each level keeps its number: 00 is 0 in frame 1, the
    layer group holds 00 then 01 in both frames, and the metadata lists level 00's channels first."""
    pattern = _write(tmp_path, {1: _crypto("Id01", offset=100), 2: _crypto("Id00", "Id01", offset=200)})
    loaded = _load(pattern, 1, 2)
    assert list(loaded.cryptomatte) == ["Id00", "Id01", "Id_layer_group"]
    group = loaded.cryptomatte["Id_layer_group"]
    assert group.shape == (2, 48, 64, 8)
    for index, present in enumerate((["Id01"], ["Id00", "Id01"])):
        pixels, names = read_exr(_path(pattern, index + 1))
        for number in range(2):
            key = f"Id{number:02d}"
            expected = np.zeros((48, 64, 4), np.float32)
            if key in present:
                expected = pixels[..., [names.index(f"{key}.{c}") for c in RGBA]]
            assert_bit_exact(loaded.cryptomatte[key][index], expected, f"{key}[{index}]")
            assert_bit_exact(group[index, ..., 4 * number : 4 * number + 4], expected, f"group {key}[{index}]")
    assert loaded.info["layers_missing"] == {"crypto:Id00": [0]}
    found = loaded.metadata["cryptomatte"]["Id"]
    assert (found["levels"], found["manifest"]) == ([0, 1], {"o100": "3f800000"})
    assert found["rank_channels"] == [f"Id{level:02d}.{c}" for level in range(2) for c in RGBA]
    with pytest.raises(ValueError, match=r"Frame .*shot\.0001\.exr has no 'crypto:Id00'"):
        _load(pattern, 1, 2, missing_frame_fill="error")


def test_a_cryptomatte_that_starts_in_a_later_frame(tmp_path):
    pattern = _write(tmp_path, {1: ExrPart(pattern_values(3), RGB), 2: _crypto("Id00"), 3: _crypto("Id", "Id00")})
    loaded = _load(pattern, 1, 3)
    assert list(loaded.cryptomatte) == ["Id", "Id00", "Id_layer_group"]
    assert not loaded.cryptomatte["Id"][:2].any()
    _assert_frame(loaded, 1, _path(pattern, 2))
    _assert_frame(loaded, 2, _path(pattern, 3))
    found = loaded.metadata["cryptomatte"]["Id"]
    assert (found["levels"], found["preview_channels"]) == ([0], [f"Id.{c}" for c in RGBA])


def test_cryptomatte_channel_spelling_may_change_but_not_the_previews_channels(tmp_path):
    words = ("red", "green", "blue", "alpha")
    pattern = _write(tmp_path, {1: _crypto("Id", "Id00"), 2: _crypto("Id", "Id00", components=words)})
    loaded = _load(pattern, 1, 2)
    for index in (0, 1):
        _assert_frame(loaded, index, _path(pattern, index + 1))
    write_exr(_path(pattern, 2), _crypto("Id", "Id00", components=words[:3]))
    with pytest.raises(ValueError, match=r"'crypto:Id' .*rgba preview.*shot\.0001\.exr.*rgb preview.*shot\.0002\.exr"):
        _load(pattern, 1, 2)


@pytest.mark.parametrize("other", ["Id12", "Id_layer_group"])
def test_cryptomatte_types_that_need_the_same_key_in_different_frames_raise(tmp_path, other):
    """Frame 1 has type Id, with a level 12; frame 2 has a type of that level's, or the group's, name."""
    second = ExrPart(pattern_values(4), [f"{other}.{c}" for c in RGBA], "float", attributes={"cryptomatte/a/name": other})
    pattern = _write(tmp_path, {1: _crypto("Id12"), 2: second})
    with pytest.raises(ValueError, match=f"'crypto:{other}' cannot be one batch"):
        _load(pattern, 1, 2)


# ---------------------------------------------------------------- LoadExrLayerByName


def _layer_frames(directory):
    """Frame 1 has only RGBA. Frame 2 adds 1, 2 and 5-channel layers, frame 3 a uint layer instead."""
    more = ("Z", "uv.u", "uv.v", *(f"five.c{k}" for k in range(5)))
    ids = np.dstack([pattern_values(4), np.full((48, 64, 2), 9)])
    return _write(
        directory,
        {
            1: ExrPart(pattern_values(4), RGBA, "float"),
            2: ExrPart(pattern_values(4 + len(more)), (*RGBA, *more), "float"),
            3: ExrPart(ids, (*RGBA, "ids.a", "ids.b"), ("float",) * 4 + ("uint",) * 2),
        },
    )


@pytest.mark.parametrize("first", ["lacks-layers", "missing", "failed-header", "failed-pixels"])
def test_load_exr_layer_by_name_selects_every_channel_of_a_sequence(tmp_path, first):
    """Amendment 14: ``layer_info`` describes exactly the ``layers`` tensors, or the node raises."""
    LoadExrLayerByName = import_pack("modules.load_exr_layer_by_name").LoadExrLayerByName
    pattern = _layer_frames(tmp_path)
    if first == "missing":
        _path(pattern, 1).unlink()
    elif first == "failed-header":
        _path(pattern, 1).write_bytes(_path(pattern, 1).read_bytes()[:100])
    elif first == "failed-pixels":
        _cut(_path(pattern, 1))
    loaded = _load(pattern, 1, 3)
    info = loaded.metadata["layer_info"]
    assert list(info) == list(loaded.layers) == list(loaded.metadata["layer_types"])
    assert loaded.layers.keys() == {"rgba", "Z", "uv", "five", "ids"}
    selected = 0
    for key, tensor in loaded.layers.items():
        planes = tensor[..., None] if tensor.dim() == 3 else tensor
        assert info[key]["dtype"] == str(tensor.dtype).removeprefix("torch.")
        assert loaded.metadata["layer_types"][key] == ("MASK" if tensor.dim() == 3 else "IMAGE")
        image, _ = LoadExrLayerByName().process_layer(loaded.layers, key, metadata=loaded.metadata_json)
        assert_bit_exact(image[..., 0], planes[..., 0].float(), key)
        for index, short in enumerate(info[key]["short_names"]):
            _, mask = LoadExrLayerByName().process_layer(loaded.layers, f"{key}.{short}", metadata=loaded.metadata_json)
            assert_bit_exact(mask, planes[..., index].float(), f"{key}.{short}")
            selected += 1
    assert selected == 4 + 1 + 2 + 5 + 2
    assert loaded.metadata["file_path"] == loaded.info["loaded_frames"][0]
    assert loaded.raw == _load_frame(loaded.info["loaded_frames"][0]).raw
