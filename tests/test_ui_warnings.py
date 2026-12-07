"""The load nodes' ``ui`` data for the negative-value badge (ticket T36): utils/ui_warnings.py."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import tifffile
import torch
from harness import ExrPart, import_pack, write_exr

RGB = ("R", "G", "B")
KEY = "coco_negative_values"


def _image_ui(*frames, **kwargs):
    """``image_ui`` of a batch whose frames are 2x2 RGB, 0.5 apart from the first values."""
    batch = torch.full((len(frames), 2, 2, 3), 0.5)
    for image, values in zip(batch, frames, strict=True):
        image.view(-1)[: len(values)] = torch.tensor(values)
    return import_pack("utils.ui_warnings").image_ui(batch, **kwargs)


def _pixels(*values):
    """4x4 RGB float32 pixels, 0.5 apart from the first values."""
    pixels = np.full((4, 4, 3), 0.5, np.float32)
    pixels.reshape(-1)[: len(values)] = values
    return pixels


def _load_exr(path):
    return import_pack("modules.load_exr").LoadExr().load_image(str(path))


def _load_tiff(path):
    return import_pack("modules.image_loader").ImageLoader().load_regular_image(str(path))


def _load_sequence(directory, frames, **inputs):
    """LoadExrSequence over frames 1-4 of ``shot.####.exr``, with only ``frames`` written."""
    for number, pixels in frames.items():
        write_exr(directory / f"shot.{number:04d}.exr", ExrPart(pixels, RGB, "float"))
    node = import_pack("modules.load_exr_sequence").LoadExrSequence()
    return node.load_sequence(str(directory / "shot.####.exr"), 1, 4, 1, **inputs)


@pytest.mark.parametrize(
    ("values", "lowest"),
    [
        ([], None),
        ([-0.0], None),
        ([math.nan], None),
        ([math.nan] * 12, None),
        ([math.inf], None),
        ([-0.25, -2.0], -2.0),
        ([-1e-45], -(2.0**-149)),  # the smallest float32 denormal
        ([math.nan, -0.25, math.nan], -0.25),
        ([-0.25, -math.inf, math.nan], "-Infinity"),
    ],
)
def test_what_counts_as_negative(values, lowest):
    ui = _image_ui(values)
    assert ui == {KEY: [] if lowest is None else [{"lowest": lowest}]}
    json.dumps(ui, allow_nan=False)


def test_a_sequence_counts_its_frames():
    assert _image_ui([-0.5], [], [math.nan, -2.0], is_sequence=True) == {KEY: [{"lowest": -2.0, "frames": 2}]}
    assert _image_ui([], [], is_sequence=True) == {KEY: []}


def test_load_exr_reports_its_image_and_changes_no_value(tmp_path):
    pixels = _pixels(-0.25, math.nan)
    result = _load_exr(write_exr(tmp_path / "negative.exr", ExrPart(pixels, RGB, "float")))
    assert result["ui"][KEY] == [{"lowest": -0.25}]
    assert len(result["ui"]["images"]) == 1
    np.testing.assert_array_equal(result["result"][0][0].numpy(), pixels)


def test_negative_layers_do_not_count(tmp_path):
    channels = (*RGB, "N.X", "N.Y", "N.Z")
    values = np.concatenate([_pixels(), _pixels(-1.0)], axis=-1)
    result = _load_exr(write_exr(tmp_path / "normals.exr", ExrPart(values, channels, "float")))
    assert min(layer.min() for layer in result["result"][3].values()) == -1
    assert result["ui"][KEY] == []


def test_image_loader_reports_its_image_and_sends_no_preview(tmp_path):
    for name, values, expected in (("negative", [-0.25], [{"lowest": -0.25}]), ("clean", [], [])):
        tifffile.imwrite(tmp_path / f"{name}.tif", _pixels(*values), photometric="rgb")
        assert _load_tiff(tmp_path / f"{name}.tif")["ui"] == {KEY: expected}


@pytest.mark.parametrize("fill", ["magenta", "white", "black"])
def test_filled_frames_do_not_count(tmp_path, fill):
    result = _load_sequence(tmp_path, {1: _pixels(-0.25), 2: _pixels(), 4: _pixels(-0.5)}, missing_frame_fill=fill)
    assert result["ui"][KEY] == [{"lowest": -0.5, "frames": 2}]
    result = _load_sequence(tmp_path, {1: _pixels(), 4: _pixels()}, missing_frame_fill=fill)
    assert result["ui"][KEY] == []


def test_ui_has_the_same_keys_without_a_preview(tmp_path, monkeypatch):
    """ComfyUI joins the ``ui`` of a node's runs over an input list by the first run's keys."""
    for module in ("utils.exr_utils", "modules.load_exr_sequence"):
        monkeypatch.setattr(import_pack(module), "generate_preview_for_comfyui", lambda *args, **kwargs: None)
    result = _load_exr(write_exr(tmp_path / "negative.exr", ExrPart(_pixels(-0.25), RGB, "float")))
    assert result["ui"] == {"images": [], KEY: [{"lowest": -0.25}]}
    result = _load_sequence(tmp_path, {1: _pixels(-0.25)})
    assert result["ui"] == {"images": [], KEY: [{"lowest": -0.25, "frames": 1}]}


def test_exr_nodes_have_their_ui_sent_again_on_a_cached_run():
    """Else going back to a file that ComfyUI still has cached leaves the other file's badge."""
    assert import_pack("modules.load_exr").LoadExr.HAS_INTERMEDIATE_OUTPUT is True
    assert import_pack("modules.load_exr_sequence").LoadExrSequence.HAS_INTERMEDIATE_OUTPUT is True
