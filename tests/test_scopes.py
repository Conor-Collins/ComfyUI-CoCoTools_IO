"""The Vectorscope and Histogram (ticket T39), from the input image to what their JavaScript draws.

The vectorscope's canvas is 400 px wide. Expected positions come from published
values and the standard library, never from the node's own code.
"""

from __future__ import annotations

import colorsys
import json
import math

import numpy as np
import pytest
import torch
from harness import import_pack, reference_convert
from harness.scopes import draw_scope

NAN, INF = math.nan, math.inf
FLOAT_MAX = float(np.finfo(np.float32).max)
MODELS = ("YCbCr", "HSV", "CIE xy")
CENTRE = 200
EDGE = 196  # how far from the centre a dot can be

# 10-bit Cb and Cr of 75% bars in SMPTE RP 219 (Rec.709): 512 is zero, and 896 codes are 1.0.
BARS_75 = {
    "Y": ((0.75, 0.75, 0.0), 176, 543),
    "C": ((0.0, 0.75, 0.75), 589, 176),
    "G": ((0.0, 0.75, 0.0), 253, 207),
    "M": ((0.75, 0.0, 0.75), 771, 817),
    "R": ((0.75, 0.0, 0.0), 435, 848),
    "B": ((0.0, 0.0, 0.75), 848, 481),
}
BOX_COLOURS = {"#ffff44": "Y", "#44ffff": "C", "#44ff44": "G", "#ff44ff": "M", "#ff4444": "R", "#4444ff": "B"}
PURE = [rgb for rgb in np.ndindex(2, 2, 2) if 0 < sum(rgb) < 3]


def _image(pixels):
    """A one-row image of these pixels."""
    return torch.tensor(np.array(pixels), dtype=torch.float32).reshape(1, 1, len(pixels), -1)


def _ui(node, image, **inputs):
    """A scope node's ``ui`` data. The node must leave the image alone, and the data must be strict JSON."""
    before = image.clone()
    output = node.execute(image, **inputs)
    assert torch.equal(image.nan_to_num(nan=12345.0), before.nan_to_num(nan=12345.0))
    ui = output.kwargs["ui"]
    json.dumps(ui, allow_nan=False)
    return ui


def _vectorscope(pixels, color_model, **inputs):
    node = import_pack("modules.vectorscope").VectorscopeNode
    return _ui(node, _image(pixels), color_model=color_model, **inputs)


def _histogram(pixels, **inputs):
    node = import_pack("modules.histogram").HistogramNode
    return _ui(node, _image(pixels), **inputs)


@pytest.fixture
def draw(tmp_path):
    """Draws pixels on the vectorscope: ``(dots, out-of-range marks, everything)``, as canvas positions."""

    def draw(pixels, color_model):
        result = draw_scope(tmp_path, "vectorscope.js", "VectorscopeNode", _vectorscope(pixels, color_model))
        fills = [item for item in result["drawn"] if item["kind"] == "fill"]
        dots = [(item["x"], item["y"]) for item in fills if item["size"] == 1]
        marks = [(item["x"], item["y"]) for item in fills if item["size"] > 1]
        return dots, marks, result

    return draw


def _ycbcr_px(cb, cr):
    return CENTRE + 360 * cb, CENTRE - 360 * cr


def _hsv_px(rgb):
    hue, saturation, _ = colorsys.rgb_to_hsv(*rgb)
    angle = 2 * math.pi * hue
    return CENTRE + 180 * saturation * math.cos(angle), CENTRE - 180 * saturation * math.sin(angle)


def _xy_px(x, y):
    return CENTRE + 400 * (x - 0.4), CENTRE - 400 * (y - 0.45)


def _assert_at(points, expected, tolerance=0.2):
    assert len(points) == len(expected)
    np.testing.assert_allclose(points, expected, rtol=0, atol=tolerance)


def test_colour_bars_and_boxes_are_at_their_rec709_positions(draw):
    dots, marks, result = draw([rgb for rgb, _, _ in BARS_75.values()], "YCbCr")
    expected = {name: _ycbcr_px((cb - 512) / 896, (cr - 512) / 896) for name, (_, cb, cr) in BARS_75.items()}
    boxes = {BOX_COLOURS[item["color"]]: (item["x"], item["y"]) for item in result["drawn"] if item["kind"] == "box"}
    _assert_at([boxes[name] for name in expected], list(expected.values()))
    _assert_at(dots, list(expected.values()))
    assert marks == []


def test_skin_tone_line_passes_between_the_colorchecker_skin_patches(draw):
    dots, _, result = draw([np.divide(rgb, 255) for rgb in ((115, 82, 68), (194, 150, 130))], "YCbCr")
    lines = [item for item in result["drawn"] if item["kind"] == "line"]
    skin = (lines[-1]["x"], lines[-1]["y"])  # drawn last, after the graticule
    dark, light, line = (math.degrees(math.atan2(CENTRE - y, x - CENTRE)) for x, y in (*dots, skin))
    assert dark < line < light
    assert line == pytest.approx(123, abs=0.5)


def test_every_pure_colour_is_drawn(draw):
    luma = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in PURE]
    ycbcr = [_ycbcr_px((b - y) / 1.8556, (r - y) / 1.5748) for (r, _, b), y in zip(PURE, luma, strict=True)]
    for color_model, expected in (("YCbCr", ycbcr), ("HSV", [_hsv_px(rgb) for rgb in PURE])):
        dots, marks, _ = draw(PURE, color_model)
        _assert_at(dots, expected)
        assert marks == []


def test_hsv_dots_are_at_the_standard_library_hue_and_saturation(draw):
    pixels = np.random.default_rng(39).random((200, 3))
    dots, marks, _ = draw(pixels, "HSV")
    _assert_at(dots, [_hsv_px(rgb) for rgb in pixels])
    assert marks == []


def test_srgb_primaries_and_white_are_at_their_cie_xy(draw):
    dots, marks, result = draw([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 0, 0), (9, 9, 9)], "CIE xy")
    white = _xy_px(0.3127, 0.3290)
    corners = [_xy_px(0.64, 0.33), _xy_px(0.30, 0.60), _xy_px(0.15, 0.06)]
    _assert_at(dots, [*corners, white, white, white])
    assert marks == []
    lines = [(item["x"], item["y"]) for item in result["drawn"] if item["kind"] == "line"]
    _assert_at(lines[-4:-2], corners[1:])  # the gamut triangle, drawn before the cross at white


def test_rec2020_primaries_are_at_their_cie_xy(draw):
    dots, marks, _ = draw(reference_convert("Rec.2020 Linear", "sRGB Linear", np.eye(3, dtype=np.float32)), "CIE xy")
    _assert_at(dots, [_xy_px(0.708, 0.292), _xy_px(0.170, 0.797), _xy_px(0.131, 0.046)])
    assert marks == []


def test_every_visible_colour_fits_in_cie_xy(draw):
    # CIE 1931 2-degree chromaticities of 400, 460, 480, 505, 520, 560, 600 and 700 nm.
    locus = [
        (0.1733, 0.0048), (0.1440, 0.0297), (0.0913, 0.1327), (0.0039, 0.6548),
        (0.0743, 0.8338), (0.3731, 0.6245), (0.6270, 0.3725), (0.7347, 0.2653),
    ]  # fmt: skip

    def xyz(x, y):
        return np.array([x, y, 1 - x - y]) / y

    # The RGB to XYZ matrix: the primaries' XYZ, scaled so that they add up to white.
    primaries = np.transpose([xyz(0.64, 0.33), xyz(0.30, 0.60), xyz(0.15, 0.06)])
    matrix = primaries * np.linalg.solve(primaries, xyz(0.3127, 0.3290))
    dots, marks, _ = draw([np.linalg.solve(matrix, xyz(*point)) for point in locus], "CIE xy")
    _assert_at(dots, [_xy_px(*point) for point in locus], tolerance=0.3)
    assert marks == []


@pytest.mark.parametrize(
    ("color_model", "rgb", "neutral", "direction"),
    [
        # 4 times pure blue and red: the same direction as their 100% dots.
        ("YCbCr", (0, 0, 4), (200, 200), (0.5, -0.0722 / 1.5748)),
        ("YCbCr", (4, 0, 0), (200, 200), (-0.2126 / 1.8556, 0.5)),
        ("YCbCr", (0, FLOAT_MAX, 0), (200, 200), (-0.7152 / 1.8556, -0.7152 / 1.5748)),
        # Negative values: hue 0, saturation 2; then no positive channel, at hues 0 and 240 degrees.
        ("HSV", (1, -1, -1), (200, 200), (1, 0)),
        ("HSV", (0, -1, -1), (200, 200), (1, 0)),
        ("HSV", (-2, -2, -1), (200, 200), (-0.5, -math.sqrt(3) / 2)),
        # X+Y+Z below zero: away from white, opposite to the primary that is negative.
        ("CIE xy", (0, 0, -1), _xy_px(0.3127, 0.3290), (0.3127 - 0.15, 0.3290 - 0.06)),
        ("CIE xy", (-FLOAT_MAX, 0, 0), _xy_px(0.3127, 0.3290), (0.3127 - 0.64, 0.3290 - 0.33)),
    ],
)
def test_out_of_range_colours_are_marked_on_the_edge(draw, color_model, rgb, neutral, direction):
    dots, marks, result = draw([rgb, (0.5, 0.5, 0.5)], color_model)
    _assert_at(dots, [neutral])
    ((x, y),) = marks
    assert max(abs(x - CENTRE), abs(y - CENTRE)) == pytest.approx(EDGE)
    angle = math.atan2(neutral[1] - y, x - neutral[0])
    assert math.cos(angle - math.atan2(direction[1], direction[0])) == pytest.approx(1, abs=1e-5)
    assert any("1 out of range" in text for text in result["texts"])


@pytest.mark.parametrize("color_model", MODELS)
def test_vectorscope_leaves_out_nan_and_infinity(draw, color_model):
    good = [(0.5, 0.25, 0.125), (0.25, 0.5, 0.75)]
    dots, marks, result = draw([(NAN, 0, 0), good[0], (0, INF, 0), (0, 0, -INF), good[1]], color_model)
    assert (dots, marks) == draw(good, color_model)[:2]
    assert len(dots) == 2
    assert any("2 pts  3 px NaN/Inf" in text for text in result["texts"])


@pytest.mark.parametrize("color_model", MODELS)
def test_vectorscope_without_any_finite_pixel(draw, color_model):
    dots, marks, result = draw([(NAN, NAN, NAN), (0, INF, 0)], color_model)
    assert dots == marks == []
    assert any("0 pts  2 px NaN/Inf" in text for text in result["texts"])
    assert any(item.get("text") == "Only NaN or infinity" for item in result["drawn"])


@pytest.mark.parametrize("color_model", MODELS)
def test_vectorscope_greys_are_neutral_and_alpha_is_ignored(draw, color_model):
    greys = [(v, v, v, NAN) for v in (-FLOAT_MAX, -0.5, -0.0, 0.0, 1e-45, 0.18, 1.0, FLOAT_MAX)]
    dots, marks, _ = draw(greys, color_model)
    _assert_at(dots, [_xy_px(0.3127, 0.3290) if color_model == "CIE xy" else (200, 200)] * len(greys))
    assert marks == []


@pytest.mark.parametrize("color_model", MODELS)
def test_vectorscope_handles_every_mix_of_extreme_values(color_model):
    values = (-FLOAT_MAX, -1.0, -1e-45, 0.0, 1e-45, 1.0, FLOAT_MAX)
    pixels = [(r, g, b) for r in values for g in values for b in values]
    with np.errstate(all="raise", under="ignore"):
        (data,) = _vectorscope(pixels, color_model)["vectorscope_data"]
    assert data["point_count"] == len(data["x_coords"]) == len(data["y_coords"]) == len(pixels)


def test_vectorscope_samples_only_finite_pixels():
    pixels = np.full((20000, 3), NAN)
    pixels[::2] = 0.5
    (data,) = _vectorscope(pixels, "YCbCr", sample_count=5000)["vectorscope_data"]
    assert (data["point_count"], data["non_finite_count"]) == (5000, 10000)


def test_histogram_leaves_out_nan_and_infinity_per_channel():
    good = [(-0.5, 0.25, 0.5, 1.0), (0.5, 0.75, 4.0, 0.0)]
    (data,) = _histogram([good[0], (NAN, 0.25, INF, 1.0), good[1], (-INF, 0.75, 1.0, NAN)])["histogram_data"]
    finite = {
        "red": [-0.5, 0.5],
        "green": [0.25, 0.25, 0.75, 0.75],
        "blue": [0.5, 4.0, 1.0],
        "alpha": [1.0, 1.0, 0.0],
        "luminance": [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b, _ in good],
    }
    assert data["image_info"]["data_range"] == [-0.5, 4.0]
    for name, values in finite.items():
        stats = data["stats"][name]
        np.testing.assert_array_equal(data[name], np.histogram(values, bins=256, range=(-0.5, 4.0))[0])
        assert stats["non_finite"] == 4 - len(values)
        assert (stats["min"], stats["max"]) == pytest.approx((min(values), max(values)), abs=1e-6)
        assert stats["mean"] == pytest.approx(np.mean(values), abs=1e-6)
        assert stats["stddev"] == pytest.approx(np.std(values), abs=1e-6)
        assert stats["median"] == pytest.approx(np.median(values), abs=1e-6)
        assert stats["clip_low"] == pytest.approx(100 * sum(v <= 0 for v in values) / len(values), abs=0.01)
        assert stats["clip_high"] == pytest.approx(100 * sum(v >= 1 for v in values) / len(values), abs=0.01)


def _draw_histogram(tmp_path, pixels):
    result = draw_scope(tmp_path, "histogram.js", "HistogramNode", _histogram(pixels))
    return result, " | ".join(result["texts"])


def test_histogram_shows_how_many_values_it_left_out(tmp_path):
    _, texts = _draw_histogram(tmp_path, [(0.5, NAN, INF), (0.5, 0.5, 0.5)])
    assert "Range: [0.5000 - 0.5000]" in texts
    assert "NaN/Inf left out: 2" in texts
    _, texts = _draw_histogram(tmp_path, [(0.5, 0.5, 0.5)])
    assert "NaN" not in texts


def test_histogram_without_any_finite_value(tmp_path):
    result, texts = _draw_histogram(tmp_path, [(NAN, INF, -INF)] * 4)
    assert any(item.get("text") == "Only NaN or infinity" for item in result["drawn"])
    for text in ("Range: --", "Clip: --", "Mean: N/A", "NaN/Inf left out: 12"):
        assert text in texts


def test_histogram_shows_the_channels_that_have_finite_values(tmp_path):
    result, texts = _draw_histogram(tmp_path, [(NAN, 1.0, 0.5)] * 4)
    assert any(item["kind"] == "line" and item["y"] == 0 for item in result["drawn"])
    assert "Clip: 0.0%/50.0%" in texts
    assert "NaN/Inf left out: 4" in texts


@pytest.mark.parametrize("values", [(-FLOAT_MAX, FLOAT_MAX), (0.0, FLOAT_MAX), (-2.0, 16.0), (1.7, 1.7), (0.1, 0.7)])
def test_histogram_counts_every_finite_value(values):
    with np.errstate(all="raise", under="ignore"):
        (data,) = _histogram([(v, v, v) for v in values])["histogram_data"]
    for name in ("red", "green", "blue", "luminance"):
        assert sum(data[name]) == 2
        assert data[name] == data["red"]
        assert data["stats"][name]["max"] == pytest.approx(max(values))
        assert data["stats"][name]["stddev"] == pytest.approx((max(values) - min(values)) / 2, rel=1e-5)


@pytest.mark.parametrize("bins", [255, 256])
def test_histogram_gives_each_8_bit_level_its_own_bin(bins):
    levels = np.arange(256, dtype=np.float32) / 255
    (data,) = _histogram(np.repeat(levels[:, None], 3, axis=1), num_bins=bins)["histogram_data"]
    assert data["red"] == ([1] * 256 if bins == 256 else [1] * 254 + [2])


@pytest.mark.parametrize(
    ("levels", "bit_depth"),
    [
        (np.arange(256) / 255, 8),
        (np.arange(65536) / 65535, 16),
        (np.linspace(0.11, 0.9, 50), 32),
        (np.array([0.0, 2.0]), 32),
        (np.array([-1.0, 0.0]), 32),
        (np.array([0.0, NAN, 1.0]), 32),
    ],
)
def test_histogram_bit_depth(levels, bit_depth):
    (data,) = _histogram(np.repeat(levels[:, None], 3, axis=1))["histogram_data"]
    assert data["image_info"]["bit_depth"] == bit_depth
