"""The Colorspace node against OpenColorIO, and its pixel contract (ticket T24).

Correct means what OCIO 2.6 gives with its built-in ACES studio config
(``reference_convert``). Every ordered pair of the node's options is compared
with it over all the standard test colours: in range, near black, above 1 up to
1000, negatives and primaries. Nothing is clipped, so every value is compared.

The rest pins the contract in modules/colorspace.py's docstring: alpha copied
bit for bit, float32 output, the accepted shapes, NaN and Inf never replaced by
a finite value and never leaking into another pixel, Raw and same-space
conversions bit for bit, and no IS_CHANGED.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
import torch
from harness import assert_bit_exact, colour_reference, colours, import_pack, import_reference, reference_convert

# Where the reference value is at most 1 in magnitude: absolute error. Elsewhere:
# error relative to the reference value.
ABS_TOL, REL_TOL = 1e-4, 5e-4

# The node's options in UI order. Saved workflows store them by name, so the
# existing strings never change; the two Rec.1886 entries follow their Linear
# siblings.
OPTIONS = [
    "ACES2065-1", "ACEScg", "ACEScct", "ACEScc",
    "sRGB", "sRGB Linear", "Rec.709", "Rec.709 Linear", "Rec.709 Display (Rec.1886)",
    "Display P3", "Display P3 Linear", "Rec.2020", "Rec.2020 Linear", "Rec.2020 Display (Rec.1886)",
    "Adobe RGB", "Adobe RGB Linear", "Raw",
]  # fmt: skip

PAIRS = [(src, dst) for src in OPTIONS for dst in OPTIONS if src != dst]
ALL_PAIRS = [(src, dst) for src in OPTIONS for dst in OPTIONS]
IDENTITY_PAIRS = [
    *((name, name) for name in OPTIONS),
    *(("Raw", name) for name in OPTIONS if name != "Raw"),
    *((name, "Raw") for name in OPTIONS if name != "Raw"),
    # Two names for one space.
    ("sRGB Linear", "Rec.709 Linear"),
    ("Rec.709 Linear", "sRGB Linear"),
]

# Pairs whose reference_convert result is wrong, and the node right, because of
# OCIO's fast approximation of pow, log and exp (OPTIMIZATION_FAST_LOG_EXP_POW,
# part of the default CPU processor that reference_convert uses; about 2.5e-5
# relative error). For these pairs the test compares with the same OCIO
# conversion computed with exact pow instead, at the same tolerances. Measured
# with OCIO 2.6.0 and studio config v5.0.0; "exact" is OCIO with exact pow.
#
# ACEScct code values above about 7.86 decode past the float32 range to +inf.
# The fast pow then encodes +-inf as a finite value; exact pow and the node
# keep it non-finite. Errors on finite colours are within tolerance.
# Rec.2020 Display -> sRGB and Adobe RGB: in-range colours, where the fast-pow
# error is amplified by matrix cancellation (and by the slope 12.92 of the sRGB
# toe) past the 1e-4 tolerance.
REFERENCE_FAST_POW_WRONG = {
    ("ACEScct", "sRGB"): "(10, 0, 0): default (1.197e16, -inf, -inf), exact and node (inf, -inf, -inf); 6 colours",
    ("ACEScct", "Display P3"): "(10, 0, 0): default (1.197e16, -inf, -inf), exact and node (inf, -inf, -inf); 6 colours",
    ("ACEScct", "Rec.709"): "(10, 0, 0): default (2.401e17, -inf, -inf), exact and node (inf, -inf, -inf); 6 colours",
    ("ACEScct", "Adobe RGB"): "(10, 0, 0): default (3.317e17, -inf, -inf), exact and node (inf, -inf, -inf); 6 colours",
    ("ACEScct", "Rec.709 Display (Rec.1886)"): "(16, 16, 16): default (-0, -0, -0), exact and node NaN; 16 colours",
    ("ACEScct", "Rec.2020 Display (Rec.1886)"): "(16, 16, 16): default (-0, -0, -0), exact and node NaN; 16 colours",
    ("Rec.2020 Display (Rec.1886)", "sRGB"): (
        "(0.6432, 0.9838, 0.7205): default R -0.289765, exact -0.289947 (1.82e-4 apart); node within 6e-7 of exact"
    ),
    ("Rec.2020 Display (Rec.1886)", "Adobe RGB"): (
        "(0.3393, 0.8824, 0.5646): default R 0.009381, exact 0.009530 (1.49e-4 apart); node within 1.5e-6 of exact"
    ),
}

# Special float32 values, as bit patterns, for the bit-exact tests.
SPECIAL_BITS = [
    0x00000000,  # 0
    0x80000000,  # -0
    0x3F800000,  # 1
    0x3F000000,  # 0.5
    0x3E800000,  # 0.25
    0xBF800000,  # -1
    0x447A0000,  # 1000
    0x477FE000,  # 65504
    0x00000001,  # smallest denormal
    0x007FFFFF,  # largest denormal
    0x7F800000,  # +inf
    0xFF800000,  # -inf
    0x7FC00000,  # NaN
    0x7FC00123,  # NaN with a payload
    0xFFC00000,  # negative NaN
]
SPECIAL = np.array(SPECIAL_BITS, dtype=np.uint32).view(np.float32)


def _node():
    return import_pack("modules.colorspace").ColorspaceNode


def _convert(pixels, src: str, dst: str) -> torch.Tensor:
    """Run the node on pixels shaped (N, C) as one image row; returns the output tensor, (1, 1, N, C)."""
    images = torch.from_numpy(np.ascontiguousarray(pixels)[None, None])
    (out,) = _node()().convert_colorspace(images, src, dst)
    return out


def _rgb(pixels, src: str, dst: str) -> np.ndarray:
    return _convert(pixels, src, dst).numpy().reshape(-1, np.shape(pixels)[-1])


def _ids(pairs) -> list[str]:
    return [f"{src} -> {dst}" for src, dst in pairs]


def _use_exact_pow(monkeypatch) -> None:
    """Make reference_convert use OCIO with exact pow, log and exp (see REFERENCE_FAST_POW_WRONG)."""
    ocio = import_reference("PyOpenColorIO")
    flags = ocio.OptimizationFlags(ocio.OPTIMIZATION_DEFAULT & ~ocio.OPTIMIZATION_FAST_LOG_EXP_POW)

    def processor(src: str, dst: str):
        conversion = colour_reference._ocio_config().getProcessor(src, dst)
        return conversion.getOptimizedCPUProcessor(ocio.BIT_DEPTH_F32, ocio.BIT_DEPTH_F32, flags)

    monkeypatch.setattr(colour_reference, "_ocio_processor", processor)


def _mismatches(got: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Per value: True where ``got`` is outside tolerance of ``expected``.

    Where the expected value is NaN or infinite, got must be non-finite too;
    otherwise got must be finite and within ABS_TOL (|expected| <= 1) or
    REL_TOL relative (|expected| > 1).
    """
    with np.errstate(invalid="ignore", over="ignore"):
        expected_finite = np.isfinite(expected)
        error = np.abs(got - expected)
        limit = np.where(np.abs(expected) <= 1, ABS_TOL, REL_TOL * np.abs(expected))
        within = error <= limit  # False where either side is non-finite
    return np.where(expected_finite, ~within, np.isfinite(got))


def _describe(rgb, got, expected, bad) -> str:
    rows = np.unique(np.argwhere(bad)[:, 0])
    with np.errstate(invalid="ignore"):
        finite = np.isfinite(expected) & np.isfinite(got)
        small = finite & (np.abs(expected) <= 1)
        error = np.abs(got - expected)
        worst_abs = error[small].max(initial=0.0)
        worst_rel = (error / np.abs(expected))[finite & ~small].max(initial=0.0)
    lines = [
        f"{bad.sum()} values in {len(rows)} colours out of tolerance; "
        f"worst abs {worst_abs:.2e} (limit {ABS_TOL:.0e}), worst rel {worst_rel:.2e} (limit {REL_TOL:.0e})"
    ]
    lines += [f"  {rgb[row]} gave {got[row]}, reference {expected[row]}" for row in rows[:5]]
    return "\n".join(lines)


def test_options_and_interface():
    ColorspaceNode = _node()
    assert ColorspaceNode.available_colorspaces == OPTIONS
    required = ColorspaceNode.INPUT_TYPES()["required"]
    assert list(required) == ["images", "from_colorspace", "to_colorspace"]
    assert required["images"] == ("IMAGE",)
    assert required["from_colorspace"] == (OPTIONS,)
    assert required["to_colorspace"] == (OPTIONS,)
    assert ColorspaceNode.RETURN_TYPES == ("IMAGE",)
    assert ColorspaceNode.FUNCTION == "convert_colorspace"


@pytest.mark.parametrize(("src", "dst"), PAIRS, ids=_ids(PAIRS))
def test_pair_matches_reference(monkeypatch, src, dst):
    if (src, dst) in REFERENCE_FAST_POW_WRONG:
        _use_exact_pow(monkeypatch)
    rgb = colours()
    expected = reference_convert(src, dst, rgb)

    got = _rgb(rgb, src, dst).astype(np.float64)

    bad = _mismatches(got, expected)
    assert not bad.any(), _describe(rgb, got, expected, bad)


@pytest.mark.parametrize(("src", "dst"), list(REFERENCE_FAST_POW_WRONG), ids=_ids(REFERENCE_FAST_POW_WRONG))
def test_fast_pow_exception_is_still_needed(src, dst):
    """Each pair in REFERENCE_FAST_POW_WRONG still fails against the default reference; drop it when not."""
    rgb = colours()
    got = _rgb(rgb, src, dst).astype(np.float64)
    assert _mismatches(got, reference_convert(src, dst, rgb)).any()


def test_display_reference_is_colourimetric():
    """The Rec.1886 references are a pure 2.4 power with negatives mirrored: no tone mapping, no clamp.

    OCIO reaches a display colourspace through the config's default view
    transform; this fails if that ever becomes a tone-mapping one.
    """
    linear = colours()
    for name in ("Rec.709", "Rec.2020"):
        got = reference_convert(f"{name} Linear", f"{name} Display (Rec.1886)", linear)
        expected = np.copysign(np.abs(linear.astype(np.float64)) ** (1 / 2.4), linear)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-6, err_msg=name)


def test_never_clips():
    # The audit's C2 examples: OCIO gives these; the node used to clip them.
    np.testing.assert_allclose(_rgb(np.float32([[16, 16, 16]]), "ACEScg", "sRGB"), [[3.294] * 3], atol=1e-3)
    np.testing.assert_allclose(
        _rgb(np.float32([[0, 1, 0]]), "ACEScg", "sRGB Linear"), [[-0.622, 1.141, -0.129]], atol=1e-3
    )


@pytest.mark.parametrize(("src", "dst"), ALL_PAIRS, ids=_ids(ALL_PAIRS))
def test_alpha_is_copied_bit_for_bit(src, dst):
    rgb = colours()
    alpha = np.resize(SPECIAL, len(rgb))
    rgba = np.concatenate([rgb, alpha[:, None]], axis=1)

    out = _rgb(rgba, src, dst)

    assert_bit_exact(out[:, 3], alpha, "alpha")
    assert_bit_exact(out[:, :3], _rgb(rgb, src, dst), "RGB of RGBA against RGB alone")


@pytest.mark.parametrize(("src", "dst"), ALL_PAIRS, ids=_ids(ALL_PAIRS))
def test_output_is_float32_for_every_input_dtype(src, dst):
    for dtype in (np.float16, np.float32, np.float64):
        pixels = colours().astype(dtype)
        out = _convert(pixels, src, dst)
        assert out.dtype == torch.float32, f"{dtype.__name__} input gave {out.dtype}"
        # Every value is exact in float32, so the input dtype must not change the result.
        assert_bit_exact(out, _convert(pixels.astype(np.float32), src, dst), f"{dtype.__name__} input")


@pytest.mark.parametrize(
    "shape",
    [(1, 4, 4, 1), (1, 4, 4, 2), (2, 4, 4, 5), (1, 4, 4), (4, 4, 3), (1, 1, 4, 4, 3)],
    ids=["1 channel", "2 channels", "5 channels", "mask", "no batch axis", "5-D"],
)
@pytest.mark.parametrize(("src", "dst"), [("ACEScg", "sRGB"), ("Raw", "ACEScg"), ("sRGB", "sRGB")])
def test_unsupported_shapes_raise(shape, src, dst):
    images = torch.zeros(shape, dtype=torch.float32)
    with pytest.raises(ValueError, match=re.escape(str(list(shape)))):
        _node()().convert_colorspace(images, src, dst)


def test_unknown_option_raises():
    images = torch.zeros((1, 2, 2, 3))
    with pytest.raises(ValueError, match="Rec.601"):
        _node()().convert_colorspace(images, "Rec.601", "sRGB")


def test_internal_errors_propagate(monkeypatch):
    colorspace = import_pack("modules.colorspace")

    def broken(*args):
        raise RuntimeError("broken step")

    monkeypatch.setattr(colorspace, "_convert_rgb", broken)
    with pytest.raises(RuntimeError, match="broken step"):
        colorspace.ColorspaceNode().convert_colorspace(torch.zeros((1, 2, 2, 3)), "ACEScg", "sRGB")


@pytest.mark.parametrize(("src", "dst"), IDENTITY_PAIRS, ids=_ids(IDENTITY_PAIRS))
@pytest.mark.parametrize("channels", [3, 4])
def test_raw_and_same_space_return_input_bit_for_bit(src, dst, channels):
    values = np.concatenate([SPECIAL, colours().ravel()])
    pixels = np.resize(values, (len(values), channels)).astype(np.float32)
    assert_bit_exact(_convert(pixels, src, dst), pixels[None, None], f"{src} -> {dst}")


@pytest.mark.parametrize("other", [name for name in OPTIONS if name != "Raw"])
def test_shared_primaries_are_exact(other):
    """sRGB Linear and Rec.709 Linear are one space: either name gives the same bits (defect C9)."""
    rgb = colours()
    assert_bit_exact(_rgb(rgb, other, "sRGB Linear"), _rgb(rgb, other, "Rec.709 Linear"), f"{other} -> linear")
    assert_bit_exact(_rgb(rgb, "sRGB Linear", other), _rgb(rgb, "Rec.709 Linear", other), f"linear -> {other}")


@pytest.mark.parametrize(("src", "dst"), PAIRS, ids=_ids(PAIRS))
def test_non_finite_channels_stay_non_finite(src, dst):
    """NaN, +inf and -inf in any channel never come out finite in that channel (defect C3)."""
    pixels = []
    for channel in range(3):
        for value in (np.nan, np.inf, -np.inf):
            pixel = [0.18, 0.5, 0.8]
            pixel[channel] = value
            pixels.append(pixel)
    pixels = np.float32(pixels)

    out = _rgb(pixels, src, dst)

    replaced = ~np.isfinite(pixels) & np.isfinite(out)
    assert not replaced.any(), f"inputs {pixels[replaced.any(axis=1)]} gave {out[replaced.any(axis=1)]}"


@pytest.mark.parametrize(("src", "dst"), ALL_PAIRS, ids=_ids(ALL_PAIRS))
def test_non_finite_pixel_leaves_its_neighbours_alone(src, dst):
    finite = colours()
    bad = np.float32([[np.nan, 0.5, 0.5], [np.inf, 0.5, 0.5], [-np.inf, np.nan, np.inf]])
    # Every finite pixel sits beside a non-finite one.
    mixed = np.empty((2 * len(finite), 3), dtype=np.float32)
    mixed[0::2] = finite
    mixed[1::2] = np.resize(bad, (len(finite), 3))

    out = _rgb(mixed, src, dst)

    assert_bit_exact(out[0::2], _rgb(finite, src, dst), "finite pixels beside NaN and inf")


def test_is_changed_is_absent():
    # ComfyUI then caches on the inputs; the conversion is a pure function of them (defect C10).
    assert not hasattr(_node(), "IS_CHANGED")


def test_matrices_match_studio_config():
    """The primaries and Bradford adaptation give the studio config's own matrices (defects C4, C9)."""
    ocio = import_reference("PyOpenColorIO")
    colorspace = import_pack("modules.colorspace")
    config = ocio.Config.CreateFromFile(colour_reference.OCIO_CONFIG)
    gamut = {name: colorspace.COLOURSPACES[name][0] for name in ("ACES2065-1", "ACEScg")}
    for option, ocio_name in [
        ("sRGB Linear", "Linear Rec.709 (sRGB)"),
        ("Display P3 Linear", "Linear P3-D65"),
        ("Rec.2020 Linear", "Linear Rec.2020"),
        ("Adobe RGB Linear", "Linear AdobeRGB"),
    ]:
        transform = config.getColorSpace(ocio_name).getTransform(ocio.COLORSPACE_DIR_FROM_REFERENCE)
        (matrix,) = [step for step in transform if isinstance(step, ocio.MatrixTransform)]
        expected = np.array(matrix.getMatrix()).reshape(4, 4)[:3, :3]
        got = colorspace.rgb_to_rgb_matrix(gamut["ACES2065-1"], colorspace.COLOURSPACES[option][0])
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12, err_msg=f"ACES2065-1 -> {option}")
    (matrix,) = config.getProcessor("ACEScg", "ACES2065-1").createGroupTransform()
    expected = np.array(matrix.getMatrix()).reshape(4, 4)[:3, :3]
    got = colorspace.rgb_to_rgb_matrix(gamut["ACEScg"], gamut["ACES2065-1"])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12, err_msg="ACEScg -> ACES2065-1")


# The ACEScc and BT.2020 curves in reference_convert come from colour-science,
# which the node could also use, so the two tests below check the node against
# the published formulas instead, written out here. ACEScc and ACEScg share
# primaries, as do Rec.2020 and Rec.2020 Linear, so each conversion is the
# curve alone.


def test_acescc_curve_matches_specification():
    """Academy S-2014-003, "ACEScc - A Logarithmic Encoding of ACES Data", sections 4.4 and 4.5."""
    half_max = 65504.0  # the largest half-float value, where the spec saturates its decoding

    def encode(lin):  # lin_AP1 -> ACEScc
        if lin <= 0:
            return (math.log2(2**-16) + 9.72) / 17.52
        if lin < 2**-15:
            return (math.log2(2**-16 + lin * 0.5) + 9.72) / 17.52
        return (math.log2(lin) + 9.72) / 17.52

    def decode(acescc):  # ACEScc -> lin_AP1
        if acescc < (9.72 - 15) / 17.52:
            return (2 ** (acescc * 17.52 - 9.72) - 2**-16) * 2
        if acescc < (math.log2(half_max) + 9.72) / 17.52:
            return 2 ** (acescc * 17.52 - 9.72)
        return half_max

    linear = np.float32([-1, -1e-3, 0, 1e-9, 1e-6, 2**-16, 2**-15 * 0.999, 2**-15, 1e-3, 0.18, 1, 16, 100, 65504, 1e6])
    codes = np.float32([-1, -0.5, -0.3584474886, -0.3013698630, -0.3, 0, 0.18, 0.4135884, 1, 1.4679964, 1.5, 3])

    encoded = _rgb(np.repeat(linear[:, None], 3, axis=1), "ACEScg", "ACEScc")[:, 0]
    decoded = _rgb(np.repeat(codes[:, None], 3, axis=1), "ACEScc", "ACEScg")[:, 0]

    np.testing.assert_allclose(encoded, [encode(float(v)) for v in linear], rtol=1e-6, atol=2e-7)
    np.testing.assert_allclose(decoded, [decode(float(v)) for v in codes], rtol=1e-6, atol=2e-7)


def test_bt2020_curve_matches_specification():
    """ITU-R BT.2020-2 (10/2015), Table 4, opto-electronic transfer characteristic.

    E' = 4.5 E for 0 <= E < beta, and alpha E^0.45 - (alpha - 1) for beta <= E <= 1.
    alpha and beta make the two segments meet in value and slope:
        alpha beta^0.45 - (alpha - 1) = 4.5 beta  and  0.45 alpha beta^-0.55 = 4.5,
    whose solution is alpha = 1.09929682680944, beta = 0.018053968510807 (the
    spec rounds them to 1.099, 0.018 for 10-bit and 1.0993, 0.0181 for 12-bit
    systems). The test solves the two equations itself.
    """
    # Slope: alpha = 10 beta^0.55. Value: 5.5 beta - 10 beta^0.55 + 1 = 0, which
    # has one root in (0.01, 0.03); bisect for it.
    low, high = 0.01, 0.03
    for _ in range(200):
        beta = (low + high) / 2
        low, high = (beta, high) if 5.5 * beta - 10 * beta**0.55 + 1 > 0 else (low, beta)
    alpha = 10 * beta**0.55
    assert alpha == pytest.approx(1.09929682680944, abs=1e-12)
    assert beta == pytest.approx(0.018053968510807, abs=1e-14)

    def oetf(e):
        return 4.5 * e if e < beta else alpha * e**0.45 - (alpha - 1)

    def oetf_inverse(e_prime):
        return e_prime / 4.5 if e_prime < 4.5 * beta else ((e_prime + alpha - 1) / alpha) ** (1 / 0.45)

    signal = np.float32(np.concatenate([np.linspace(0, 1, 257), [beta * 0.999, beta, beta * 1.001, 0.18]]))

    encoded = _rgb(np.repeat(signal[:, None], 3, axis=1), "Rec.2020 Linear", "Rec.2020")[:, 0]
    decoded = _rgb(np.repeat(signal[:, None], 3, axis=1), "Rec.2020", "Rec.2020 Linear")[:, 0]

    np.testing.assert_allclose(encoded, [oetf(float(v)) for v in signal], rtol=1e-6, atol=2e-7)
    np.testing.assert_allclose(decoded, [oetf_inverse(float(v)) for v in signal], rtol=1e-6, atol=2e-7)
