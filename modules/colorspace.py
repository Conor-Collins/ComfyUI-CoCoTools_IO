"""CoCo Colorspace: convert IMAGE pixels between the colourspaces in its list.

Correct, for this node, means the result OpenColorIO 2.6 gives with its built-in
ACES studio config; tests/test_colorspace.py checks every pair against it. OCIO
is not a dependency. Each option is a set of primaries with a white point plus
a transfer curve, and the conversion is three steps in numpy:

1. Decode the source curve to linear. The linear values are held in float32,
   as OCIO and ComfyUI's IMAGE hold them, so a code value that decodes past
   the float32 range (ACEScct above about 7.9) becomes inf, as it does in OCIO.
2. Apply one 3x3 matrix between the two sets of primaries, built from their
   chromaticities, with the Bradford transform between the ACES white and D65
   (as the studio config does). Spaces that share primaries skip this step.
3. Encode the target curve.

Pixel contract:
- The input is an IMAGE, [batch, height, width, 3 or 4]. Any other shape raises
  ValueError. A fourth channel (alpha) is copied unchanged.
- The output is float32 whatever the input dtype.
- Nothing is clipped: values above 1 and below 0 come out as the reference
  gives them. ACEScc's own curve maps every negative to one code value and
  decodes to at most 65504, as its specification (S-2014-003) says.
- NaN and +-Inf are never replaced by a finite value. A non-finite channel can
  make the rest of its pixel non-finite, because the matrix mixes channels; it
  never changes another pixel.
- "Raw" on either side, a space to itself, and two names for the same space
  (sRGB Linear and Rec.709 Linear) return the input unchanged, bit for bit.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch

# Import centralized logging setup
try:
    from ..utils.debug_utils import setup_logging

    setup_logging()
except ImportError:
    logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

Curve = Callable[[np.ndarray], np.ndarray]


class Gamut(NamedTuple):
    """RGB primaries and white point, as CIE 1931 xy chromaticities."""

    red: tuple[float, float]
    green: tuple[float, float]
    blue: tuple[float, float]
    white: tuple[float, float]


class TransferCurve(NamedTuple):
    decode: Curve  # encoded -> linear
    encode: Curve  # linear -> encoded


ACES_WHITE = (0.32168, 0.33767)  # SMPTE ST 2065-1
D65 = (0.3127, 0.3290)

AP0 = Gamut((0.7347, 0.2653), (0.0, 1.0), (0.0001, -0.0770), ACES_WHITE)  # ACES2065-1, SMPTE ST 2065-1
AP1 = Gamut((0.713, 0.293), (0.165, 0.830), (0.128, 0.044), ACES_WHITE)  # ACEScg, ACEScc, ACEScct
REC709 = Gamut((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), D65)  # ITU-R BT.709; sRGB has the same primaries
P3_D65 = Gamut((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), D65)  # Display P3
REC2020 = Gamut((0.708, 0.292), (0.170, 0.797), (0.131, 0.046), D65)  # ITU-R BT.2020
ADOBE_RGB = Gamut((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), D65)  # Adobe RGB (1998)

# Bradford cone response matrix: the chromatic adaptation OCIO's ACES configs use.
BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)


def _xy_to_xyz(xy: tuple[float, float]) -> np.ndarray:
    x, y = xy
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def _rgb_to_xyz(gamut: Gamut) -> np.ndarray:
    primaries = np.stack([_xy_to_xyz(gamut.red), _xy_to_xyz(gamut.green), _xy_to_xyz(gamut.blue)], axis=1)
    return primaries * np.linalg.solve(primaries, _xy_to_xyz(gamut.white))


def _bradford(src_white: tuple[float, float], dst_white: tuple[float, float]) -> np.ndarray:
    if src_white == dst_white:
        return np.eye(3)
    gain = (BRADFORD @ _xy_to_xyz(dst_white)) / (BRADFORD @ _xy_to_xyz(src_white))
    return np.linalg.solve(BRADFORD, gain[:, None] * BRADFORD)


@functools.cache
def rgb_to_rgb_matrix(src: Gamut, dst: Gamut) -> np.ndarray:
    """The 3x3 matrix taking linear RGB in ``src`` to linear RGB in ``dst``."""
    return np.linalg.solve(_rgb_to_xyz(dst), _bradford(src.white, dst.white) @ _rgb_to_xyz(src))


# Transfer curves. Each takes and returns float64 arrays; the code is written so
# that NaN stays NaN and no branch a value does not take can warn.


def _exponent_with_linear(gamma: float, offset: float) -> TransferCurve:
    """A power curve with a linear toe, joined so that value and slope are continuous.

    This is OCIO's ExponentWithLinearTransform (the "moncurve"), which the
    studio config uses for sRGB and Camera Rec.709. The toe continues below 0,
    so negatives stay negative.
    """
    encoded_break = offset / (gamma - 1.0)
    linear_break = ((encoded_break + offset) / (1.0 + offset)) ** gamma
    slope = encoded_break / linear_break

    def decode(v):
        power = ((np.maximum(v, encoded_break) + offset) / (1.0 + offset)) ** gamma
        return np.where(v <= encoded_break, v / slope, power)

    def encode(lin):
        power = (1.0 + offset) * np.maximum(lin, linear_break) ** (1.0 / gamma) - offset
        return np.where(lin <= linear_break, lin * slope, power)

    return TransferCurve(decode, encode)


def _mirrored_power(gamma: float) -> TransferCurve:
    """A pure power curve, mirrored for negatives (OCIO's ``MIRROR NEGS`` display transforms)."""
    return TransferCurve(
        decode=lambda v: np.copysign(np.abs(v) ** gamma, v),
        encode=lambda lin: np.copysign(np.abs(lin) ** (1.0 / gamma), lin),
    )


def _pass_through_power(gamma: float) -> TransferCurve:
    """A pure power curve that leaves negatives unchanged (OCIO's ExponentTransform ``pass_thru``)."""
    return TransferCurve(
        decode=lambda v: np.where(v < 0, v, np.abs(v) ** gamma),
        encode=lambda lin: np.where(lin < 0, lin, np.abs(lin) ** (1.0 / gamma)),
    )


# ACEScct, Academy S-2016-001.
ACESCCT_X_BRK = 0.0078125
ACESCCT_Y_BRK = 0.155251141552511
ACESCCT_A = 10.5402377416545
ACESCCT_B = 0.0729055341958355


def _acescct_decode(v):
    log = np.exp2(np.maximum(v, ACESCCT_Y_BRK) * 17.52 - 9.72)
    return np.where(v <= ACESCCT_Y_BRK, (v - ACESCCT_B) / ACESCCT_A, log)


def _acescct_encode(lin):
    log = (np.log2(np.maximum(lin, ACESCCT_X_BRK)) + 9.72) / 17.52
    return np.where(lin <= ACESCCT_X_BRK, ACESCCT_A * lin + ACESCCT_B, log)


# ACEScc, Academy S-2014-003.
HALF_MAX = 65504.0


def _acescc_decode(v):
    lin = np.exp2(v * 17.52 - 9.72)
    lin = np.where(v < (9.72 - 15.0) / 17.52, (lin - 2.0**-16) * 2.0, lin)
    return np.where(v >= (np.log2(HALF_MAX) + 9.72) / 17.52, HALF_MAX, lin)


def _acescc_encode(lin):
    # The spec's first case, lin <= 0, gives log2(2^-16): the toe formula at 0.
    toe = (np.log2(2.0**-16 + np.maximum(lin, 0.0) * 0.5) + 9.72) / 17.52
    log = (np.log2(np.maximum(lin, 2.0**-15)) + 9.72) / 17.52
    return np.where(lin < 2.0**-15, toe, log)


# BT.2020 camera OETF, ITU-R BT.2020-2 Table 4, with the precise constants that
# make the two segments meet with the same value and slope.
BT2020_ALPHA = 1.09929682680944
BT2020_BETA = 0.018053968510807


def _bt2020_decode(v):
    encoded_break = 4.5 * BT2020_BETA
    power = ((np.maximum(v, encoded_break) + (BT2020_ALPHA - 1.0)) / BT2020_ALPHA) ** (1.0 / 0.45)
    return np.where(v < encoded_break, v / 4.5, power)


def _bt2020_encode(lin):
    power = BT2020_ALPHA * np.maximum(lin, BT2020_BETA) ** 0.45 - (BT2020_ALPHA - 1.0)
    return np.where(lin < BT2020_BETA, 4.5 * lin, power)


SRGB_CURVE = _exponent_with_linear(2.4, 0.055)  # IEC 61966-2-1 as OCIO's sRGB
CAMERA_REC709_CURVE = _exponent_with_linear(1.0 / 0.45, 0.099)  # BT.709 OETF as OCIO's Camera Rec.709
REC1886_CURVE = _mirrored_power(2.4)  # ITU-R BT.1886 with black at 0
BT2020_CURVE = TransferCurve(_bt2020_decode, _bt2020_encode)
ADOBE_RGB_CURVE = _pass_through_power(563.0 / 256.0)  # Adobe RGB (1998) 4.3.1.2: 2.19921875
ACESCCT_CURVE = TransferCurve(_acescct_decode, _acescct_encode)
ACESCC_CURVE = TransferCurve(_acescc_decode, _acescc_encode)

RAW = "Raw"

# Node option -> (primaries, transfer curve or None for linear). The order is
# the order of the UI list; saved workflows store the option strings by name,
# so existing strings must never change. "Raw" is data: never converted.
COLOURSPACES: dict[str, tuple[Gamut, TransferCurve | None] | None] = {
    "ACES2065-1": (AP0, None),
    "ACEScg": (AP1, None),
    "ACEScct": (AP1, ACESCCT_CURVE),
    "ACEScc": (AP1, ACESCC_CURVE),
    "sRGB": (REC709, SRGB_CURVE),
    "sRGB Linear": (REC709, None),
    "Rec.709": (REC709, CAMERA_REC709_CURVE),
    "Rec.709 Linear": (REC709, None),
    "Rec.709 Display (Rec.1886)": (REC709, REC1886_CURVE),
    "Display P3": (P3_D65, SRGB_CURVE),
    "Display P3 Linear": (P3_D65, None),
    "Rec.2020": (REC2020, BT2020_CURVE),
    "Rec.2020 Linear": (REC2020, None),
    "Rec.2020 Display (Rec.1886)": (REC2020, REC1886_CURVE),
    "Adobe RGB": (ADOBE_RGB, ADOBE_RGB_CURVE),
    "Adobe RGB Linear": (ADOBE_RGB, None),
    RAW: None,
}


class ConversionSteps(NamedTuple):
    decode: Curve | None
    matrix: np.ndarray | None
    encode: Curve | None


def conversion_steps(src: str, dst: str) -> ConversionSteps | None:
    """The steps from option ``src`` to option ``dst``; None when the pixels pass through unchanged."""
    for name in (src, dst):
        if name not in COLOURSPACES:
            raise ValueError(f"unknown colourspace {name!r}; the options are {list(COLOURSPACES)}")
    if src == dst or RAW in (src, dst):
        return None
    src_gamut, src_curve = COLOURSPACES[src]
    dst_gamut, dst_curve = COLOURSPACES[dst]
    if src_gamut == dst_gamut and src_curve is dst_curve:
        return None
    return ConversionSteps(
        decode=src_curve.decode if src_curve else None,
        matrix=None if src_gamut == dst_gamut else rgb_to_rgb_matrix(src_gamut, dst_gamut),
        encode=dst_curve.encode if dst_curve else None,
    )


def _apply_curve(curve: Curve, values: np.ndarray) -> np.ndarray:
    """Apply a curve, keeping NaN and +-Inf as they are (a curve could map them to a finite value)."""
    out = curve(values)
    np.copyto(out, values, where=~np.isfinite(values))
    return out


def _convert_rgb(rgb: np.ndarray, steps: ConversionSteps) -> np.ndarray:
    """Convert float32 RGB rows, shape (N, 3); returns float64."""
    linear = rgb
    if steps.decode is not None:
        linear = _apply_curve(steps.decode, rgb.astype(np.float64)).astype(np.float32)
    values = linear.astype(np.float64)
    if steps.matrix is not None:
        values = values @ steps.matrix.T
    if steps.encode is not None:
        values = _apply_curve(steps.encode, values)
    return values


# Pixels converted at a time, to bound the float64 working memory (about 24 MB per array).
CHUNK_PIXELS = 1 << 20


def convert_pixels(pixels: np.ndarray, steps: ConversionSteps) -> np.ndarray:
    """Convert float32 pixels with 3 or 4 channels in the last axis; a fourth is copied unchanged."""
    flat = pixels.reshape(-1, pixels.shape[-1])
    out = np.empty(flat.shape, dtype=np.float32)
    out[:, 3:] = flat[:, 3:]
    # inf - inf in the matrix, and overflow in a decode or the cast to float32,
    # are expected; they are how NaN and inf propagate.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, len(flat), CHUNK_PIXELS):
            rows = slice(start, start + CHUNK_PIXELS)
            out[rows, :3] = _convert_rgb(flat[rows, :3], steps)
    return out.reshape(pixels.shape)


def check_image_shape(images: torch.Tensor) -> None:
    if images.ndim != 4 or images.shape[-1] not in (3, 4):
        raise ValueError(
            "Colorspace conversion needs an IMAGE of shape [batch, height, width, channels] "
            f"with 3 (RGB) or 4 (RGBA) channels; got shape {list(images.shape)}"
        )


class ColorspaceNode:
    """Convert images between colourspaces; see the module docstring for the rules."""

    available_colorspaces = list(COLOURSPACES)

    @classmethod
    def INPUT_TYPES(cls):
        """Define input types."""
        return {
            "required": {
                "images": ("IMAGE",),
                "from_colorspace": (cls.available_colorspaces,),
                "to_colorspace": (cls.available_colorspaces,),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "convert_colorspace"
    CATEGORY = "COCO Tools/Processing"

    def convert_colorspace(self, images: torch.Tensor, from_colorspace: str, to_colorspace: str) -> tuple[torch.Tensor]:
        """Convert ``images`` [B, H, W, 3 or 4] from one option to another; returns float32."""
        steps = conversion_steps(from_colorspace, to_colorspace)
        check_image_shape(images)
        logger.debug("Converting %s from %s to %s", list(images.shape), from_colorspace, to_colorspace)
        if steps is None:
            return (images.to(dtype=torch.float32),)
        pixels = images.detach().to(device="cpu", dtype=torch.float32).numpy()
        return (torch.from_numpy(convert_pixels(pixels, steps)).to(images.device),)
