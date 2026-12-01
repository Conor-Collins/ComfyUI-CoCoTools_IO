"""Reference results for the Colorspace node, from OpenColorIO's ACES studio config.

``reference_convert(src, dst, rgb)`` converts between two names from the
node's list (``ColorspaceNode.available_colorspaces``) and returns what the
built-in studio config gives. The T21 audit measured the node against the same
config (studio-config-v5.0.0_aces-v2.1_ocio-v2.6, which uses the Bradford CAT
between the ACES white and D65).

``TEST_COLOURS`` is the standard set of RGB test values, by group.
"""

from __future__ import annotations

import functools

import numpy as np

from .refs import import_reference

OCIO_CONFIG = "ocio://studio-config-latest"

# Node option -> (studio-config colourspace, transfer curve applied outside OCIO).
#
# Two names need a curve outside OCIO:
# - "ACEScc": OCIO's ACEScc transform is the ACES CTL, which clamps negative
#   ACES2065-1 values to 0 before encoding. The node and colour-science encode
#   without that clamp, so the audit took ACEScc from colour-science with the
#   Bradford CAT. ACEScc is the ACEScg (AP1) primaries with the ACEScc log curve,
#   so this table does the same thing in two steps: colour-science's ACEScc
#   curve, and OCIO's ACEScg conversion, which uses Bradford. That matches the
#   audit's numbers to 1e-6, except for ACEScc with sRGB or Rec.709 on the other
#   side (up to 2.5e-4): there the audit's colour-science path also used
#   colour-science's sRGB matrix (defect C9) and the ITU BT.709 curve, where
#   this uses OCIO, as for every other pair.
#   The curve half comes from the same colour-science functions the node
#   calls, so it does not check the node's ACEScc curve independently; the
#   published ACEScc value of 0.18 in test_harness.py does.
# - "Rec.2020": the studio config has no encoded Rec.2020 scene space. The audit
#   used Linear Rec.2020 with the BT.2020 OETF. Whether the node should use
#   that OETF or a 2.4 display gamma is open (defect C5).
COLOURSPACES: dict[str, tuple[str, str | None]] = {
    "ACES2065-1": ("ACES2065-1", None),
    "ACEScg": ("ACEScg", None),
    "ACEScct": ("ACEScct", None),
    "ACEScc": ("ACEScg", "ACEScc"),
    "sRGB": ("sRGB Encoded Rec.709 (sRGB)", None),
    "sRGB Linear": ("Linear Rec.709 (sRGB)", None),
    "Rec.709": ("Camera Rec.709", None),  # BT.709 camera OETF
    "Rec.709 Linear": ("Linear Rec.709 (sRGB)", None),
    "Display P3": ("sRGB Encoded P3-D65", None),
    "Display P3 Linear": ("Linear P3-D65", None),
    "Rec.2020": ("Linear Rec.2020", "BT.2020 OETF"),
    "Rec.2020 Linear": ("Linear Rec.2020", None),
    "Adobe RGB": ("Gamma 2.2 Encoded AdobeRGB", None),  # exponent 563/256
    "Adobe RGB Linear": ("Linear AdobeRGB", None),
    "Raw": ("Raw", None),  # data: no conversion to or from it
}


def _curves(name: str):
    """(decode, encode) for a curve in COLOURSPACES, from colour-science."""
    models = import_reference("colour").models
    precise = models.rgb.transfer_functions.itur_bt_2020.CONSTANTS_BT2020_PRECISE
    if name == "ACEScc":
        return models.log_decoding_ACEScc, models.log_encoding_ACEScc
    if name == "BT.2020 OETF":
        return (
            lambda v: models.oetf_inverse_BT2020(v, constants=precise),
            lambda v: models.oetf_BT2020(v, constants=precise),
        )
    raise KeyError(name)


def _quiet_curve():
    # colour-science's piecewise curves compute every branch with np.where, so
    # the branch a value does not take can warn (log2 of a negative, overflow).
    # The result is right; the warnings are noise.
    return np.errstate(divide="ignore", invalid="ignore", over="ignore")


@functools.cache
def _ocio_config():
    ocio = import_reference("PyOpenColorIO")
    return ocio.Config.CreateFromFile(OCIO_CONFIG)


@functools.cache
def _ocio_processor(src: str, dst: str):
    return _ocio_config().getProcessor(src, dst).getDefaultCPUProcessor()


def reference_convert(src: str, dst: str, rgb) -> np.ndarray:
    """Convert ``rgb`` (any shape ending in 3) from node option ``src`` to ``dst``.

    Returns float64. Nothing is clipped. OCIO computes in float32.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.shape[-1] != 3:
        raise ValueError(f"expected RGB values in the last axis, got shape {rgb.shape}")
    src_space, src_curve = COLOURSPACES[src]
    dst_space, dst_curve = COLOURSPACES[dst]
    _ocio_config()  # skip or fail here when OpenColorIO is missing
    # OCIO does no conversion when either side is data ("Raw"). The curves
    # applied outside OCIO follow the same rule.
    if src == dst or "Raw" in (src_space, dst_space):
        return rgb.copy()
    if src_curve:
        with _quiet_curve():
            rgb = _curves(src_curve)[0](rgb)
    flat = np.ascontiguousarray(rgb.reshape(-1, 3), dtype=np.float32)
    if src_space != dst_space:
        _ocio_processor(src_space, dst_space).applyRGB(flat)
    out = flat.astype(np.float64).reshape(rgb.shape)
    if dst_curve:
        with _quiet_curve():
            out = _curves(dst_curve)[1](out)
    return np.asarray(out, dtype=np.float64)


def _greys(values) -> np.ndarray:
    return np.repeat(np.asarray(values, dtype=np.float64)[:, None], 3, axis=1)


_HUES = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float64)

# Each group is an (N, 3) float32 array.
TEST_COLOURS: dict[str, np.ndarray] = {
    # 0 to 1 in steps of 1/16, so exact 0 and 1 are in it.
    "grey_ramp": _greys(np.linspace(0.0, 1.0, 17)),
    "near_black": _greys([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 2e-3, 5e-3]),
    # Linear and encoded breakpoints of the sRGB, BT.709 and ACEScct curves.
    "curve_breakpoints": _greys([0.0031308, 0.04045, 0.018, 0.081, 0.0078125, 0.155251141552511]),
    "above_one": np.concatenate(
        [_greys([1.0001, 1.5, 2.0, 4.0, 16.0, 65.0, 100.0, 1000.0]), _HUES * 10.0, _HUES * 100.0]
    ),
    "negative": np.concatenate(
        [
            _greys([-1.0, -0.1, -1e-4]),
            np.array([[-0.5, 0.2, 0.8], [0.9, -0.05, 0.1], [0.3, 0.6, -0.2], [-0.02, -0.01, 1.2]]),
        ]
    ),
    # Saturated primaries and secondaries at 1 and 0.18 (above 1: see above_one).
    "primaries": np.concatenate([_HUES, _HUES * 0.18]),
    "random_in_range": np.random.default_rng(21).uniform(0.0, 1.0, (256, 3)),
}
TEST_COLOURS = {name: values.astype(np.float32) for name, values in TEST_COLOURS.items()}


def colours(*groups: str) -> np.ndarray:
    """The named groups of TEST_COLOURS stacked into one (N, 3) float32 array; all groups if none given."""
    return np.concatenate([TEST_COLOURS[name] for name in (groups or TEST_COLOURS)])
