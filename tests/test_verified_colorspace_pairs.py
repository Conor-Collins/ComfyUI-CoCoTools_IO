"""Colorspace pairs the T21 audit verified against OpenColorIO.

VERIFIED_PAIRS lists the cells marked ``ok`` in REPORT.md section 2 (64 of
210). Each must match ``reference_convert`` on in-range values: the test
colours in [0, 1] whose reference result is also in [0, 1], so no clipping is
involved (clipping is defect C2). The other 146 pairs fail for known defects (C2, C4,
C5, C8, C9). When a fix makes a pair match, add it here.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from harness import colours, import_pack, reference_convert

# The audit's "verified" tolerance: max absolute and max relative error. The
# relative error of a pixel is divided by its largest reference channel (at
# least 1e-4).
ABS_TOL, REL_TOL = 1e-4, 5e-4
# Pairs with encoded Rec.709 on either side get the audit's Rec.709 allowance,
# except the two with Raw, which convert nothing.
# OCIO's "Camera Rec.709" makes the BT.709 OETF continuous: its linear toe has
# slope 4.5125 below L = 0.01795, where the ITU curve (which the node follows)
# has 4.5 below L = 0.018. So reference and spec differ by up to 2.5e-4, or
# 0.28 % relative, everywhere in the toe; that is the reference, not the node.
REC709_ABS_TOL, REC709_REL_TOL = 3e-4, 4e-3
# A pair passes vacuously if no test colour is in range; require at least this many.
MIN_IN_RANGE = 20

OTHER_THAN_RAW = (
    "ACES2065-1", "ACEScg", "ACEScct", "ACEScc",
    "sRGB", "sRGB Linear", "Rec.709", "Rec.709 Linear",
    "Display P3", "Display P3 Linear", "Rec.2020", "Rec.2020 Linear",
    "Adobe RGB", "Adobe RGB Linear",
)  # fmt: skip

VERIFIED_PAIRS = [
    # ACES among themselves
    ("ACES2065-1", "ACEScg"),
    ("ACES2065-1", "ACEScct"),
    ("ACES2065-1", "ACEScc"),
    ("ACEScg", "ACES2065-1"),
    ("ACEScg", "ACEScct"),
    ("ACEScg", "ACEScc"),
    ("ACEScct", "ACES2065-1"),
    ("ACEScct", "ACEScg"),
    ("ACEScct", "ACEScc"),
    ("ACEScc", "ACES2065-1"),
    ("ACEScc", "ACEScg"),
    ("ACEScc", "ACEScct"),
    # D65 spaces
    ("sRGB", "sRGB Linear"),
    ("sRGB", "Rec.2020 Linear"),
    ("Rec.709", "Rec.709 Linear"),
    ("Rec.709", "Display P3"),
    ("Rec.709", "Display P3 Linear"),
    ("Rec.709", "Rec.2020 Linear"),
    ("Rec.709", "Adobe RGB Linear"),
    ("Rec.709 Linear", "Display P3 Linear"),
    ("Rec.709 Linear", "Rec.2020 Linear"),
    ("Rec.709 Linear", "Adobe RGB Linear"),
    ("Display P3", "Rec.709"),
    ("Display P3", "Rec.709 Linear"),
    ("Display P3", "Display P3 Linear"),
    ("Display P3", "Rec.2020 Linear"),
    ("Display P3", "Adobe RGB Linear"),
    ("Display P3 Linear", "Rec.709 Linear"),
    ("Display P3 Linear", "Rec.2020 Linear"),
    ("Display P3 Linear", "Adobe RGB Linear"),
    ("Rec.2020 Linear", "Rec.709 Linear"),
    ("Rec.2020 Linear", "Display P3 Linear"),
    ("Rec.2020 Linear", "Adobe RGB Linear"),
    ("Adobe RGB Linear", "Rec.709 Linear"),
    ("Adobe RGB Linear", "Display P3 Linear"),
    ("Adobe RGB Linear", "Rec.2020 Linear"),
    # Raw is a passthrough in both directions: all 28 pairs
    *((name, "Raw") for name in OTHER_THAN_RAW),
    *(("Raw", name) for name in OTHER_THAN_RAW),
]


def _tolerances(src: str, dst: str) -> tuple[float, float]:
    if "Rec.709" in (src, dst) and "Raw" not in (src, dst):  # with Raw it is an identity
        return REC709_ABS_TOL, REC709_REL_TOL
    return ABS_TOL, REL_TOL


@pytest.mark.parametrize(("src", "dst"), VERIFIED_PAIRS, ids=[f"{s} -> {d}" for s, d in VERIFIED_PAIRS])
def test_verified_pair_matches_ocio(src, dst):
    ColorspaceNode = import_pack("modules.colorspace").ColorspaceNode
    rgb = colours()
    rgb = rgb[np.all((rgb >= 0) & (rgb <= 1), axis=1)]
    images = torch.from_numpy(rgb.reshape(1, 1, -1, 3).copy())

    (out,) = ColorspaceNode().convert_colorspace(images, src, dst)

    expected = reference_convert(src, dst, rgb)
    in_range = np.all((expected >= 0) & (expected <= 1), axis=1)
    assert in_range.sum() >= MIN_IN_RANGE, f"only {in_range.sum()} test colours are in range for this pair"
    rgb, expected = rgb[in_range], expected[in_range]
    got = out.numpy().reshape(-1, 3)[in_range].astype(np.float64)
    error = np.abs(got - expected)
    relative = error / np.maximum(np.abs(expected).max(axis=1, keepdims=True), 1e-4)
    abs_tol, rel_tol = _tolerances(src, dst)
    worst = int(np.argmax(error.max(axis=1)))
    assert error.max() <= abs_tol and relative.max() <= rel_tol, (
        f"max abs {error.max():.2e} (limit {abs_tol:.0e}), max rel {relative.max():.2e} (limit {rel_tol:.0e}); "
        f"worst input {rgb[worst]} gave {got[worst]}, reference {expected[worst]}"
    )
