"""Access to the reference libraries (OpenColorIO, OpenImageIO, colour-science).

A missing reference library skips the test that needs it. With the environment
variable COCOTOOLS_REQUIRE_REFS set (to anything but "" or "0"), it fails the
test instead, so a gate run cannot pass by skipping.
"""

from __future__ import annotations

import importlib
import os
import types

import pytest

REQUIRE_REFS_ENV = "COCOTOOLS_REQUIRE_REFS"
REFERENCE_LIBRARIES = ("PyOpenColorIO", "OpenImageIO", "colour")


def refs_required() -> bool:
    return os.environ.get(REQUIRE_REFS_ENV, "") not in ("", "0")


def reference_unavailable(reason: str):
    """Skip the running test, or fail it when COCOTOOLS_REQUIRE_REFS is set.

    Call it from a test or fixture, not at import time.
    """
    if refs_required():
        pytest.fail(f"{reason} ({REQUIRE_REFS_ENV} is set, so this is a failure)", pytrace=False)
    pytest.skip(reason)


def import_reference(name: str) -> types.ModuleType:
    """Import a reference library: ``"PyOpenColorIO"``, ``"OpenImageIO"`` or ``"colour"`` (colour-science)."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        reference_unavailable(f"reference library {name} is not installed: {exc}")
