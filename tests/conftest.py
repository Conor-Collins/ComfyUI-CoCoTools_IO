"""Test harness for the cocotools node pack. Read this before adding a test file.

Run from the repository root:

    python -m pytest tests -q
    COCOTOOLS_REQUIRE_REFS=1 python -m pytest tests -q -rs   # the gate

Import a node and call it; no ComfyUI is needed:

    import torch
    from harness import colours, import_pack

    def test_aces_conversion():
        ColorspaceNode = import_pack("modules.colorspace").ColorspaceNode
        images = torch.from_numpy(colours("grey_ramp").reshape(1, 1, -1, 3))
        (out,) = ColorspaceNode().convert_colorspace(images, "ACEScg", "ACES2065-1")

The setup is the ``harness`` import and the ``import_pack`` line.

``import_pack`` takes any path under the repo, e.g. ``"utils.exr_utils"``. A
loader may return ComfyUI's ``{"ui": ..., "result": ...}`` dict; wrap the call in
``node_outputs(...)`` to get the output tuple either way.

Everything below is importable from ``harness``:

- Colour (harness/colour_reference.py): ``reference_convert(src, dst, rgb)``
  returns OpenColorIO's ACES studio-config result for two of the Colorspace
  node's option names. ``COLOURSPACES`` is the one table mapping node names to
  OCIO colourspaces. ``TEST_COLOURS`` holds the standard test values by group
  (grey_ramp, near_black, curve_breakpoints, above_one, negative, primaries,
  random_in_range); ``colours("grey_ramp", ...)`` stacks groups into (N, 3).
- EXR (harness/exr.py), written with OpenImageIO into ``tmp_path``:
  ``rgba_exr(tmp_path, "half" or "float", compression=..., tile=...)`` holds
  ``special_values(pixel_type)`` (NaN, +-Inf, -0.0, 65504, denormals);
  ``named_layers_exr(tmp_path)``; ``compression_exrs(tmp_path, pixel_type)``;
  ``write_exr(path, ExrPart(...), ...)`` for anything else (multi-part, data
  and display windows, header attributes). ``read_exr(path, subimage)`` reads a
  part with OpenImageIO directly, as the reference. ``COMPRESSIONS`` and
  ``LOSSLESS_COMPRESSIONS`` list what OpenEXR writes.
- ``assert_bit_exact(actual, expected)`` compares float32 bits and says where
  they differ.
- ``rewrite_keeping_size_and_mtime(path, data, in_place=True)``
  (harness/files.py) changes a file but keeps its size and modification time,
  for testing a loader's ``IS_CHANGED``.
- The scopes (harness/scopes.py, imported as ``harness.scopes``): ``draw_scope``
  runs js/vectorscope.js or js/histogram.js in Node.js on a node's ``ui`` output
  and returns what it draws. Without Node.js it skips or fails like a missing
  reference library.
- ``import_reference("PyOpenColorIO")`` (or ``"OpenImageIO"``, or ``"colour"``
  for colour-science) from inside a test or fixture: it skips when the library
  is missing, and fails instead when COCOTOOLS_REQUIRE_REFS is set. Use it
  rather than ``pytest.importorskip`` for reference libraries, so the gate
  cannot pass by skipping.

The ComfyUI stand-ins (harness/comfy.py) are ``folder_paths`` (temp and output
directories in a temporary directory), ``server`` and ``comfy_api.latest.io``.
They hold no pack logic; if a module starts importing more of ComfyUI, add only
the names it uses. Saver tests should pass an absolute ``file_path`` such as
``str(tmp_path)``.

Rules: write fixtures at test time, never commit binary fixtures. Pin only
behaviour the T21 audit measured as correct, or that your ticket fixes.

What the test_verified_*.py files pin from the audit's "verified correct" list:

- Colorspace: the 64 pairs marked ok, against OCIO on in-range values.
- LoadExr, half and float RGBA with NaN, +-Inf, -0.0, +-65504 and denormals:
  bit for bit what was written, for every lossless compression and a 16x16
  tiled file; bit for bit what OpenImageIO reads, for the lossy compressions;
  RGB and alpha picked by channel name whatever order the file was written in.
- Saver EXR: float32 bit for bit at the default settings; with
  ``bit_depth="16"``, exactly ``np.float16`` rounding for inputs within +-65504.

Not pinned: tiled+MIP, decreasingY and pixel-aspect files, and TIFF alpha
tagging. Orientation has no test of its own; the bit-exact loads above would
catch a flipped increasingY scanline or tiled file, since every pixel differs.
"""

from __future__ import annotations

import contextlib
import sys

import pytest
from harness.comfy import COMFY_STUBS, install

# test_saver_sequence_versioning.py puts placeholder modules for these libraries
# into sys.modules with setdefault(), and leaves them there. Import the real
# ones first, so the placeholders never replace an installed library; see the
# fixture below for the ones that are not installed.
STUBBED_BY_OLDER_TESTS = ("torch", "OpenImageIO", "cv2", "tifffile")
for _library in STUBBED_BY_OLDER_TESTS:
    with contextlib.suppress(ImportError):
        __import__(_library)

install()


@pytest.fixture(autouse=True)
def _isolate_stubs(monkeypatch):
    """Give every test the ComfyUI stand-ins and no leftover placeholder modules.

    test_saver_sequence_versioning.py replaces ``folder_paths`` with its own,
    and the pack also imports ``folder_paths`` inside functions. For a library
    that is not installed it leaves a file-less placeholder; dropping it makes
    later tests find the library missing (skip, or fail under
    COCOTOOLS_REQUIRE_REFS) rather than run against the placeholder.
    """
    for name, module in COMFY_STUBS.items():
        monkeypatch.setitem(sys.modules, name, module)
    yield
    for name in STUBBED_BY_OLDER_TESTS:
        module = sys.modules.get(name)
        if module is not None and getattr(module, "__file__", None) is None:
            del sys.modules[name]
