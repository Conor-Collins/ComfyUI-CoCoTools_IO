"""The Saver's EXR at its default settings stores float32 bit for bit (T21 audit, "Verified correct").

Only ``file_type="exr"`` is given; bit depth and compression are left to the
node's defaults. The file is read back with OpenImageIO directly.
"""

from __future__ import annotations

import pytest
import torch
from harness import assert_bit_exact, import_pack, read_exr, special_values


@pytest.mark.parametrize("channels", ["RGB", "RGBA"])
def test_default_exr_round_trips_float32(tmp_path, channels):
    SaverNode = import_pack("modules.saver").SaverNode
    source = special_values("float")[..., : len(channels)].copy()

    result = SaverNode().save_images(
        images=torch.from_numpy(source[None]), file_path=str(tmp_path), filename="roundtrip", file_type="exr"
    )

    (saved,) = result["ui"]["saved_files"]
    pixels, names = read_exr(saved["fullPath"])
    assert names == tuple(channels)
    assert_bit_exact(pixels, source, "saved EXR read back")
