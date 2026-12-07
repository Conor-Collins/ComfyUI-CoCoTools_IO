"""What the load nodes tell their badge (``js/warning_badge.js``) about the image they loaded."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def image_ui(image: torch.Tensor, is_sequence: bool = False) -> dict[str, list[dict[str, Any]]]:
    """The ``ui`` entry for a node's ``image`` output [B,h,w,C]; add it to the node's ``ui`` on every run.

    ``coco_negative_values`` is empty for an image without negative values.
    Else it holds one dict: ``lowest``, the lowest value (the string
    "-Infinity" for -Inf, which strict JSON has no number for), and for a
    sequence ``frames``, the number of frames with negative values.

    It is a list because ComfyUI joins the ``ui`` lists of a node that runs
    once per item of an input list. That needs the same keys from every run.
    """
    # fmin skips NaN. Filled frames of a sequence are never negative.
    lowest = [float(np.fmin.reduce(frame.numpy(), axis=None, initial=0.0)) for frame in image]
    negative = [value for value in lowest if value < 0]
    if not negative:
        return {"coco_negative_values": []}
    warning: dict[str, Any] = {"lowest": "-Infinity" if min(negative) == -np.inf else min(negative)}
    if is_sequence:
        warning["frames"] = len(negative)
    return {"coco_negative_values": [warning]}
