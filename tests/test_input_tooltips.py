"""Every input's help text is under "tooltip", the key ComfyUI shows on hover.

ComfyUI ignores a "description" in an input's options, so help put there never
reaches the user (ticket T51). This loads every node of NODE_CLASS_MAPPINGS,
without a server, and looks through each input's options: a V1 node's
INPUT_TYPES option dicts, with the dicts nested in them (the Saver's
per-format widgets), and a V3 node's schema inputs.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_example_workflows import pack_nodes

PACK = pack_nodes()


def _option_dicts(value: Any, where: str):
    """(where, dict) for every dict in ``value``, at any depth of dicts, lists and tuples."""
    if isinstance(value, dict):
        yield where, value
        for key, item in value.items():
            yield from _option_dicts(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _option_dicts(item, f"{where}[{index}]")


def _input_options(cls: type):
    """(where, options dict) for each input of a V1 or V3 node, and each dict inside them."""
    if hasattr(cls, "INPUT_TYPES"):
        for section, inputs in cls.INPUT_TYPES().items():
            for name, spec in inputs.items():
                for options in spec[1:] if isinstance(spec, tuple) else ():
                    yield from _option_dicts(options, f"{section}.{name}")
    else:
        schema = cls.define_schema()
        for index, spec in enumerate(schema.kwargs["inputs"]):
            name = spec.args[0] if spec.args else index
            yield from _option_dicts(spec.kwargs, f"inputs.{name}")


def test_every_node_is_checked():
    """All ten nodes load, each with its V1 INPUT_TYPES or V3 schema inputs."""
    assert len(PACK) == 10
    for node_type, cls in PACK.items():
        inputs = cls.INPUT_TYPES()["required"] if hasattr(cls, "INPUT_TYPES") else cls.define_schema().kwargs["inputs"]
        assert inputs, f"{node_type} has no inputs"


@pytest.mark.parametrize("node_type", sorted(PACK))
def test_no_input_puts_its_help_under_description(node_type):
    wrong = [where for where, options in _input_options(PACK[node_type]) if "description" in options]
    assert not wrong, f"{node_type}: ComfyUI shows only 'tooltip'; these inputs use 'description': {wrong}"


# The 22 inputs whose help was under "description" before T51.
T51_INPUTS = {
    "ImageLoader": ["required.image_path", "required.normalize"],
    "LoadExr": ["required.image_path", "required.normalize"],
    "LoadExrSequence": ["required.sequence_path", "required.start_frame", "required.end_frame",
                        "required.frame_step", "required.normalize"],
    "LoadExrLayerByName": ["required.layer_name"],
    "CryptomatteLayer": ["required.layer_name", "optional.preview_image", "optional.x_coord", "optional.y_coord"],
    "SaverNode": ["required.save_mode", "required.use_versioning", "optional.start_frame", "optional.frame_step",
                  "optional.source_path", "optional.layer_name"],
    "ZNormalizeNode": ["required.min_depth", "required.max_depth"],
}


@pytest.mark.parametrize("node_type", sorted(T51_INPUTS))
def test_the_t51_inputs_have_a_tooltip(node_type):
    """Each input T51 moved has its help as a non-empty tooltip string."""
    tooltips = {where: options.get("tooltip") for where, options in _input_options(PACK[node_type])}
    for where in T51_INPUTS[node_type]:
        text = tooltips.get(where)
        assert isinstance(text, str) and text.strip(), f"{node_type} {where} has no tooltip"
