"""The example workflows in workflows/ must match the current node interface.

Each shipped workflow is checked without a server: every node type is one of
this pack's (read from NODE_CLASS_MAPPINGS in __init__.py), a core ComfyUI node
in CORE_NODES, or a frontend-only note. For the pack's and core nodes, the
saved widget values are checked against INPUT_TYPES in widget order: their
number, that each combo value is one of the current options, the type and
range of the others, and Z Normalize's min below its max. The inputs, outputs
and links are checked against the inputs and RETURN_TYPES/RETURN_NAMES too, so
a renamed or reordered output fails here instead of in a user's ComfyUI.
Two widgets of the same type that swap places (start_frame and end_frame, or
from_colorspace and to_colorspace) cannot be told apart by position.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from harness import import_pack

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((REPO_ROOT / "workflows").glob("*.json"))

# Core ComfyUI nodes the examples use, as ComfyUI v0.47.0 defines them
# (nodes.py, comfy_extras/nodes_preview_any.py, comfy_extras/nodes_mask.py).
# Outputs are (type, name) pairs, as the frontend saves them.
CORE_NODES = {
    "PreviewImage": ({"required": {"images": ("IMAGE",)}}, [("IMAGE", "images")]),
    "PreviewAny": ({"required": {"source": ("*", {})}}, [("STRING", "STRING")]),
    "MaskToImage": ({"required": {"mask": ("MASK", {})}}, [("IMAGE", "IMAGE")]),
}
# Nodes that exist only in the frontend: one text widget, never sent to the server.
FRONTEND_NOTES = {"Note", "MarkdownNote"}
# Input types the frontend shows as a widget, unless the input has forceInput.
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


def pack_nodes() -> dict[str, type]:
    """NODE_CLASS_MAPPINGS of __init__.py, built from its source so the package __init__ is not run."""
    tree = ast.parse((REPO_ROOT / "__init__.py").read_text())
    module_of = {
        alias.asname or alias.name: node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module
        for alias in node.names
    }
    names = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "NODE_CLASS_MAPPINGS"
            and node.func.attr == "update"
        ):
            for key, value in zip(node.args[0].keys, node.args[0].values):
                names[key.value] = value.id
    assert names, "found no NODE_CLASS_MAPPINGS.update({...}) in __init__.py"
    return {key: getattr(import_pack(module_of[cls]), cls) for key, cls in names.items()}


def node_interface(node_type: str, pack: dict[str, type]) -> tuple[dict, list[tuple[str, str]]]:
    """(INPUT_TYPES, [(output type, output name)]) of a pack or core node."""
    if node_type in CORE_NODES:
        return CORE_NODES[node_type]
    cls = pack[node_type]
    assert hasattr(cls, "INPUT_TYPES"), f"{node_type} has no INPUT_TYPES; extend this test for its V3 schema"
    types = list(cls.RETURN_TYPES)
    names = list(getattr(cls, "RETURN_NAMES", types))
    return cls.INPUT_TYPES(), list(zip(types, names))


def input_specs(input_types: dict) -> list[tuple[str, object, dict]]:
    """(name, type, options) of every required and optional input, in the order the frontend makes widgets."""
    specs = []
    for section in ("required", "optional"):
        for name, spec in input_types.get(section, {}).items():
            options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            specs.append((name, spec[0], options))
    return specs


def is_widget(kind, options: dict) -> bool:
    return (isinstance(kind, list) or kind in WIDGET_TYPES) and not options.get("forceInput")


def widget_problems(name: str, kind, options: dict, value) -> list[str]:
    """Why ``value`` is not a valid saved value for this widget; empty when it is."""
    if isinstance(kind, list) or kind == "COMBO":
        choices = kind if isinstance(kind, list) else options.get("options", [])
        return [] if value in choices else [f"{name}={value!r} is not one of the options {choices}"]
    expected = {"INT": int, "FLOAT": (int, float), "STRING": str, "BOOLEAN": bool}[kind]
    if isinstance(value, bool) != (kind == "BOOLEAN") or not isinstance(value, expected):
        return [f"{name}={value!r} is not a {kind}"]
    problems = []
    if kind in ("INT", "FLOAT"):
        if "min" in options and value < options["min"]:
            problems.append(f"{name}={value!r} is below the minimum {options['min']}")
        if "max" in options and value > options["max"]:
            problems.append(f"{name}={value!r} is above the maximum {options['max']}")
    return problems


def workflow_problems(path: Path, pack: dict[str, type]) -> list[str]:
    workflow = json.loads(path.read_text())
    nodes = {node["id"]: node for node in workflow["nodes"]}
    problems = []

    for node in workflow["nodes"]:
        where = f"node {node['id']} ({node['type']})"
        values = node.get("widgets_values") or []
        if node["type"] in FRONTEND_NOTES:
            if len(values) != 1 or not isinstance(values[0], str):
                problems.append(f"{where}: a note holds one text value, not {values!r}")
            continue
        if node["type"] not in pack and node["type"] not in CORE_NODES:
            problems.append(f"{where}: neither a core ComfyUI node nor one of this pack's")
            continue
        input_types, outputs = node_interface(node["type"], pack)
        specs = input_specs(input_types)

        widgets = [(name, kind, options) for name, kind, options in specs if is_widget(kind, options)]
        if len(values) != len(widgets):
            problems.append(f"{where}: {len(values)} widget values {values!r} for the {len(widgets)} widgets "
                            f"{[name for name, _, _ in widgets]}")
        else:
            for (name, kind, options), value in zip(widgets, values):
                problems += [f"{where}: {problem}" for problem in widget_problems(name, kind, options, value)]
            if node["type"] == "ZNormalizeNode" and not values[0] < values[1]:
                problems.append(f"{where}: min_depth {values[0]} is not below max_depth {values[1]}, "
                                "which the node refuses")
            named = node.get("widgets_values_named")
            if named is not None and named != {name: value for (name, _, _), value in zip(widgets, values)}:
                problems.append(f"{where}: widgets_values_named {named!r} does not match widgets_values")

        spec_of = {name: (kind, options) for name, kind, options in specs}
        for slot in node.get("inputs", []):
            if slot["name"] not in spec_of:
                problems.append(f"{where}: has an input {slot['name']!r}, which the node does not")
        connected = {slot["name"] for slot in node.get("inputs", []) if slot.get("link") is not None}
        for name, kind, options in input_specs({"required": input_types.get("required", {})}):
            if not is_widget(kind, options) and name not in connected:
                problems.append(f"{where}: required input {name!r} is not connected")

        saved_outputs = [(slot["type"], slot["name"]) for slot in node.get("outputs", [])]
        if saved_outputs != outputs:
            problems.append(f"{where}: outputs {saved_outputs} are not the node's {outputs}")

    for link_id, source_id, source_slot, target_id, target_slot, link_type in workflow["links"]:
        where = f"link {link_id}"
        source, target = nodes.get(source_id), nodes.get(target_id)
        if source is None or target is None:
            problems.append(f"{where}: joins a node that does not exist")
            continue
        if source_slot >= len(source["outputs"]) or target_slot >= len(target["inputs"]):
            problems.append(f"{where}: uses a slot that does not exist")
            continue
        output, slot = source["outputs"][source_slot], target["inputs"][target_slot]
        if link_id not in (output.get("links") or []) or slot.get("link") != link_id:
            problems.append(f"{where}: is not recorded on both of the nodes it joins")
        if link_type != output["type"] or slot["type"] not in ("*", output["type"]):
            problems.append(f"{where}: carries {link_type}, from a {output['type']} output into a {slot['type']} input")

    # The other direction: every link id a node holds must be a link that joins that slot.
    ends = {link[0]: (link[1], link[2], link[3], link[4]) for link in workflow["links"]}
    for node in workflow["nodes"]:
        where = f"node {node['id']} ({node['type']})"
        for index, slot in enumerate(node.get("inputs", [])):
            link_id = slot.get("link")
            if link_id is not None and ends.get(link_id, (None, None))[2:] != (node["id"], index):
                problems.append(f"{where}: input {slot['name']!r} holds link {link_id}, "
                                "which is not a link into it")
        for index, slot in enumerate(node.get("outputs", [])):
            for link_id in slot.get("links") or []:
                if ends.get(link_id, (None, None))[:2] != (node["id"], index):
                    problems.append(f"{where}: output {slot['name']!r} holds link {link_id}, "
                                    "which is not a link from it")
    return problems


def test_there_are_example_workflows():
    assert [path.name for path in WORKFLOWS] == ["coco_load_EXR_layers.json", "cocotools_Load_EXR_Sequences.json"]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_example_workflow_matches_the_nodes(path):
    assert workflow_problems(path, pack_nodes()) == []


def test_the_check_finds_an_outdated_workflow(tmp_path):
    """The check itself: the faults the examples once had are each reported."""
    workflow = json.loads((REPO_ROOT / "workflows" / "coco_load_EXR_layers.json").read_text())
    by_type = {}
    for node in workflow["nodes"]:
        by_type.setdefault(node["type"], node)
    by_type["ColorspaceNode"]["widgets_values"] = ["Linear_to_sRGB"]
    by_type["ColorspaceNode"].pop("widgets_values_named", None)
    by_type["LoadExrLayerByName"]["widgets_values"] = ["diffuse", "Sideways"]
    by_type["LoadExrLayerByName"].pop("widgets_values_named", None)
    by_type["LoadExr"]["outputs"][4]["name"] = "processed layer names"
    by_type["PreviewAny"]["type"] = "WTFDebugNode"
    by_type["ZNormalizeNode"]["widgets_values"] = [0.04, 0]
    by_type["ZNormalizeNode"].pop("widgets_values_named", None)
    # A link removed from links[] while an input still holds its id, and an output holding an id that is no link.
    dropped = by_type["ColorspaceNode"]["inputs"][0]["link"]
    workflow["links"] = [link for link in workflow["links"] if link[0] != dropped]
    by_type["MaskToImage"]["outputs"][0]["links"].append(99999)
    path = tmp_path / "outdated.json"
    path.write_text(json.dumps(workflow))

    problems = workflow_problems(path, pack_nodes())

    def reported(*parts):
        return any(all(part in problem for part in parts) for problem in problems)

    assert reported("ColorspaceNode", "1 widget values"), problems
    assert reported("LoadExrLayerByName", "'Sideways' is not one of the options"), problems
    assert reported("LoadExr)", "outputs"), problems
    assert reported("WTFDebugNode", "neither a core ComfyUI node"), problems
    assert reported("ZNormalizeNode", "is not below max_depth"), problems
    assert reported("ColorspaceNode", f"input 'images' holds link {dropped},"), problems
    assert reported("MaskToImage", "holds link 99999,"), problems
