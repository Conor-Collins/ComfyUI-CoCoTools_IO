"""Import the pack's modules without ComfyUI.

The pack is a ComfyUI custom-node package: its modules use relative imports
(``from ..utils import ...``) and import a few ComfyUI modules. ``import_pack``
registers the repository root as the package ``cocotools`` without running its
``__init__.py`` (which would import every node at once), and puts stand-ins for
the ComfyUI modules into ``sys.modules``. The stand-ins provide only the names
the pack uses. They hold no pack logic, so the real node code runs.
"""

from __future__ import annotations

import atexit
import importlib
import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

from .refs import REFERENCE_LIBRARIES, reference_unavailable

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "cocotools"


def _make_folder_paths() -> types.ModuleType:
    """ComfyUI's ``folder_paths``: the pack asks it for the temp and output directories.

    Both live under one temporary directory, created on first use and removed
    when the interpreter exits. ``utils/preview_utils.py`` writes a preview PNG
    there on every load and save.
    """
    module = types.ModuleType("folder_paths")
    root: list[Path] = []

    def directory(name: str) -> str:
        if not root:
            root.append(Path(tempfile.mkdtemp(prefix="cocotools-comfyui-")))
            atexit.register(shutil.rmtree, root[0], True)
        path = root[0] / name
        path.mkdir(exist_ok=True)
        return str(path)

    module.get_temp_directory = lambda: directory("temp")
    module.get_output_directory = lambda: directory("output")
    return module


def _make_server() -> types.ModuleType:
    """ComfyUI's ``server``: ``utils/server_routes.py`` registers a GET route on it."""

    class Routes:
        def get(self, path: str):
            return lambda handler: handler

    module = types.ModuleType("server")
    module.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=Routes()))
    return module


class _Recorded:
    """A comfy_api object that only keeps the arguments it was built with."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


class _ComfyNode:
    """Base class of ComfyUI's V3 nodes (histogram, vectorscope)."""


def _make_comfy_api() -> dict[str, types.ModuleType]:
    """ComfyUI's ``comfy_api.latest.io``: the V3 node base class and schema objects."""
    inputs = types.SimpleNamespace(Input=_Recorded)
    io = types.SimpleNamespace(
        ComfyNode=_ComfyNode,
        Schema=_Recorded,
        NodeOutput=_Recorded,
        Image=inputs,
        Int=inputs,
        Combo=inputs,
    )
    package = types.ModuleType("comfy_api")
    package.__path__ = []
    latest = types.ModuleType("comfy_api.latest")
    latest.io = io
    package.latest = latest
    return {"comfy_api": package, "comfy_api.latest": latest}


FOLDER_PATHS = _make_folder_paths()
COMFY_STUBS: dict[str, types.ModuleType] = {
    "folder_paths": FOLDER_PATHS,
    "server": _make_server(),
    **_make_comfy_api(),
}


def install() -> None:
    """Put the ComfyUI stand-ins and the ``cocotools`` package into ``sys.modules``."""
    sys.modules.update(COMFY_STUBS)
    if PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_loader(PACKAGE, loader=None, is_package=True)
        spec.submodule_search_locations = [str(REPO_ROOT)]
        sys.modules[PACKAGE] = importlib.util.module_from_spec(spec)


def import_pack(name: str) -> types.ModuleType:
    """Import a pack module by its path in the repo, e.g. ``"modules.colorspace"``.

    Call it inside a test: a module that needs a missing reference library
    (the saver imports OpenImageIO) skips the test, or fails it under
    COCOTOOLS_REQUIRE_REFS.
    """
    install()
    try:
        return importlib.import_module(f"{PACKAGE}.{name}")
    except ModuleNotFoundError as exc:
        if exc.name in REFERENCE_LIBRARIES:
            reference_unavailable(f"{name} needs reference library {exc.name}, which is not installed")
        raise


def node_outputs(result: Any) -> tuple:
    """A node's output tuple, unwrapping ComfyUI's ``{"ui": ..., "result": ...}`` form."""
    if isinstance(result, dict):
        result = result["result"]
    return tuple(result)
