"""Draw the Vectorscope and Histogram nodes' pictures with their real JavaScript, in Node.js."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .comfy import REPO_ROOT
from .refs import reference_unavailable

APP_STAND_IN = "export const app = { registerExtension: globalThis.registerExtension };\n"


def draw_scope(tmp_path: Path, script: str, node_id: str, ui: dict[str, Any]) -> dict[str, Any]:
    """What ``js/<script>`` draws for a node's ``ui`` output.

    Returns ``{"drawn": [...], "texts": [...]}``. ``drawn`` lists what is on the
    400 px wide canvas: ``kind`` "fill", "box", "line" or "text", with the centre
    (or end) as ``x`` and ``y``. ``texts`` holds the text of every page element.

    ComfyUI sends ``ui`` to the browser as JSON, so a NaN or infinity in it
    raises ValueError here.
    """
    node = shutil.which("node")
    if node is None:
        reference_unavailable("Node.js, which runs the scopes' JavaScript, is not installed")
    # The script imports "../../../scripts/app.js".
    folder = tmp_path / "web" / "extensions" / "cocotools" / "js"
    folder.mkdir(parents=True, exist_ok=True)
    (tmp_path / "web" / "package.json").write_text('{"type": "module"}')
    (tmp_path / "web" / "scripts").mkdir(exist_ok=True)
    (tmp_path / "web" / "scripts" / "app.js").write_text(APP_STAND_IN)
    copy = shutil.copy(REPO_ROOT / "js" / script, folder)
    result = subprocess.run(
        [node, str(Path(__file__).with_name("run_scope.mjs")), str(copy), node_id],
        input=json.dumps(ui, allow_nan=False),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)
