import asyncio
import os
import logging

import server
from aiohttp import web

logger = logging.getLogger(__name__)


def _list_folder(path, ext_set):
    """The browse response for the folder ``path``. Raises OSError when it cannot be read."""
    dirs = []
    files = []

    for entry in os.listdir(path):
        # Skip hidden files
        if entry.startswith("."):
            continue
        full = os.path.join(path, entry)
        try:
            if os.path.isdir(full):
                dirs.append({"name": entry, "type": "directory"})
            elif os.path.isfile(full):
                ext = os.path.splitext(entry)[1].lower().lstrip(".")
                if ext_set and ext not in ext_set:
                    continue
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
                files.append({"name": entry, "type": "file", "size": size})
        except OSError:
            continue

    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())

    parent = os.path.dirname(path)
    return {"path": path, "parent": "" if parent == path else parent, "items": dirs + files}


def _open(path, ext_set):
    """
    The browse response for a folder, or for the folder of a file, with that file's name under "selected".

    A file counts only when its folder's listing shows it. Any other file is an error, and the same one as a file
    that does not exist. Raises OSError when there is nothing to show.
    """
    drive, rest = os.path.splitdrive(path)
    if drive.endswith(":") and not rest:
        path = drive + os.sep  # Windows reads a bare "C:" as the current folder of that drive
    path = os.path.abspath(path)
    if os.path.isdir(path):
        return _list_folder(path, ext_set)
    if os.path.isfile(path):
        folder, name = os.path.split(path)
        try:
            response = _list_folder(folder, ext_set)
        except OSError:
            raise FileNotFoundError(path) from None
        for item in response["items"]:
            if item["type"] == "file" and os.path.normcase(item["name"]) == os.path.normcase(name):
                return {**response, "selected": item["name"]}
    raise FileNotFoundError(path)


def _start_paths(path):
    """What to try, in order, when the browser opens on ``path``: it, the folders above it, the home folder."""
    yield path
    while (parent := os.path.dirname(path)) not in ("", path):
        path = parent
        yield path
    yield os.path.expanduser("~")


def _starting_points():
    """The browse response without a path: the home folder and the OS roots."""
    items = []
    home = os.path.expanduser("~")
    if os.path.isdir(home):
        items.append({"name": os.path.basename(home) or "home", "path": home, "type": "directory"})
    if os.name == "nt":
        import string
        for letter in string.ascii_uppercase:
            drive = f"{letter}:\\"
            if os.path.isdir(drive):
                items.append({"name": drive, "path": drive, "type": "directory"})
    else:
        items.append({"name": "/", "path": "/", "type": "directory"})
    return {"path": "", "parent": "", "items": items}


def _browse(path, ext_set, start):
    """The browse response for what the user asked for, and its HTTP status."""
    if not path:
        return _starting_points(), 200

    path = os.path.normpath(os.path.expanduser(path))
    if start:
        for candidate in _start_paths(path):
            try:
                return _open(candidate, ext_set), 200
            except OSError:
                continue
        return _starting_points(), 200

    try:
        return _open(path, ext_set), 200
    except PermissionError:
        return {"error": f"Permission denied: {path}"}, 403
    except OSError:
        return {"error": f"No such folder or selectable file: {path}"}, 400


@server.PromptServer.instance.routes.get("/cocotools/browse")
async def browse_directory(request):
    """
    Return directory listing with optional extension filtering.

    With "start", a path that cannot be opened gives a folder near it instead of an error.
    """
    query = request.rel_url.query
    path = query.get("path", "").strip()
    extensions = query.get("extensions", "").strip()

    ext_set = set()
    if extensions:
        ext_set = {e.strip().lower().lstrip(".") for e in extensions.split(",")}

    # In a thread: an offline network share can take a long time to answer, and ComfyUI must not wait for it.
    data, status = await asyncio.to_thread(_browse, path, ext_set, bool(query.get("start")))
    return web.json_response(data, status=status)
