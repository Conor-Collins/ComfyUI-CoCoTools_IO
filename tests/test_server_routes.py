"""The file browser's endpoint (ticket T37): utils/server_routes.py."""

from __future__ import annotations

import asyncio
import json
import ntpath
import os
import threading
import types

import pytest
from harness import import_pack


def _browse(path, **query):
    """The status and the JSON of one request."""
    request = types.SimpleNamespace(rel_url=types.SimpleNamespace(query={"path": str(path), **query}))
    response = asyncio.run(import_pack("utils.server_routes").browse_directory(request))
    return response.status, json.loads(response.text)


def _names(data):
    return [item["name"] for item in data["items"]]


@pytest.fixture
def renders(tmp_path, monkeypatch):
    """A folder ``renders``, with the home folder and the working directory next to it."""
    for folder in ("renders/sub", "renders/.cache", "home", "cwd"):
        (tmp_path / folder).mkdir(parents=True)
    for name in ("b.exr", "A.exr", "note.txt", ".hidden.exr"):
        (tmp_path / "renders" / name).write_bytes(b"12")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "cwd")
    return tmp_path / "renders"


def test_a_folder_lists_what_it_did_before(renders):
    status, data = _browse(renders, extensions="exr")
    assert status == 200
    assert data == {
        "path": str(renders),
        "parent": str(renders.parent),
        "items": [
            {"name": "sub", "type": "directory"},
            {"name": "A.exr", "type": "file", "size": 2},
            {"name": "b.exr", "type": "file", "size": 2},
        ],
    }
    assert _names(_browse(renders)[1]) == ["sub", "A.exr", "b.exr", "note.txt"]


@pytest.mark.parametrize("start", [{}, {"start": "1"}])
def test_a_file_opens_its_folder_with_the_file_selected(renders, start):
    status, data = _browse(renders / "b.exr", extensions="exr", **start)
    assert (status, data.pop("selected")) == (200, "b.exr")
    assert data == _browse(renders, extensions="exr")[1]


@pytest.mark.parametrize("name", ["missing.exr", "note.txt", ".hidden.exr", "missing/b.exr"])
def test_a_path_the_listing_does_not_show_is_an_error(renders, name):
    """Whether it exists makes no difference."""
    assert _browse(renders / name, extensions="exr") == (
        400,
        {"error": f"No such folder or selectable file: {renders / name}"},
    )


@pytest.mark.parametrize("value", ["shot_####.exr", "%date%/shot", "note.txt", "gone/deeper/b.exr"])
def test_an_unusable_start_path_opens_the_nearest_folder(renders, value):
    assert _browse(renders / value, extensions="exr", start="1") == _browse(renders, extensions="exr")


@pytest.mark.parametrize("value", ["path/to/image.exr", "path/to/sequence_####.exr", "image.exr", "D:\\renders\\a.exr"])
def test_a_start_path_with_no_folder_at_all_opens_home(renders, value):
    status, data = _browse(value, extensions="exr", start="1")
    assert (status, data["path"], data["parent"]) == (200, str(renders.parent / "home"), str(renders.parent))


def test_without_a_home_folder_the_starting_points_are_listed(renders):
    (renders.parent / "home").rmdir()
    assert _browse("path/to/image.exr", start="1") == _browse("")
    assert _browse("")[1]["path"] == ""


def test_a_folder_that_cannot_be_read(renders, monkeypatch):
    listdir = os.listdir

    def denied(path):
        if str(path) == str(renders / "sub"):
            raise PermissionError(path)
        return listdir(path)

    monkeypatch.setattr(os, "listdir", denied)
    assert _browse(renders / "sub") == (403, {"error": f"Permission denied: {renders / 'sub'}"})
    assert _browse(renders / "sub", start="1")[1]["path"] == str(renders)


def test_files_in_a_folder_that_cannot_be_listed(renders, monkeypatch):
    """Mode 0111: the files can be reached but not listed. The response must not tell which of them exist."""
    listdir = os.listdir

    def denied(path):
        if str(path) == str(renders):
            raise PermissionError(path)
        return listdir(path)

    monkeypatch.setattr(os, "listdir", denied)
    for name in ("b.exr", "note.txt", ".hidden.exr", "missing.exr"):
        path = renders / name
        assert _browse(path, extensions="exr") == (400, {"error": f"No such folder or selectable file: {path}"})
        assert _browse(path, extensions="exr", start="1")[1]["path"] == str(renders.parent)
    assert _browse(renders) == (403, {"error": f"Permission denied: {renders}"})


@pytest.mark.parametrize("query", [{"path": ""}, {"path": "{renders}"}, {"path": "{renders}/gone/b.exr", "start": "1"}])
def test_the_file_system_is_read_in_another_thread(renders, monkeypatch, query):
    """An offline network share must not stop ComfyUI's event loop."""
    threads = set()
    for module, name in ((os.path, "isdir"), (os.path, "isfile"), (os, "listdir")):

        def recorded(path, original=getattr(module, name)):
            threads.add(threading.current_thread())
            return original(path)

        monkeypatch.setattr(module, name, recorded)
    assert _browse(**{**query, "path": query["path"].format(renders=renders)})[0] == 200
    assert threads
    assert threading.current_thread() not in threads


def test_a_relative_path_becomes_absolute(renders):
    """Its parent would be wrong otherwise: Up from "../.." would go down to ".."."""
    assert _browse("../renders") == _browse(renders)


# ---------------------------------------------------------------- Windows


WINDOWS_FILES = ("C:\\renders\\shot\\a.exr", "C:\\root.exr", "C:\\Users\\me\\x.exr", "\\\\nas\\jobs\\renders\\a.exr")


@pytest.fixture
def windows(monkeypatch):
    """The routes on a Windows machine that holds WINDOWS_FILES. Every path follows Windows' rules, through ntpath."""
    folders = {}
    for file in WINDOWS_FILES:
        path = file
        while (parent := ntpath.dirname(path)) != path:
            folders.setdefault(parent, set()).add(ntpath.basename(path))
            path = parent
    files = {ntpath.normcase(file) for file in WINDOWS_FILES}
    by_case = {ntpath.normcase(folder): sorted(entries) for folder, entries in folders.items()}

    def key(path):
        # Windows finds a share with or without its last backslash.
        drive, rest = ntpath.splitdrive(ntpath.normcase(path))
        assert rest or not drive.endswith(":"), f"{path!r} is the current folder of a drive"
        return drive + (rest or "\\")

    path = types.SimpleNamespace(**{name: getattr(ntpath, name) for name in ntpath.__all__ if hasattr(ntpath, name)})
    path.expanduser = lambda value: value.replace("~", "C:\\Users\\me", 1) if value.startswith("~") else value
    path.abspath = lambda value: ntpath.normpath(ntpath.join("C:\\ComfyUI", value))
    path.isdir = lambda value: key(value) in by_case
    path.isfile = lambda value: key(value) in files
    path.getsize = lambda value: 2
    fake_os = types.SimpleNamespace(path=path, name="nt", sep="\\", listdir=lambda value: by_case[key(value)])
    monkeypatch.setattr(import_pack("utils.server_routes"), "os", fake_os)


@pytest.mark.parametrize(
    "folders",
    [
        ["C:\\renders\\shot", "C:\\renders", "C:\\", ""],
        ["C:/renders/", "C:\\", ""],
        ["\\\\nas\\jobs\\renders", "\\\\nas\\jobs\\", ""],
        ["//nas/jobs/renders", "\\\\nas\\jobs\\", ""],
        ["\\\\nas\\jobs", ""],
    ],
)
def test_up_on_windows(windows, folders):
    """Up asks for the parent in the response, until that is empty: the list of drives."""
    path, *parents = folders
    for parent in parents:
        status, data = _browse(path)
        assert (status, data["path"], data["parent"]) == (200, ntpath.normpath(path), parent)
        path = parent
    assert "C:\\" in _names(_browse("")[1])


@pytest.mark.parametrize("path", ["C:", "c:", "C:\\", "C:/"])
def test_a_bare_drive_is_its_root(windows, path):
    status, data = _browse(path, extensions="exr")
    assert (status, data["path"].upper(), _names(data)) == (200, "C:\\", ["renders", "Users", "root.exr"])


@pytest.mark.parametrize(
    ("path", "folder", "selected"),
    [
        ("C:\\root.exr", "C:\\", "root.exr"),
        ("C:/renders/shot/A.EXR", "C:\\renders\\shot", "a.exr"),
        ("\\\\nas\\jobs\\renders\\a.exr", "\\\\nas\\jobs\\renders", "a.exr"),
        ("C:\\shot_####.exr", "C:\\", None),
        ("\\\\nas\\jobs\\gone\\a.exr", "\\\\nas\\jobs\\", None),
        ("\\\\offline\\jobs\\a.exr", "C:\\Users\\me", None),
        ("Z:\\renders\\a.exr", "C:\\Users\\me", None),
        ("path/to/image.exr", "C:\\Users\\me", None),
    ],
)
def test_first_opening_on_windows(windows, path, folder, selected):
    status, data = _browse(path, extensions="exr", start="1")
    assert (status, data["path"], data.get("selected")) == (200, folder, selected)
