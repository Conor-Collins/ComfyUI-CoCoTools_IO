"""File changes that a loader's cache key (``IS_CHANGED``) must notice."""

from __future__ import annotations

import os
import time
from pathlib import Path


def rewrite_keeping_size_and_mtime(path, data: bytes, in_place: bool = True) -> tuple[os.stat_result, os.stat_result]:
    """Put ``data``, as long as the file, at ``path``, and set the modification time back to what it was.

    This leaves what a rewrite within one modification-time tick leaves: the
    same size and ``st_mtime_ns``. ``in_place`` writes over the file's own
    bytes, keeping its inode; otherwise another file is moved over it, which
    has another inode. Returns the ``os.stat`` before and after. An in-place
    rewrite is repeated until ``st_ctime_ns`` moves, since the kernel sets it
    from a coarse clock.
    """
    path = Path(path)
    before = os.stat(path)
    if len(data) != before.st_size:
        raise ValueError(f"{len(data)} bytes for a file of {before.st_size}")
    while True:
        if in_place:
            with open(path, "r+b") as handle:
                handle.write(data)
        else:
            other = path.with_name(path.name + ".new")
            other.write_bytes(data)
            os.replace(other, path)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = os.stat(path)
        if not in_place or after.st_ctime_ns != before.st_ctime_ns:
            return before, after
        time.sleep(0.001)
