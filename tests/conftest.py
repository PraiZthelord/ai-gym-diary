"""Safety lock: no test may open, copy, rename or delete files in the private folder.

It uses a Python audit hook, which Python calls before the operations listed in
PATH_ARGS. It starts when pytest loads this file, so it also covers fixtures of any scope.

It can't see SQLite's ATTACH command or other programs started by a test.
"""

import os
import sys
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest

from gym_diary.db import DEFAULT_DB_PATH


def _real_path(path) -> str:
    name = os.fsdecode(path).removeprefix("\\\\?\\")
    if name.startswith("file:"):
        name = url2pathname(urlsplit(name).path)
    return os.path.normcase(os.path.realpath(name))


PRIVATE_FOLDER = _real_path(DEFAULT_DB_PATH.parent) + os.sep


# Audit event -> how many of its first arguments are paths
PATH_ARGS = {
    "open": 1,
    "sqlite3.connect": 1,
    "_winapi.CopyFile2": 2,  # shutil.copy2 on Windows
    "os.rename": 2,  # also os.replace
    "os.remove": 1,
    "shutil.rmtree": 1,
}


def _block_private_folder(event, args):
    for arg in args[: PATH_ARGS.get(event, 0)]:
        if isinstance(arg, int):
            continue  # an already open file, not a path
        try:
            path = _real_path(arg)
        except (TypeError, ValueError, OSError):
            continue  # not a usable path, so the operation fails anyway
        if (path + os.sep).startswith(PRIVATE_FOLDER):
            pytest.fail(f"a test tried to use the private folder ({event})")


sys.addaudithook(_block_private_folder)
