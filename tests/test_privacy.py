"""Real diary data must never reach git, and tests must never open it."""

import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from gym_diary import db

ROOT = Path(__file__).resolve().parents[1]

PRIVATE_FILE = re.compile(
    r"^data/private/"
    r"|\.(db|db3|sqlite|sqlite3)([-.][^/]*)?$"
    r"|\.log(\.[^/]*)?$"
    r"|(^|/)logs/"
    r"|(^|/)\.env(\.[^/]*)?$",
    re.IGNORECASE,
)

needs_git = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout")


def git(*args):
    return subprocess.run(
        ["git", "-c", "core.quotePath=off", *args],
        cwd=ROOT,
        check=False,  # the tests look at the exit code themselves
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def private_files(listing):
    return sorted({p for p in listing.splitlines() if PRIVATE_FILE.search(p.strip('"'))})


@needs_git
@pytest.mark.parametrize(
    "path",
    [
        "data/private/diary.db",
        "data/private/notes.txt",
        "data/private/exports/march.csv",
        "diary.db",
        "data/demo/fake_diary.db",
        "src/gym_diary/copy.sqlite",
        "backup.sqlite3",
        "diary.db-journal",
        "diary.db-wal",
        "diary.db-shm",
        "copy.sqlite-journal",
        "backup.sqlite3-wal",
        "diary.db3",
        "diary.db3-wal",
        "diary.db3.bak",
        "diary.db.bak",
        "copy.sqlite.old",
        "backup.sqlite3.bak",
        "app.log",
        "app.log.1",
        "logs/today.txt",
        ".env",
        ".env.local",
    ],
)
def test_git_ignores_private_files(path):
    # --no-index: test the rule itself, even if the file was already added to git
    assert git("check-ignore", "--no-index", path).returncode == 0, f"git does not ignore {path}"
    # -v shows which rule decided. It must be the project's own, not a setting on this
    # computer. (Don't rely on the exit code here: -v also reports "!" un-ignore rules.)
    rule = git("check-ignore", "--no-index", "-v", path).stdout
    assert rule.startswith(".gitignore:")


@needs_git
@pytest.mark.parametrize("path", ["src/gym_diary/db.py", "data/demo/README.md", "CLAUDE.md"])
def test_git_does_not_ignore_project_files(path):
    assert git("check-ignore", "--no-index", path).returncode == 1


@needs_git
def test_no_private_files_in_git_now():
    result = git("ls-files")
    assert result.returncode == 0, result.stderr
    assert "src/gym_diary/db.py" in result.stdout.splitlines()  # the listing works
    assert private_files(result.stdout) == []


@needs_git
def test_no_private_files_anywhere_in_git_history():
    # -m looks inside merges, --no-renames lists the old name of a renamed file
    result = git("log", "--all", "-m", "--no-renames", "--name-only", "--format=")
    assert result.returncode == 0, result.stderr
    assert "src/gym_diary/db.py" in result.stdout.splitlines()  # the listing works
    assert private_files(result.stdout) == []


def test_private_file_check_finds_the_right_names():
    private = ["data/private/a.txt", "x/y.db", "y.DB-wal", "z.sqlite3", "a.log", "logs/a", ".env"]
    private += ["d.db.bak", "d.db3", "d.db3.bak", "d.sqlite.old", "a.log.1", ".env.local"]
    normal = ["src/gym_diary/db.py", "tests/test_db.py", "data/demo/README.md", "catalog.md"]
    assert private_files("\n".join(private + normal)) == sorted(private)


def test_default_diary_is_in_the_private_folder():
    assert db.DEFAULT_DB_PATH.parent == ROOT / "data" / "private"


# Made-up file that never exists: if the lock is broken, the attempts below fail without
# creating anything or touching the real diary.
LOCK_TEST_FILE = db.DEFAULT_DB_PATH.with_name("lock-test.db")
LOCK_TEST_URI = f"{LOCK_TEST_FILE.as_uri()}?mode=ro"


def locked():
    return pytest.raises(pytest.fail.Exception, match="private folder")


@pytest.fixture(scope="module")
def opened_in_module_fixture():
    # Fixtures like this one run before each test's own setup.
    with locked():
        sqlite3.connect(LOCK_TEST_URI, uri=True)
    return True


def test_lock_covers_module_fixtures(opened_in_module_fixture):
    assert opened_in_module_fixture


def test_lock_covers_plain_file_opens():
    with locked(), open(LOCK_TEST_FILE):
        pass
    with locked():
        LOCK_TEST_FILE.read_bytes()


def test_lock_covers_databases():
    with locked():
        sqlite3.connect(LOCK_TEST_URI, uri=True)
    with locked():
        sqlite3.Connection(LOCK_TEST_URI, uri=True)
    # Only reached if the lock works, so this never opens the real diary.
    with locked():
        db.connect()


def test_lock_covers_copying_out(tmp_path):
    with locked():
        shutil.copy2(LOCK_TEST_FILE, tmp_path / "copy.db")


@pytest.mark.skipif(
    sys.platform != "win32" or sys.version_info < (3, 12),
    reason="elsewhere copy2 uses plain opens, which are tested above",
)
def test_lock_covers_copying_in(tmp_path):
    with locked():
        shutil.copy2(tmp_path / "missing.db", LOCK_TEST_FILE)


def test_lock_covers_renaming_and_deleting(tmp_path):
    with locked():
        os.replace(LOCK_TEST_FILE, tmp_path / "moved.db")
    with locked():
        os.replace(tmp_path / "missing.db", LOCK_TEST_FILE)
    with locked():
        os.remove(LOCK_TEST_FILE)
    with locked():
        shutil.rmtree(LOCK_TEST_FILE.with_name("lock-test-folder"))


def test_lock_allows_other_files(tmp_path):
    path = tmp_path / "ok.db"
    db.connect(path).close()
    shutil.copy2(path, tmp_path / "copy.db")
    os.replace(tmp_path / "copy.db", tmp_path / "moved.db")
    assert (tmp_path / "moved.db").read_bytes() == path.read_bytes()
    os.remove(path)
