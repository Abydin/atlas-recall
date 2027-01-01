"""Validate private SQLite graph storage before SQLite opens any path.

Local SQLite opens paths itself, so these checks are not a sandbox against
malicious processes running as the very same user. A private owner-owned
directory prevents other users from replacing files while SQLite operates.
Windows lacks POSIX ownership/mode semantics here; regular/link and path
checks still apply, but use a user-private profile secured by OS ACLs.
"""
from __future__ import annotations

import os
from pathlib import Path
import stat

SIDECARS = ("-wal", "-shm", "-journal")


class UnsafeGraphStorage(ValueError):
    """Refused graph storage; no permissions or existing files were changed."""


def _refuse(path, reason):
    raise UnsafeGraphStorage(
        f"unsafe graph storage ({reason}): {path}; leave existing files untouched "
        "and use a private owner-controlled directory, then run `recall index`"
    )


def _identity(st):
    return st.st_dev, st.st_ino


def _owned_private(st, path):
    if os.name == "posix":
        if st.st_uid != os.geteuid():
            _refuse(path, "not owned by the current user")
        if stat.S_IMODE(st.st_mode) & 0o077:
            _refuse(path, "group/other permissions are not private")


def directory(path: Path, *, create: bool = False, private: bool = True) -> Path:
    """Check every existing ancestor; create only missing components at 0700.

    Shared read-only ancestors (e.g. /Users) are fine. Shared writable
    ancestors are refused except sticky system temporary directories.
    Never chmod existing paths or follow a symlink/reparse-point ancestor.
    """
    path = Path(path).absolute()
    if ".." in path.parts:
        _refuse(path, "parent traversal")
    anchor = Path(path.anchor)
    cursor = anchor
    for component in path.parts[1:]:
        cursor /= component
        try:
            st = cursor.lstat()
        except FileNotFoundError:
            if not create:
                raise
            try:
                cursor.mkdir(mode=0o700)
            except FileExistsError:
                pass
            st = cursor.lstat()
        if not stat.S_ISDIR(st.st_mode) or _reparse(st):
            _refuse(cursor, "not a regular directory")
        if os.name == "posix" and stat.S_IMODE(st.st_mode) & 0o022:
            sticky = bool(st.st_mode & stat.S_ISVTX)
            if cursor == path or not sticky or st.st_uid not in (0, os.geteuid()):
                _refuse(cursor, "writable by other users")
    if path.resolve(strict=True) != path:
        _refuse(path, "noncanonical or symlinked directory")
    final = path.lstat()
    if private:
        _owned_private(final, path)
    elif os.name == "posix" and final.st_uid != os.geteuid():
        _refuse(path, "legacy directory is not owned by current user")
    return path


def _reparse(st):
    # On Windows, junctions and symlink reparse points must not redirect SQLite.
    return bool(getattr(st, "st_file_attributes", 0) & 0x400)


def _regular(st, path):
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or _reparse(st):
        _refuse(path, "not a regular singly-linked file")
    _owned_private(st, path)
    return st


def file(path: Path, *, optional: bool = True):
    path = Path(path)
    try:
        return _regular(path.lstat(), path)
    except FileNotFoundError:
        if not optional:
            raise
        return None


def validate(db_path: Path, *, create_parent=False, private_parent=True, require_db=False):
    path = Path(db_path).absolute()
    directory(path.parent, create=create_parent, private=private_parent)
    main = file(path, optional=not require_db)
    for suffix in (*SIDECARS, ".lock"):
        side_path = Path(str(path) + suffix)
        side = file(side_path)
        if main is None and side is not None and suffix != ".lock":
            _refuse(side_path, "SQLite sidecar without a database")
    return path, main


def open_private(path: Path):
    """Create or open a single regular private file, without truncation."""
    path = Path(path)
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    before = file(path)
    if before is None:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            before = file(path, optional=False)
            fd = os.open(path, flags)
    else:
        fd = os.open(path, flags)
    try:
        opened = _regular(os.fstat(fd), path)
        current = file(path, optional=False)
        if _identity(opened) != _identity(current) or (before is not None and
                _identity(before) != _identity(opened)):
            _refuse(path, "file identity changed while opening")
    except BaseException:
        os.close(fd)
        raise
    return fd
