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


def has_sidecars(db_path: Path) -> bool:
    return any(os.path.lexists(str(db_path) + suffix) for suffix in SIDECARS)


def no_sidecars(db_path: Path) -> None:
    """Never replace a generation with active or orphaned SQLite sidecars."""
    for suffix in SIDECARS:
        path = Path(str(db_path) + suffix)
        if os.path.lexists(path):
            raise UnsafeGraphStorage(
                f"SQLite sidecar exists: {path}; stop graph clients and preserve "
                "the database and sidecars together before retrying a rebuild"
            )


def _revision(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _same_opened_graph(by_path, by_fd, path: Path, *, windows: bool) -> bool:
    """Compare compatible path/handle stat fields without weakening file checks.

    Windows CPython path and descriptor ctime can mean creation and change
    time respectively. Compare their common birth time when both expose it.
    Keep full same-API revisions separately before/after the opened copy.
    """
    path_revision = _revision(_regular(by_path, path))
    fd_revision = _revision(_regular(by_fd, path))
    path_birth = getattr(by_path, "st_birthtime_ns", None)
    fd_birth = getattr(by_fd, "st_birthtime_ns", None)
    if windows and path_birth is not None and fd_birth is not None:
        return (path_revision[:4], path_birth) == (fd_revision[:4], fd_birth)
    return path_revision == fd_revision


def _fsync_dir(path: Path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def backup_and_replace_corrupt_graph(db_path: Path, staged: Path, expected):
    """Make a private independent backup and atomically replace the checked inode.

    Caller holds the real graph's writer lock and has closed the staged DB.
    A complete backup is retained if publication fails. Existing aliases
    and sidecars are refused; no existing path is chmodded.
    """
    import hashlib
    import tempfile

    db_path, before = validate(db_path, require_db=True)
    staged, staged_before = validate(staged, require_db=True)
    if staged.parent != db_path.parent or staged == db_path:
        _refuse(staged, "replacement must be a distinct private sibling")
    if _revision(before) != _revision(expected):
        _refuse(db_path, "graph changed before recovery")
    no_sidecars(db_path)
    no_sidecars(staged)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    old_fd = os.open(db_path, flags)
    completed = False
    backup = backup_inode = None
    try:
        opened = _regular(os.fstat(old_fd), db_path)
        if not _same_opened_graph(before, opened, db_path, windows=os.name == "nt"):
            _refuse(db_path, "graph changed while opening recovery copy")
        fd, name = tempfile.mkstemp(prefix=db_path.name + ".corrupt-", suffix=".bak", dir=db_path.parent)
        backup = Path(name)
        backup_inode = os.fstat(fd)
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as dest, os.fdopen(old_fd, "rb", closefd=False) as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                dest.write(chunk)
                digest.update(chunk)
            dest.flush()
            os.fsync(dest.fileno())
            source.seek(0)
            check = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                check.update(chunk)
            if check.digest() != digest.digest():
                _refuse(db_path, "graph bytes changed while copying")
        # Descriptor-to-descriptor comparisons use the full timestamp and
        # ownership/link validation, including on Windows.
        if _revision(_regular(os.fstat(old_fd), db_path)) != _revision(opened):
            _refuse(db_path, "graph changed while copying")
        if _identity(file(backup, optional=False)) != _identity(backup_inode):
            _refuse(backup, "backup changed during creation")
        _fsync_dir(db_path.parent)
        completed = True
    finally:
        os.close(old_fd)
        if backup is not None and not completed:
            try:
                if _identity(file(backup, optional=False)) == _identity(backup_inode):
                    backup.unlink()
            except (OSError, UnsafeGraphStorage):
                pass
    _, old_now = validate(db_path, require_db=True)
    _, stage_now = validate(staged, require_db=True)
    if _revision(old_now) != _revision(before) or _revision(stage_now) != _revision(staged_before):
        _refuse(db_path, f"graph changed before publication; previous private copy retained: {backup}")
    no_sidecars(db_path)
    no_sidecars(staged)
    try:
        os.replace(staged, db_path)
    except OSError as exc:
        raise UnsafeGraphStorage(
            f"could not atomically replace graph; previous private copy retained: {backup}"
        ) from exc
    _fsync_dir(db_path.parent)
    validate(db_path, require_db=True)
    return backup


def clean_stage(staged: Path, inode) -> None:
    """Clean only a still-present temporary inode we created."""
    try:
        current = file(staged, optional=False)
        if _identity(current) != _identity(inode):
            return
        for suffix in SIDECARS:
            sidecar = Path(str(staged) + suffix)
            if file(sidecar) is not None:
                sidecar.unlink()
        staged.unlink()
    except (OSError, UnsafeGraphStorage):
        pass
