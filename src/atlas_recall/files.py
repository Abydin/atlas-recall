"""Private, atomic file replacements for configuration and reviewed notes."""
from __future__ import annotations

import os
from pathlib import Path
import secrets
import stat


def identity(st):
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _safe_regular(st):
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("refusing a symlink, special file or hard-linked destination")
    return st


def _parent_fd(parent: Path, root: Path):
    if (os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
            and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")):
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for component in parent.relative_to(root).parts:
                next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = next_fd
            return fd
        except BaseException:
            os.close(fd)
            raise
    return None


def atomic_write_bytes(path, data: bytes, *, expected=None, new_only=False, root=None,
                       private=False):
    """Write a complete sibling temp file, fsync and publish atomically.

    For UPDATE, compare the caller's identity for the approved bytes and
    recheck immediately before replacement. ADD uses a no-clobber hardlink
    publication rather than a check-then-overwrite rename. Fail closed on
    unsupported filesystems. POSIX dir_fd anchoring guards against symlinked
    ancestors; other platforms use real path and identity checks.
    """
    path = Path(path).absolute()
    parent = path.parent.resolve(strict=True)
    root = Path(root).resolve(strict=True) if root is not None else parent
    if parent != path.parent and root != parent:
        raise ValueError("refusing symlinked destination parent")
    if parent != root and root not in parent.parents:
        raise ValueError("refusing destination outside allowed root")
    path = parent / path.name
    directory = _parent_fd(parent, root)
    tempname = f".{path.name}.tmp-{secrets.token_hex(12)}"
    temp = parent / tempname

    def getstat():
        try:
            if directory is not None:
                return _safe_regular(os.stat(path.name, dir_fd=directory, follow_symlinks=False))
            return _safe_regular(path.lstat())
        except FileNotFoundError:
            return None

    def release_temp():
        try:
            if directory is not None:
                os.unlink(tempname, dir_fd=directory)
            else:
                temp.unlink()
        except FileNotFoundError:
            pass

    owned_temp = False
    try:
        before = getstat()
        if new_only and before is not None:
            raise ValueError(f"refusing to overwrite existing note: {path}")
        if before is not None and not (before.st_mode & stat.S_IWUSR):
            raise ValueError("refusing to replace a read-only destination")
        initial_id = identity(before) if before is not None else None
        if expected is not None and initial_id != tuple(expected):
            raise ValueError("destination changed since review")
        mode = 0o600 if private or before is None else stat.S_IMODE(before.st_mode)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = (os.open(tempname, flags, 0o600, dir_fd=directory) if directory is not None
              else os.open(temp, flags, 0o600))
        owned_temp = True
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            # Existing private modes remain private; new files default 0600.
            if hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), mode)
            else:
                os.chmod(temp, mode)
            os.fsync(fh.fileno())
        if path.parent.resolve(strict=True) != parent:
            raise ValueError("destination parent changed since review")
        if directory is not None and identity(os.fstat(directory))[:2] != identity(parent.stat())[:2]:
            raise ValueError("destination directory changed since review")
        current = getstat()
        if (identity(current) if current is not None else None) != initial_id:
            raise ValueError("destination changed since review")
        if new_only or before is None:
            if directory is not None:
                os.link(tempname, path.name, src_dir_fd=directory, dst_dir_fd=directory,
                        follow_symlinks=False)
            else:
                os.link(temp, path)
        elif directory is not None:
            os.replace(tempname, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        else:
            os.replace(temp, path)
        if directory is not None:
            try:
                os.fsync(directory)
            except OSError:
                pass  # some filesystems do not support directory fsync
    finally:
        try:
            if owned_temp:
                release_temp()
        finally:
            if directory is not None:
                os.close(directory)
