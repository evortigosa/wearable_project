"""
Wearable Data Processing and Modeling project
Filesystem helpers for the chunk converter: umask-respecting atomic writes, fsync and hashing.
Files and directories are created with ``open``/``os.mkdir`` semantics so the umask (and any default ACL) decides
their permissions. ``tempfile.mkstemp``/``mkdtemp`` are avoided on purpose: they create owner-only modes, and a
rename would carry those modes into published data that labmates must be able to read.
"""


from __future__ import annotations
import csv
import hashlib
import json
import os
import secrets
import shutil
import sys
from pathlib import Path
from typing import Any


def raise_csv_field_limit() -> None:
    """Payload cells reach tens of megabytes; the csv module's default 128 KiB field limit would reject them."""

    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def fsync_path(path: Path) -> None:
    flags = os.O_RDONLY | (os.O_DIRECTORY if path.is_dir() else 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    except OSError:
        # Some network filesystems reject fsync on directories; file data is still fsynced separately.
        if not path.is_dir():
            raise
    finally:
        os.close(fd)


def new_temporary_file(directory: Path, prefix: str, suffix: str = ".tmp") -> Path:
    for _ in range(100):
        path = directory / f"{prefix}{secrets.token_hex(8)}{suffix}"
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"could not create a temporary file in {directory}")


def new_directory(parent: Path, prefix: str) -> Path:
    for _ in range(100):
        path = parent / f"{prefix}{secrets.token_hex(8)}"
        try:
            os.mkdir(path)
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"could not create a directory in {parent}")


def atomic_write_bytes(destination: Path, payload: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = new_temporary_file(destination.parent, prefix=f".{destination.name}.")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def atomic_write_json(destination: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n"
    atomic_write_bytes(destination, text.encode("utf-8"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def remove_tree(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)
