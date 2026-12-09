"""Bounded immutable records, branch-local append packs and exclusive transactions."""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import BinaryIO

MAX_JSON = 64 * 1024**2
CHUNK = 1024**2


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def identifier(value: str) -> str:
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,100}', value):
        raise ValueError('Invalid store identifier')
    return value


def read_json(path: Path) -> dict:
    if path.is_symlink() or path.stat().st_size > MAX_JSON:
        raise ValueError('Invalid or oversized JSON record')
    return json.loads(path.read_bytes())


def atomic_json(path: Path, value: dict, *, indent: int | None = None) -> None:
    raw = (
        canonical(value)
        if indent is None
        else (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent) + '\n').encode()
    )
    if len(raw) > MAX_JSON:
        raise ValueError('JSON quota exceeded')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextlib.contextmanager
def locked(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class Pack:
    """A node references exact offsets; an interrupted append never publishes references."""
    def __init__(self, root: Path, branch: str, quota: int):
        self.root, self.branch, self.quota = root, identifier(branch), quota
        self.path = root / 'packs' / (branch + '.pack')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path = self.path.with_suffix('.index.json')
        self.index = read_json(self.index_path) if self.index_path.exists() else {}

    def add(self, source: BinaryIO, size: int, secrets: list[bytes]) -> dict:
        if size < 0 or size > self.quota:
            raise ValueError('Object quota exceeded')
        with self.path.open('ab') as target:
            start = target.tell()
            if start + size > self.quota:
                raise ValueError('Pack quota exceeded')
            sha = hashlib.sha256()
            remaining, tail = size, b''
            while remaining:
                block = source.read(min(CHUNK, remaining))
                if not block:
                    raise ValueError('Truncated source object')
                combined = tail + block
                if any(secret in combined for secret in secrets):
                    target.truncate(start)
                    raise ValueError('Credential detected in checkpoint content')
                tail = combined[-max([len(s) for s in secrets] + [1]):]
                sha.update(block)
                target.write(block)
                remaining -= len(block)
            target.flush()
            os.fsync(target.fileno())
            key = sha.hexdigest()
            if key in self.index:
                target.truncate(start)
                ref = self.index[key]
                self.verify(ref)
                return ref
            ref = {'pack': self.branch, 'offset': start, 'size': size, 'sha256': key}
            self.index[key] = ref
            atomic_json(self.index_path, self.index)
            return ref

    def verify(self, ref: dict, target: BinaryIO | None = None) -> None:
        path = self.root / 'packs' / (identifier(ref['pack']) + '.pack')
        offset, size = ref['offset'], ref['size']
        if path.is_symlink() or type(offset) is not int or type(size) is not int or min(offset, size) < 0 or size > self.quota:
            raise ValueError('Invalid pack reference')
        if offset + size > path.stat().st_size:
            raise ValueError('Truncated pack')
        sha = hashlib.sha256()
        with path.open('rb') as stream:
            stream.seek(offset)
            remaining = size
            while remaining:
                block = stream.read(min(CHUNK, remaining))
                if not block:
                    raise ValueError('Truncated pack')
                remaining -= len(block)
                sha.update(block)
                if target is not None:
                    target.write(block)
        if sha.hexdigest() != ref['sha256']:
            raise ValueError('Pack checksum mismatch')
