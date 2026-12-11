"""Whole-file artifacts and bounded run-private pack segments, with durable publication."""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from minisweagent.mini_checkpoint.storage import CHUNK, MAX_JSON, atomic_json, canonical, identifier


def new_id() -> str:
    return uuid4().hex


def file_hash(path: Path, maximum: int) -> tuple[int, str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError('Invalid payload path')
    total, sha = 0, hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            total += len(block)
            if total > maximum:
                raise ValueError('Payload quota exceeded')
            sha.update(block)
    return total, sha.hexdigest()


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Payloads:
    def __init__(self, root: Path, quota: int):
        self.root, self.quota = root, quota

    def path(self, relative: str) -> Path:
        path = self.root / relative
        if Path(relative).is_absolute() or '..' in Path(relative).parts or path.resolve() != path.absolute():
            raise ValueError('Unsafe payload path')
        return path

    def stage(self, operation_id: str) -> Path:
        path = self.root / 'staging' / identifier(operation_id)
        path.mkdir(parents=True, exist_ok=False, mode=0o700)
        return path

    def artifact(self, staging: Path, kind: str, source: Path | bytes, artifact_id: str | None = None) -> dict:
        artifact_id = identifier(artifact_id or new_id())
        folder = staging / 'artifacts' / artifact_id
        folder.mkdir(parents=True)
        path = folder / 'payload'
        from minisweagent.mini_checkpoint.agent_adapter import SECRET
        secrets = [v.encode() for k, v in os.environ.items() if SECRET.search(k) and len(v) >= 8]
        def check(data, tail=b''):
            combined = tail + data
            if any(value in combined for value in secrets):
                raise ValueError('Credential in artifact payload')
            return combined[-max([len(v) for v in secrets] + [1]):]
        with path.open('xb') as target:
            if isinstance(source, bytes):
                if len(source) > self.quota:
                    raise ValueError('Payload quota exceeded')
                check(source)
                target.write(source)
            else:
                file_hash(source, self.quota)
                with source.open('rb') as stream:
                    tail = b''
                    while block := stream.read(CHUNK):
                        tail = check(block, tail)
                        target.write(block)
            target.flush()
            os.fsync(target.fileno())
        size, sha = file_hash(path, self.quota)
        value = {'id': artifact_id, 'kind': kind, 'size': size, 'sha256': sha,
                 'path': f'artifacts/{artifact_id}/payload', 'schema': 'mini-tree-artifact-v1'}
        atomic_json(folder / 'descriptor.json', value)
        return value

    def publish(self, staging: Path, checkpoint_id: str, manifest: dict, agent: dict, descriptors: list[dict]) -> None:
        checkpoint = staging / 'checkpoint'
        checkpoint.mkdir()
        atomic_json(checkpoint / 'agent.json', agent)
        atomic_json(checkpoint / 'manifest.json', manifest)
        atomic_json(staging / 'publication.json', {'checkpoint_id': checkpoint_id, 'artifacts': descriptors})
        for item in descriptors:
            source = staging / 'artifacts' / item['id']
            target = self.root / 'artifacts' / item['id']
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError('Immutable artifact ID already published')
            fsync_dir(source)
            os.rename(source, target)
            fsync_dir(target.parent)
        target = self.root / 'checkpoints' / identifier(checkpoint_id)
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            raise ValueError('Immutable checkpoint ID already published')
        fsync_dir(checkpoint)
        os.rename(checkpoint, target)
        fsync_dir(target.parent)


class SegmentPack:
    def __init__(self, repository, staging: Path | None = None):
        self.repository = repository
        self.artifact_id = new_id()
        self.path = staging / 'active.pack' if staging else None
        self.index = {}

    def add(self, source, size: int, secrets: list[bytes]) -> dict:
        if self.path is None or size < 0 or size > self.repository.quota:
            raise ValueError('Invalid segment write')
        with self.path.open('ab') as target:
            offset = target.tell()
            if offset + size > self.repository.quota:
                raise ValueError('Pack quota exceeded')
            sha, remaining, tail = hashlib.sha256(), size, b''
            while remaining:
                block = source.read(min(CHUNK, remaining))
                if not block:
                    raise ValueError('Truncated object')
                combined = tail + block
                if any(secret in combined for secret in secrets):
                    raise ValueError('Credential in pack')
                tail = combined[-max([len(v) for v in secrets] + [1]):]
                sha.update(block)
                target.write(block)
                remaining -= len(block)
            key = sha.hexdigest()
            if key in self.index:
                target.truncate(offset)
                return self.index[key]
            ref = {'pack': self.artifact_id, 'offset': offset, 'size': size, 'sha256': key}
            self.index[key] = ref
            return ref

    def seal(self, payloads: Payloads, staging: Path) -> dict | None:
        if not self.path or not self.path.exists():
            return None
        with self.path.open('rb') as stream:
            os.fsync(stream.fileno())
        return payloads.artifact(staging, 'pack', self.path, self.artifact_id)

    def verify(self, ref: dict, target=None) -> None:
        descriptor = self.repository.artifact(ref['pack'])
        offset, size = ref['offset'], ref['size']
        if descriptor['kind'] != 'pack' or type(offset) is not int or type(size) is not int or min(offset, size) < 0 or offset + size > descriptor['size']:
            raise ValueError('Invalid pack range')
        sha = hashlib.sha256()
        with self.repository.payloads.path(descriptor['path']).open('rb') as stream:
            stream.seek(offset)
            remaining = size
            while remaining:
                block = stream.read(min(CHUNK, remaining))
                if not block:
                    raise ValueError('Truncated segment')
                sha.update(block)
                remaining -= len(block)
                if target:
                    target.write(block)
        if sha.hexdigest() != ref['sha256']:
            raise ValueError('Object checksum mismatch')
