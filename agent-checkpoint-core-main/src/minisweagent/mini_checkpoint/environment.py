"""Explicit Docker ownership, streamed filesystem manifests and quiescence checks."""
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from minisweagent.environments.docker import DockerEnvironment
from minisweagent.mini_checkpoint.storage import CHUNK, MAX_JSON, Pack, canonical

VOLATILE = {'etc/mtab', 'etc/hostname', 'etc/hosts', 'etc/resolv.conf', '.dockerenv'}


def safe_path(name: str) -> str:
    name = name.removeprefix('./').rstrip('/')
    if not name or name.startswith('/') or '..' in PurePosixPath(name).parts or '\x00' in name:
        raise ValueError('Unsafe archive path')
    return name


def validate_config(config: dict) -> None:
    if config.get('executable', 'docker') != 'docker':
        raise ValueError('Joined restore uses only the host-selected docker executable')
    for option in config.get('run_args', ['--rm']):
        if option != '--rm' and not re.fullmatch(r'--(?:cpus=[0-9.]+|memory=[0-9]+[kKmMgG]?|network=(?:none|bridge|default))', option):
            raise ValueError('Unsupported Docker run option: ' + option)
    for key in config.get('env', {}):
        from minisweagent.mini_checkpoint.agent_adapter import SECRET
        if SECRET.search(key):
            raise ValueError('Inject secret variables with forward_env, not persistent env config')


class QuiescenceError(ValueError):
    """The task environment is not a restorable decision boundary yet."""


class DockerIO:
    def __init__(self, env: DockerEnvironment):
        if type(env) is not DockerEnvironment:
            raise ValueError('Only exact DockerEnvironment is supported')
        validate_config(env.config.model_dump(mode="json"))
        self.env = env
        self.executable = env.config.executable

    def call(self, *args: str) -> str:
        return subprocess.run([self.executable, *args], check=True, capture_output=True, text=True, timeout=120).stdout

    def inspect(self) -> dict:
        return json.loads(self.call('inspect', self.env.container_id))[0]

    def validate(self, *, require_quiescence: bool = True) -> dict:
        info = self.inspect()
        if info['Mounts']:
            raise ValueError('Mounted filesystems are unsupported')
        if not info['State']['Running'] or info['State']['Paused']:
            raise ValueError('Container is not running normally')
        if info['Config'].get('Cmd') != ['sleep', self.env.config.container_timeout]:
            raise ValueError('Only a plain sleep management process is supported')
        lines = self.call('top', self.env.container_id, '-eo', 'pid,ppid,args').strip().splitlines()[1:]
        processes = [line.split(None, 2) for line in lines]
        manager = next((process for process in processes if int(process[0]) == info['State']['Pid']), None)
        if manager is None or len(manager) != 3 or manager[2] not in {
            f'sleep {self.env.config.container_timeout}',
            f'/bin/sleep {self.env.config.container_timeout}',
            f'/usr/bin/sleep {self.env.config.container_timeout}',
        }:
            raise ValueError('Only a plain sleep management process is supported')
        if require_quiescence:
            if len(processes) != 1:
                raise QuiescenceError('Task processes are still running; checkpoint refused')
        allowed = 'core fd full mqueue null ptmx pts random shm stderr stdin stdout tty urandom zero console'.split()
        exclusions = ' '.join('! -name ' + name for name in allowed)
        self.call('exec', self.env.container_id, 'sh', '-c', 'test -z "$(find /dev/shm -mindepth 1 -print -quit)" && test -z "$(find /dev -mindepth 1 -maxdepth 1 ' + exclusions + ' -print -quit)"')
        image = json.loads(self.call('image', 'inspect', info['Image']))[0]
        if image['Config'].get('Volumes'):
            raise ValueError('Image-declared volumes are unsupported')
        return {'image_id': info['Image'], 'platform': image['Os'] + '/' + image['Architecture'],
                'mounts': info['Mounts'], 'network_mode': info['HostConfig']['NetworkMode'],
                'image_env': sorted(info['Config'].get('Env', [])), 'image_workdir': image['Config'].get('WorkingDir', '')}

    def scan(self, previous: dict, pack: Pack | None, secrets: list[bytes], quota: int) -> dict:
        """Hash every exported byte; store only content differing from the parent manifest."""
        process = subprocess.Popen([self.executable, 'export', self.env.container_id], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        result, total = {}, 0
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                for entry in archive:
                    if entry.name in ('.', './', '/'):
                        continue
                    name = safe_path(entry.name)
                    if name in VOLATILE or name.split('/')[0] in {'dev', 'proc', 'sys'}:
                        continue
                    record = {'mode': entry.mode, 'uid': entry.uid, 'gid': entry.gid, 'mtime': 0 if name == 'etc' else entry.mtime}
                    if entry.isfile():
                        sensitive = {'.env', '.env.local', 'credentials', '.git-credentials', 'id_rsa', 'id_ed25519'}
                        parts = PurePosixPath(name).parts
                        tracked_test_fixture = (
                            parts[:3] == ('testbed', 'tests', 'test_apps')
                            and PurePosixPath(name).name == '.env'
                        )
                        if (set(parts) & {'.ssh', '.aws'} or
                                (PurePosixPath(name).name in sensitive and not tracked_test_fixture)):
                            raise ValueError('Credential file paths are unsupported: ' + name)
                        total += entry.size
                        if total > quota:
                            raise ValueError('Export quota exceeded')
                        sha = hashlib.sha256()
                        with tempfile.TemporaryFile() as staged:
                            source = archive.extractfile(entry)
                            remaining, tail = entry.size, b''
                            while remaining:
                                block = source.read(min(CHUNK, remaining))
                                if not block:
                                    raise ValueError('Truncated Docker export')
                                combined = tail + block
                                if any(s in combined for s in secrets):
                                    raise ValueError('Credential detected in container files')
                                tail = combined[-max([len(s) for s in secrets] + [1]):]
                                sha.update(block)
                                staged.write(block)
                                remaining -= len(block)
                            record.update(type='file', size=entry.size, sha256=sha.hexdigest())
                            old = previous.get(name, {})
                            if old.get('sha256') == record['sha256']:
                                if 'ref' in old:
                                    record['ref'] = old['ref']
                            elif pack is not None:
                                staged.seek(0)
                                record['ref'] = pack.add(staged, entry.size, secrets)
                    elif entry.isdir():
                        record['type'] = 'dir'
                    elif entry.issym():
                        record.update(type='symlink', link=entry.linkname)
                    elif entry.islnk():
                        record.update(type='hardlink', link=safe_path(entry.linkname))
                    else:
                        raise ValueError('Unsupported special file in Docker export: ' + name)
                    if name in result:
                        raise ValueError('Duplicate archive path')
                    result[name] = record
            if process.wait(timeout=120):
                raise ValueError('Docker export failed')
            return result
        finally:
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            process.wait()

    def pause(self) -> None:
        self.call('pause', self.env.container_id)

    def unpause(self) -> None:
        self.call('unpause', self.env.container_id)

    def close(self) -> None:
        if self.env.container_id is not None:
            result = subprocess.run([self.executable, 'rm', '-f', self.env.container_id], capture_output=True, text=True, timeout=120)
            if result.returncode and 'No such container' not in result.stderr:
                result.check_returncode()
            self.env.container_id = None

    def apply(self, previous: dict, current: dict, pack: Pack, staging: Path) -> None:
        """Produce a bounded tar for a guest-side extractor which rejects symlink parents."""
        changes = {name: value for name, value in current.items() if value != previous.get(name) or value['type'] == 'hardlink'}
        deletions = sorted(set(previous) - set(current), key=lambda x: (-x.count('/'), x))
        payload = staging / 'layer.tar'
        with tarfile.open(payload, 'w') as archive:
            for name, record in sorted(changes.items(), key=lambda item: ({'dir': 0, 'file': 1, 'symlink': 2, 'hardlink': 3}[item[1]['type']], item[0].count('/'), item[0])):
                safe_path(name)
                entry = tarfile.TarInfo(name)
                entry.mode, entry.uid, entry.gid, entry.mtime = (record[k] for k in ('mode', 'uid', 'gid', 'mtime'))
                kind = record['type']
                if kind == 'file':
                    ref = record.get('ref')
                    if ref is None:
                        # Same base content with only metadata changed; update metadata in guest.
                        continue
                    entry.size = record['size']
                    with tempfile.TemporaryFile() as data:
                        pack.verify(ref, data)
                        data.seek(0)
                        archive.addfile(entry, data)
                elif kind == 'dir':
                    entry.type = tarfile.DIRTYPE
                    archive.addfile(entry)
                elif kind in ('symlink', 'hardlink'):
                    entry.type = tarfile.SYMTYPE if kind == 'symlink' else tarfile.LNKTYPE
                    entry.linkname = record['link']
                    archive.addfile(entry)
                else:
                    raise ValueError('Unsupported file type')
        controls = {'deletions': deletions, 'metadata': {n: r for n, r in current.items() if n in changes or r['type'] == 'dir'}}
        interpreter = self.call('exec', self.env.container_id, 'sh', '-c', 'command -v python3 || command -v Rscript || true').strip()
        if interpreter.endswith('/Rscript'):
            self.apply_r(payload, changes, controls)
            payload.unlink()
            return
        if not interpreter:
            raise ValueError('Restore requires the base image to include Python or base R')
        raw = canonical(controls)
        if len(raw) > MAX_JSON:
            raise ValueError('Layer metadata quota exceeded')
        wire = staging / 'wire.bin'
        with wire.open('wb') as target, payload.open('rb') as source:
            target.write(len(raw).to_bytes(8, 'big'))
            target.write(raw)
            shutil.copyfileobj(source, target, CHUNK)
        with wire.open('rb') as source:
            subprocess.run([self.executable, 'exec', '-i', '-e', 'PYTHONDONTWRITEBYTECODE=1', self.env.container_id, 'python3', '-c', RESTORE], stdin=source, check=True, capture_output=True, timeout=120)
        wire.unlink()
        payload.unlink()

    def apply_r(self, payload: Path, changes: dict, controls: dict) -> None:
        """Base-R fallback; no packages or interpreters are installed in the task."""
        from uuid import uuid4
        guest = '/tmp/.mini-checkpoint-' + uuid4().hex + '.tar'
        self.call('cp', str(payload), self.env.container_id + ':' + guest)
        q = lambda value: json.dumps(value, ensure_ascii=False)
        script = [R_RESTORE]
        for name in controls['deletions']:
            script.append(f'remove(path({q(name)}))')
        files = []
        for name, record in sorted(changes.items(), key=lambda item: (item[1]['type'] != 'dir', item[0].count('/'), item[0])):
            p = f'path({q(name)})'
            if record['type'] == 'dir':
                script.append(f'prepare_dir({p})')
            elif record['type'] != 'file' or record.get('ref') is not None:
                script.append(f'remove({p}); prepare_dir(dirname({p}))')
                if record['type'] == 'file':
                    files.append(name)
        if files:
            script.append(f'utils::untar({q(guest)}, files=c({",".join(q(name) for name in files)}), exdir="/")')
        for name, record in changes.items():
            p = f'path({q(name)})'
            if record['type'] == 'symlink':
                script.append(f'stopifnot(file.symlink({q(record["link"])}, {p}))')
            elif record['type'] == 'hardlink':
                target = f'path({q(record["link"])})'
                script.append(f'stopifnot(!nzchar(Sys.readlink({target})), file.link({target}, {p}))')
        script.append(f'remove({q(guest)})')
        for name, record in sorted(controls['metadata'].items(), key=lambda item: -item[0].count('/')):
            p = f'path({q(name)})'
            if record['type'] != 'symlink':
                script.append(f'stopifnot(Sys.chmod({p}, {q(oct(record["mode"])[2:])}, use_umask=FALSE))')
            script.append(f'run("chown", c("-h", "--", {q(str(record["uid"])+":"+str(record["gid"]))}, {p}))')
            script.append(f'run("touch", c("-h", "-d", {q("@"+str(record["mtime"]))}, "--", {p}))')
        subprocess.run([self.executable, 'exec', '-i', '-e', 'TMPDIR=/dev/shm', self.env.container_id, 'Rscript', '--vanilla', '-'],
                       input='\n'.join(script), text=True, capture_output=True, check=True, timeout=120)


RESTORE = '''
import json,os,stat,sys,tarfile,shutil
size=int.from_bytes(sys.stdin.buffer.read(8),'big')
if size > 64*1024**2: raise ValueError('metadata quota')
control=json.loads(sys.stdin.buffer.read(size))
def path(name):
 if not name or name.startswith('/') or '..' in name.split('/'): raise ValueError('unsafe path')
 p='/' + name
 parent=os.path.dirname(p)
 while parent != '/':
  if os.path.islink(parent): raise ValueError('symlink parent')
  parent=os.path.dirname(parent)
 return p
def remove(p):
 if os.path.isdir(p) and not os.path.islink(p): shutil.rmtree(p)
 elif os.path.lexists(p): os.unlink(p)
for name in control['deletions']: remove(path(name))
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
 for item in archive:
  p=path(item.name)
  if item.isdir():
   if os.path.lexists(p) and (os.path.islink(p) or not os.path.isdir(p)): remove(p)
   os.makedirs(p,exist_ok=True)
  else:
   remove(p)
   os.makedirs(os.path.dirname(p),exist_ok=True)
   if item.isfile():
    with open(p,'xb') as out: shutil.copyfileobj(archive.extractfile(item),out,1024*1024)
   elif item.issym(): os.symlink(item.linkname,p)
   elif item.islnk():
    target=path(item.linkname)
    if os.path.islink(target): raise ValueError('hardlink to symlink')
    os.link(target,p)
   else: raise ValueError('special file')
for name,meta in sorted(control['metadata'].items(),key=lambda x:-x[0].count('/')):
 p=path(name)
 if meta['type']!='symlink': os.chmod(p,meta['mode'])
 os.chown(p,meta['uid'],meta['gid'],follow_symlinks=False)
 os.utime(p,(meta['mtime'],meta['mtime']),follow_symlinks=False)
'''


R_RESTORE = '''
path <- function(name) {
 if (!nzchar(name) || startsWith(name, "/") || any(strsplit(name, "/", fixed=TRUE)[[1]] == "..")) stop("unsafe path")
 p <- paste0("/", name); parent <- dirname(p)
 while (parent != "/") {
  if (nzchar(Sys.readlink(parent))) stop("symlink parent")
  parent <- dirname(parent)
 }
 p
}
remove <- function(p) { if (file.exists(p) || nzchar(Sys.readlink(p))) stopifnot(unlink(p, recursive=TRUE) == 0L) }
prepare_dir <- function(p) {
 if (nzchar(Sys.readlink(p)) || (file.exists(p) && !dir.exists(p))) remove(p)
 if (!dir.exists(p)) stopifnot(dir.create(p, recursive=TRUE))
}
run <- function(command, args) { stopifnot(system2(command, shQuote(args)) == 0L) }
'''
