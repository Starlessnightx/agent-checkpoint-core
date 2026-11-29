"""Host-side Harbor agent. Checkpoint containers remain mount-free and isolated."""
import asyncio
import json
import os
import shlex
import shutil
import sys
from pathlib import Path

from harbor.agents.base import BaseAgent

from minisweagent.mini_checkpoint.storage import atomic_json, read_json


class CheckpointHarborAgent(BaseAgent):
    def __init__(self, logs_dir: Path, *, store: str, config: str | None = None,
                 checkpoint: str | None = None, verify_only: bool = False,
                 task_digest: str, verifier_digest: str, every: int = 1,
                 artifact_paths: list[str], quota_bytes: int,
                 intervention: str | None = None, tail_policy: str = 'reject',
                 task_name: str = 'Harbor task', handoff: dict | None = None, worker_source: str | None = None,
                 worker_launcher: list[str] | None = None, worker_source_sha256: str | None = None,
                 harbor_image: str | None = None, **kwargs):
        super().__init__(logs_dir=logs_dir, **kwargs)
        self.worker_source = worker_source
        self.worker_source_sha256 = worker_source_sha256
        self.worker_launcher = worker_launcher or []
        self.options = dict(store=store, config=config, checkpoint=checkpoint,
                            mode='verify' if verify_only else 'execute', every=every,
                            task_digest=task_digest, verifier_digest=verifier_digest,
                            artifact_paths=artifact_paths, quota_bytes=quota_bytes,
                            intervention=intervention, tail_policy=tail_policy, task_name=task_name, handoff=handoff, harbor_image=harbor_image)

    @staticmethod
    def name() -> str:
        return 'mini-tree-checkpoint'

    def version(self) -> str:
        from minisweagent import __version__
        return __version__

    async def setup(self, environment) -> None:
        from harbor.environments.docker.docker import DockerEnvironment
        if not isinstance(environment, DockerEnvironment):
            raise ValueError('Checkpoint Harbor adapter supports local Docker only')
        if environment.os.value != 'linux' or self.mcp_servers or self.skills_dir:
            raise ValueError('Checkpoint Harbor adapter requires plain Linux tasks without MCP or injected skills')
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    async def run(self, instruction, environment, context) -> None:
        work = self.logs_dir / 'checkpoint-work'
        work.mkdir(exist_ok=False)
        if not self.options['checkpoint'] and '/app/' in self.options['artifact_paths']:
            await environment.download_dir('/app', work / 'initial-app')
        request = self.options | {'instruction': instruction, 'trial_id': str(self.context_id)}
        if not self.options['checkpoint']:
            # Harbor 0.20's compose API identifies the image actually used by this trial.
            container = await environment._run_docker_compose_command(['ps', '--quiet', 'main'])
            inspect = await asyncio.create_subprocess_exec('docker', 'inspect', container.stdout.strip(), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            stdout, _ = await inspect.communicate()
            if inspect.returncode:
                raise RuntimeError('Cannot resolve Harbor task image')
            info = json.loads(stdout)[0]
            request['harbor_image'] = info['Image']
            request['harbor_workdir'] = info['Config'].get('WorkingDir') or '/'
            tag = 'mini-checkpoint-base:' + request['harbor_image'].removeprefix('sha256:')
            retain = await asyncio.create_subprocess_exec('docker', 'image', 'tag', request['harbor_image'], tag,
                                                          stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            await retain.communicate()
            if retain.returncode:
                raise RuntimeError('Cannot retain the checkpoint base image')
            atomic_json(self.logs_dir / 'retained-base.json', {'image_id': request['harbor_image'], 'tag': tag})
        atomic_json(work / 'request.json', request)
        with (self.logs_dir / 'checkpoint-worker.log').open('w') as log:
            worker_env = None
            if self.worker_source:
                worker_env = os.environ | {"PYTHONPATH": self.worker_source,
                                           "MINI_HARNESS_SOURCE_SHA256": self.worker_source_sha256}
            process = await asyncio.create_subprocess_exec(*self.worker_launcher, sys.executable, '-m', 'minisweagent.mini_checkpoint.harbor_worker',
                '--request', str(work / 'request.json'), '--output', str(work), stdout=log, stderr=asyncio.subprocess.STDOUT, env=worker_env,
                cwd=str(Path(self.worker_source).parent) if self.worker_source else None)
            try:
                code = await process.wait()
            finally:
                if process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=30)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
                result_path = work / 'checkpoint-result.json'
                if result_path.exists():
                    context.metadata = read_json(result_path)
                    atomic_json(self.logs_dir / 'checkpoint-result.json', context.metadata)
            if code:
                raise RuntimeError(f'Checkpoint worker failed ({code}); see checkpoint-worker.log')
        for value in self.options['artifact_paths']:
            source = work / 'artifacts' / value.strip('/')
            target = value.rstrip('/')
            parent = str(Path(target).parent)
            await environment.exec('mkdir -p -- ' + shlex.quote(parent))
            if source.is_dir():
                await environment.upload_dir(source, target)
            else:
                await environment.upload_file(source, target)
        trajectory = context.metadata.get('trajectory')
        if trajectory:
            shutil.copy2(trajectory, self.logs_dir / 'trajectory.json')
        # Workspace is an artifact handoff, never an alternative tests/ or reward file.
        shutil.rmtree(work / 'artifacts')
