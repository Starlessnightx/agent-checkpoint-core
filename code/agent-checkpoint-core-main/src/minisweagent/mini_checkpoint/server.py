"""Optional localhost-only, read-only Repository HTTP interface."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from minisweagent.mini_checkpoint.repository import Repository, Unavailable
from minisweagent.mini_checkpoint.monitor import PAGE, evolution_snapshot, overview
from minisweagent.mini_checkpoint.storage import canonical
from minisweagent.mini_checkpoint.tree_storage import file_hash


def make_server(repository: Repository, port: int = 8765, *, evolution: Path | None = None) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            raw = canonical(value)
            if len(raw) > 4 * 1024**2:
                status, raw = 413, b'{"error":"response quota exceeded"}'
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            uri = urlsplit(self.path)
            parts = [value for value in uri.path.split('/') if value]
            args = {k: v[-1] for k, v in parse_qs(uri.query).items()}
            limit = int(args.get('limit', 50)) if args.get('limit', '50').isdigit() and len(args.get('limit', '50')) <= 3 else 0
            try:
                if parts in ([], ['monitor']):
                    raw = PAGE.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(raw)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if parts == ['monitor', 'state']:
                    result = overview(repository, args.get('task_id'))
                    result['evolution'] = evolution_snapshot(evolution)
                elif parts == ['batches']:
                    result = repository.list_batches(args.get('cursor'), limit)
                elif parts == ['runs']:
                    result = repository.list_runs(args.get('batch_id'), args.get('task_id'), args.get('status'), args.get('cursor'), limit)
                elif len(parts) == 2 and parts[0] == 'runs':
                    result = repository.get_run(parts[1])
                elif len(parts) == 3 and parts[0] == 'runs' and parts[2] == 'events':
                    result = repository.list_events(parts[1], int(args.get('after_seq', -1)), limit)
                elif len(parts) == 2 and parts[0] == 'checkpoints':
                    result = repository.get_checkpoint(parts[1])
                elif len(parts) == 3 and parts[0] == 'checkpoints' and parts[2] == 'children':
                    result = repository.children(parts[1], args.get('cursor'), limit)
                elif len(parts) == 3 and parts[0] == 'checkpoints' and parts[2] == 'restore-plan':
                    result = repository.resolve_restore_plan(parts[1])
                elif len(parts) == 3 and parts[0] == 'checkpoints' and parts[2] == 'events':
                    result = repository.logical_events(parts[1], int(args.get('after_seq', -1)), limit)
                elif len(parts) == 2 and parts[0] == 'branches':
                    result = repository.get_branch(parts[1])
                elif len(parts) == 2 and parts[0] == 'artifacts':
                    descriptor = repository.artifact(parts[1])
                    path = repository.payloads.path(descriptor['path'])
                    if file_hash(path, repository.quota) != (descriptor['size'], descriptor['sha256']):
                        raise Unavailable('Artifact checksum mismatch')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/octet-stream')
                    self.send_header('Content-Length', str(descriptor['size']))
                    self.send_header('ETag', '"' + descriptor['sha256'] + '"')
                    self.end_headers()
                    with path.open('rb') as stream:
                        while block := stream.read(1024**2):
                            self.wfile.write(block)
                    return
                else:
                    self.send_json(404, {'error': 'unknown read-only endpoint'})
                    return
                self.send_json(200, result)
            except (ValueError, KeyError, FileNotFoundError) as failure:
                self.send_json(409 if isinstance(failure, Unavailable) else 400, {'error': str(failure)})

        def no_write(self):
            self.send_response(405)
            self.send_header('Allow', 'GET')
            self.end_headers()

        do_POST = do_PUT = do_PATCH = do_DELETE = no_write

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def serve(repository: Repository, port: int = 8765, *, evolution: Path | None = None) -> None:
    server = make_server(repository, port, evolution=evolution)
    try:
        print(json.dumps({'read_only': True, 'url': f'http://127.0.0.1:{server.server_port}'}), flush=True)
        server.serve_forever()
    finally:
        server.server_close()
