"""Task-declared artifact paths supported by the local checkpoint bridge."""
from pathlib import PurePosixPath


def artifact_paths(values: list) -> list[str]:
    if not values or any(not isinstance(value, str) for value in values):
        raise ValueError('Declare plain file/directory artifact paths in task.toml')
    for value in values:
        path = PurePosixPath(value)
        if (not path.is_absolute() or '..' in path.parts or '\x00' in value
                or str(path) != value.rstrip('/')
                or not any(str(path) == root or str(path).startswith(root + '/') for root in ('/app', '/root/results', '/results', '/workspace/output'))):
            raise ValueError('Unsupported artifact root: ' + value)
    if len(set(values)) != len(values):
        raise ValueError('Duplicate artifact paths')
    paths = [PurePosixPath(value) for value in values]
    if any(parent in child.parents for parent in paths for child in paths):
        raise ValueError('Overlapping artifact paths')
    return list(values)
