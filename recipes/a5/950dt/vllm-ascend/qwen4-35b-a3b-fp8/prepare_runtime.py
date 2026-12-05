"""Apply the pinned Qwen4 FP8 patch to the base image during the build."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def installed_package(name):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f'Cannot locate {name} in the base image')
    return Path(spec.origin).parent


def prepare(root, packages):
    manifest = json.loads((root / 'patch-files.json').read_text(encoding='utf-8'))
    patch = root / 'runtime.patch'
    if digest(patch.read_bytes()) != manifest['patch_sha256']:
        raise ValueError('Runtime patch SHA256 mismatch')

    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary)
        destinations = {}
        for row in manifest['files']:
            path = Path(row['path'])
            destination = packages[path.parts[0]].joinpath(*path.parts[1:])
            destinations[path] = destination
            before = row['before_sha256']
            if before is None:
                if destination.exists():
                    raise ValueError(f'Unexpected source in the base image: {path}')
                continue
            data = destination.read_bytes()
            if digest(data) != before:
                raise ValueError(f'Base image source SHA256 mismatch: {path}')
            staged = stage / path
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(data.replace(b'\r\n', b'\n'))

        subprocess.run(['git', 'apply', str(patch.resolve())], cwd=stage, check=True)
        patched = {}
        for row in manifest['files']:
            path = Path(row['path'])
            data = (stage / path).read_bytes()
            if digest(data) != row['after_sha256']:
                raise ValueError(f'Patched source SHA256 mismatch: {path}')
            compile(data, str(path), 'exec')
            patched[path] = data

        for path, data in patched.items():
            destinations[path].parent.mkdir(parents=True, exist_ok=True)
            destinations[path].write_bytes(data)


if __name__ == '__main__':
    package_roots = {name: installed_package(name) for name in ('vllm', 'vllm_ascend')}
    prepare(Path(__file__).resolve().parent, package_roots)
