#!/usr/bin/env python3.11
"""Select build and check scopes from changed repository paths."""
import json
from pathlib import Path
import posixpath
import subprocess
import sys

SCOPES = ('objects', 'changed', 'native', 'calculator', 'host', 'includes', 'linux_scripts', 'linux_runtime', 'python', 'docker', 'release_tools')
COMPILER_INPUTS = {
    '.github/scripts/linux-toolchain.sh', '.github/linux-toolchain/CMakeLists.txt',
    '.github/linux-toolchain/Dockerfile', 'CMakeLists.txt', 'CMakePresets.json', '.gitmodules', 'vcpkg.json', 'scripts/fetch-webui.sh',
    '.github/scripts/configure-linux-build.sh', '.github/scripts/patch-cuda12-glibc.py',
    '.github/scripts/install-linux-release-tools.sh', 'scripts/fetch-media-sources.sh',
    '.github/workflows/native-linux.yml', '.github/workflows/native-windows.yml',
    'bench/CMakeLists.txt', 'bench/inference/benchmarks.cmake',
}
RUNTIME_INPUTS = {
    'scripts/run.sh', 'scripts/run.bat', 'scripts/download-model.sh',
    'scripts/download-model.bat', 'scripts/package-release.ps1',
    'scripts/package-linux-release.py', 'scripts/release_archive.py', 'scripts/assemble-universal-release.py',
    'docker/release.Dockerfile', 'docker/entrypoint.sh', 'scripts/package-release.sh',
    'LICENSE', 'docs/release-archive-linux.md', 'docs/release-archive-windows.md',
    'scripts/nvidia-application-profile.json', '.github/scripts/fetch-cuda-license.py',
}

# Compiler-seconds, before parallelism. Host weights come from Ninja logs. An unmeasured
# file costs the median of those samples. A small change is cheaper in the four link jobs.
HOST_WEIGHTS = json.loads(Path(__file__).with_name('host-weights.json').read_text())
DEFAULT_HOST_SECONDS = sorted(HOST_WEIGHTS.values())[len(HOST_WEIGHTS) // 2]
PACKAGE_SECONDS = 480
FULL_SHARDS = 8
PRODUCT_ROOTS = ('src/', 'include/', 'apps/', 'third_party/', 'cmake/')
SOURCE_ROOTS = (*PRODUCT_ROOTS, 'bench/inference/')
CUDA_SOURCES = ('.cu', '.cuh', '.cu.in')
HOST_UNITS = ('.cpp', '.cc', '.c', '.cpp.in')
COMPILED_INPUTS = (*CUDA_SOURCES, *HOST_UNITS, '.h', '.hpp', '.inc', '.cmake', '/CMakeLists.txt')
# Compiled into a host unit at configuration.
HOST_DATA = {'src/runtime/engine/device_profiles.json': 'src/runtime/engine/device_profiles_builtin.cpp.in'}


def include_lines():
    """Every #include line of the checkout's sources as (path, included name)."""
    result = subprocess.run(
        ['git', 'grep', '-zE', r'^[[:space:]]*#[[:space:]]*include[[:space:]]*["<]', '--', *SOURCE_ROOTS],
        stdout=subprocess.PIPE, text=True)
    if result.returncode > 1:  # 1: no match
        raise RuntimeError('git grep failed')
    for line in result.stdout.splitlines():
        path, text = line.split('\0', 1)
        name = text[min(i for i in (text.find('"'), text.find('<')) if i >= 0) + 1:]
        yield path, name[:min((i for i in (name.find('"'), name.find('>')) if i >= 0), default=len(name))]


def object_shards(paths, includes):
    """Choose shards per toolkit from the affected host work. CUDA and toolchain edits
    use the full matrix. An include counts for every file whose path ends with the included name, so a
    unit that might read a changed header counts as one that does."""
    includers = {}
    for path, name in includes:
        relative = posixpath.normpath(posixpath.join(posixpath.dirname(path), name))
        while name.startswith('../'):
            name = name[3:]
        for target in (relative, name):
            includers.setdefault(posixpath.basename(target), set()).add((target, path))
    reached, pending = set(), []
    for path in paths:
        if path.endswith('.md') or path in RUNTIME_INPUTS:
            continue
        path = HOST_DATA.get(path, path)
        if path in COMPILER_INPUTS or path.startswith(('cmake/', 'third_party/')):
            return FULL_SHARDS
        if not path.startswith(SOURCE_ROOTS):
            continue
        if not path.endswith((*CUDA_SOURCES, *HOST_UNITS, '.h', '.hpp')):
            if path.startswith(('bench/', 'tools/')) and not path.endswith('/CMakeLists.txt'):
                continue
            return FULL_SHARDS
        pending.append(path)
    while pending:
        path = pending.pop()
        if path in reached:
            continue
        if path.endswith(CUDA_SOURCES):
            return FULL_SHARDS
        reached.add(path)
        pending += [includer for target, includer in includers.get(posixpath.basename(path), ())
                    if path == target or path.endswith('/' + target)]
    seconds = sum(HOST_WEIGHTS.get(path, DEFAULT_HOST_SECONDS)
                  for path in reached if path.endswith(HOST_UNITS))
    for count in (1, 2, 4):
        if seconds <= PACKAGE_SECONDS * count:
            return 0 if count == 1 else count
    return FULL_SHARDS


def classify(paths):
    result = dict.fromkeys(SCOPES, False)
    for path in paths:
        packaged = path in RUNTIME_INPUTS or path.startswith('configs/')
        result['native'] |= packaged
        if path.endswith('.md'):
            continue
        product = (path.startswith(PRODUCT_ROOTS) or path in COMPILER_INPUTS
                   or (path.startswith('bench/inference/') and path.endswith(COMPILED_INPUTS)))
        # CI compiles developer tools, benchmarks and test targets in addition to release products.
        ci_source = path.startswith(('tests/', 'bench/', 'tools/')) and path.endswith(COMPILED_INPUTS)
        result['native'] |= product
        # tests/test_media_decode.cpp decodes the media fixtures.
        result['changed'] |= product or ci_source or path.startswith('tests/fixtures/media/')
        result['host'] |= product or ci_source or path == 'scripts/check-host-compile.py'
        result['includes'] |= path.startswith(('src/', 'include/')) or path == 'scripts/check-include-boundaries.py'
        result['calculator'] |= path.startswith('docs/config-calculator')
        result['linux_scripts'] |= path.endswith('.sh') or path == '.gitattributes'
        result['linux_runtime'] |= path in ('scripts/run.sh', 'scripts/download-model.sh', 'scripts/check-linux-scripts.sh', '.gitattributes')
        result['python'] |= (path.startswith(('tools/', 'tests/artifact/', 'tests/convert/', 'tests/reference/', 'tests/pods/', 'scripts/pods/'))
                             or path.startswith(('src/artifact/', 'include/ninfer/artifact')))
        result['docker'] |= path in ('Dockerfile', '.dockerignore', 'tests/test_docker_build_cache.sh', '.github/scripts/toolchain-image.sh')
        result['release_tools'] |= (path.startswith(('.github/scripts/', 'tests/release/'))
                                   or path in RUNTIME_INPUTS or path.startswith('.github/workflows/'))
    return result


if __name__ == '__main__':
    paths = sys.stdin.buffer.read().decode().split('\0')
    paths = list(filter(None, paths))
    if '--force' in sys.argv:
        result = dict.fromkeys(SCOPES, True)
    else:
        result = classify(paths)
    count = FULL_SHARDS if '--force' in sys.argv else (
        object_shards(paths, include_lines()) if result['native'] else 0)
    result['objects'] = count > 0
    print(f'shard_count={count}')
    print(f'shards={json.dumps(list(range(max(1, count))))}')
    for key, value in result.items():
        print(f'{key}={str(value).lower()}')
