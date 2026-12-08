#!/usr/bin/env python3.11
"""Select build and check scopes from changed repository paths."""
import posixpath
import subprocess
import sys

SCOPES = ('objects', 'changed', 'native', 'calculator', 'host', 'includes', 'linux_scripts', 'linux_runtime', 'python', 'docker', 'release_tools')
COMPILER_INPUTS = {
    'CMakeLists.txt', 'CMakePresets.json', '.gitmodules', 'vcpkg.json', 'scripts/fetch-webui.sh',
    '.github/scripts/configure-linux-build.sh', '.github/scripts/patch-cuda12-glibc.py',
    '.github/scripts/install-linux-release-tools.sh', 'scripts/fetch-media-sources.sh',
    '.github/workflows/native-linux.yml', '.github/workflows/native-windows.yml',
    'scripts/build-native.bat', 'scripts/build.ps1',
}
RUNTIME_INPUTS = {
    'scripts/run.sh', 'scripts/run.bat', 'scripts/download-model.sh',
    'scripts/download-model.bat', 'scripts/package-release.ps1',
    'scripts/package-linux-release.py', 'scripts/assemble-universal-release.py',
    'docker/release.Dockerfile', 'docker/entrypoint.sh', 'scripts/package-release.sh',
    'LICENSE', 'docs/release-archive-linux.md', 'docs/release-archive-windows.md',
    'scripts/nvidia-application-profile.json', '.github/scripts/fetch-cuda-license.py',
}

# The package jobs compile a change that reaches no CUDA unit and at most this many host units
# themselves, in less time than the object jobs take to start from their caches.
PACKAGE_HOST_UNITS = 40
SOURCE_ROOTS = ('src/', 'include/', 'apps/', 'bench/', 'tools/', 'third_party/', 'cmake/')
CUDA_SOURCES = ('.cu', '.cuh', '.cu.in')
HOST_UNITS = ('.cpp', '.cc', '.c', '.cpp.in')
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


def needs_object_jobs(paths, includes):
    """Whether the change reaches a CUDA unit, a build input or more host units than the package
    jobs compile. An include counts for every file whose path ends with the included name, so a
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
            return True
        if not path.startswith(SOURCE_ROOTS):
            continue
        if not path.endswith((*CUDA_SOURCES, *HOST_UNITS, '.h', '.hpp')):
            if path.startswith(('bench/', 'tools/')) and not path.endswith('/CMakeLists.txt'):
                continue
            return True
        pending.append(path)
    while pending:
        path = pending.pop()
        if path in reached:
            continue
        if path.endswith(CUDA_SOURCES):
            return True
        reached.add(path)
        pending += [includer for target, includer in includers.get(posixpath.basename(path), ())
                    if path == target or path.endswith('/' + target)]
    return sum(path.endswith(HOST_UNITS) for path in reached) > PACKAGE_HOST_UNITS


def classify(paths):
    result = dict.fromkeys(SCOPES, False)
    for path in paths:
        packaged = path in RUNTIME_INPUTS or path.startswith('configs/')
        result['native'] |= packaged
        if path.endswith('.md'):
            continue
        product = (path.startswith(('src/', 'include/', 'apps/', 'cmake/', 'third_party/'))
                   or path in COMPILER_INPUTS
                   or (path.startswith(('bench/', 'tools/')) and
                       (path.endswith(('.cpp', '.cc', '.c', '.cu', '.cuh', '.h', '.hpp'))
                        or path.endswith('/CMakeLists.txt'))))
        test_source = path.startswith('tests/') and (path.endswith(('.cpp', '.cc', '.cu', '.cuh', '.h', '.hpp'))
                                                     or path.endswith('/CMakeLists.txt'))
        result['native'] |= product
        # tests/test_media_decode.cpp decodes the media fixtures.
        result['changed'] |= product or test_source or path.startswith('tests/fixtures/media/')
        result['host'] |= product or test_source or path == 'scripts/check-host-compile.py'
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
        result['objects'] = result['native'] and needs_object_jobs(paths, include_lines())
    for key, value in result.items():
        print(f'{key}={str(value).lower()}')
