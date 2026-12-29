#!/usr/bin/env python3.11
"""Select build and check scopes from changed repository paths."""
import json
from pathlib import Path
import posixpath
import re
import subprocess
import sys

SCOPES = ('changed', 'native', 'calculator', 'host', 'includes', 'linux_scripts', 'linux_runtime', 'python', 'docker', 'release_tools')
COMPILER_INPUTS = {
    '.github/scripts/linux-toolchain.sh', '.github/linux-toolchain/CMakeLists.txt',
    '.github/linux-toolchain/Dockerfile', 'CMakeLists.txt', 'CMakePresets.json', '.gitmodules', 'vcpkg.json', 'scripts/fetch-webui.sh',
    '.github/scripts/configure-linux-build.sh', '.github/scripts/patch-cuda12-glibc.py',
    '.github/scripts/install-linux-release-tools.sh', 'scripts/fetch-media-sources.sh',
    '.github/workflows/native-linux.yml', '.github/workflows/native-windows.yml',
    'bench/CMakeLists.txt', 'bench/inference/benchmarks.cmake',
}
LAUNCH_INPUTS = {
    'scripts/model-catalog.txt', 'scripts/chat-models.txt', 'scripts/chat.sh',
    'scripts/chat.bat', 'scripts/setup-chat.sh', 'scripts/setup-chat.ps1',
}
RUNTIME_INPUTS = LAUNCH_INPUTS | {
    'scripts/run.sh', 'scripts/run.bat', 'scripts/download-model.sh',
    'scripts/download-model.bat', 'scripts/package-release.ps1',
    'scripts/package-linux-release.py', 'scripts/release_archive.py', 'scripts/assemble-universal-release.py',
    'docker/release.Dockerfile', 'docker/entrypoint.sh', 'scripts/package-release.sh',
    'LICENSE', 'docs/release-archive-linux.md', 'docs/release-archive-windows.md',
    'scripts/nvidia-application-profile.json', '.github/scripts/fetch-cuda-license.py',
}

# The check of all 1,850 translation units takes 25 minutes on one four-core runner, a third nine.
FULL_MSVC_SHARDS = 3
MSVC_SHARD_UNITS = 500
PRODUCT_ROOTS = ('src/', 'include/', 'apps/', 'third_party/', 'cmake/')
CI_ROOTS = (*PRODUCT_ROOTS, 'tests/', 'bench/', 'tools/')
CUDA_SOURCES = ('.cu', '.cuh', '.cu.in')
HOST_UNITS = ('.cpp', '.cc', '.c', '.cpp.in')
COMPILED_INPUTS = (*CUDA_SOURCES, *HOST_UNITS, '.h', '.hpp', '.inc', '.cmake', '/CMakeLists.txt')
# Compiled into a host unit at configuration.
HOST_DATA = {
    'src/runtime/engine/device_profiles.json': 'src/runtime/engine/device_profiles_builtin.cpp.in',
    'tools/chat_templates/qwen3_6.jinja': 'src/models/qwen3_5/frontend/maintained_template.cpp.in',
    'tools/chat_templates/qwen3_8.jinja': 'src/models/qwen3_5/frontend/maintained_template.cpp.in',
    'tools/convert/templates/deepseek_v41/chat_template.jinja': 'src/models/qwen3_5/frontend/maintained_template.cpp.in',
}


def include_lines(roots=CI_ROOTS, checkout='.'):
    """Every #include line of the checkout's sources as (path, included name)."""
    result = subprocess.run(
        ['git', '-C', str(checkout), 'grep', '-zE', r'^[[:space:]]*#[[:space:]]*include[[:space:]]*["<]', '--', *roots],
        stdout=subprocess.PIPE, text=True, encoding='utf-8')
    if result.returncode > 1:  # 1: no match
        raise RuntimeError('git grep failed')
    for line in result.stdout.splitlines():
        path, text = line.split('\0', 1)
        name = text[min(i for i in (text.find('"'), text.find('<')) if i >= 0) + 1:]
        yield path, name[:min((i for i in (name.find('"'), name.find('>')) if i >= 0), default=len(name))]


def reached_sources(paths, includes):
    """The files `paths` names and every file that includes one of them, directly or not. An include
    names a file by its last components."""
    includers = {}
    for path, name in includes:
        relative = posixpath.normpath(posixpath.join(posixpath.dirname(path), name))
        while name.startswith('../'):
            name = name[3:]
        for target in (relative, name):
            includers.setdefault(posixpath.basename(target), set()).add((target, path))
    reached, pending = set(), list(paths)
    while pending:
        path = pending.pop()
        if path not in reached:
            reached.add(path)
            pending.extend(includer for target, includer in includers.get(posixpath.basename(path), ())
                           if path == target or path.endswith('/' + target))
    return reached


def reaches_every_unit(path):
    """Whether `path` can change any unit's host code with neither an #include nor a compile command
    that shows it: the check itself, the toolchain, the build ID, and what the build puts into Mbed TLS."""
    if path in ('scripts/check-host-compile.py', '.github/workflows/ci.yml', 'cmake/GenerateBuildId.cmake'):
        return True
    return ((path in COMPILER_INPUTS or path.startswith('cmake/')) and
            not path.endswith(('CMakeLists.txt', '.cmake', '.in')))


def msvc_shards(paths, includes):
    """The runners per Toolkit of the MSVC check, which compiles the host code of the translation
    units a change reaches (scripts/check-host-compile.py --changed-since)."""
    if any(path == 'CMakeLists.txt' or path.startswith('cmake/') or reaches_every_unit(path) for path in paths):
        return FULL_MSVC_SHARDS
    units = sum(path.endswith(('.cpp', '.cu')) for path in
                reached_sources([HOST_DATA.get(path, path) for path in paths], includes))
    return min(FULL_MSVC_SHARDS, 1 + units // MSVC_SHARD_UNITS)


def classify(paths):
    result = dict.fromkeys(SCOPES, False)
    for path in paths:
        packaged = path in RUNTIME_INPUTS or path.startswith('configs/')
        result['native'] |= packaged
        if path.endswith('.md'):
            continue
        product = (path.startswith(PRODUCT_ROOTS) or path in COMPILER_INPUTS or path in HOST_DATA
                   or (path.startswith('bench/inference/') and path.endswith(COMPILED_INPUTS)))
        # CI compiles developer tools, benchmarks and test targets in addition to release products.
        ci_source = path.startswith(('tests/', 'bench/', 'tools/')) and path.endswith(COMPILED_INPUTS)
        result['native'] |= product
        # tests/test_media_decode.cpp decodes the media fixtures.
        result['changed'] |= product or ci_source or path.startswith('tests/fixtures/media/')
        host = product or ci_source or path == 'scripts/check-host-compile.py'
        result['host'] |= host
        result['includes'] |= (path.startswith(('src/', 'include/')) or ci_source
                               or (path.startswith(('apps/', 'cmake/')) and path.endswith(COMPILED_INPUTS))
                               or path in ('scripts/check-include-boundaries.py', 'scripts/check-test-entries.py',
                                           'scripts/check-nvcc-constexpr.py'))
        result['calculator'] |= path.startswith('docs/config-calculator')
        result['linux_scripts'] |= path in LAUNCH_INPUTS or path.endswith('.sh') or path == '.gitattributes'
        result['linux_runtime'] |= path in LAUNCH_INPUTS or path in ('scripts/run.sh', 'scripts/download-model.sh', 'scripts/check-linux-scripts.sh', '.gitattributes')
        result['python'] |= (path.startswith(('tools/', 'tests/artifact/', 'tests/convert/', 'tests/reference/', 'tests/pods/', 'scripts/pods/'))
                             or path.startswith(('src/artifact/', 'include/ninfer/artifact')))
        result['docker'] |= path in ('Dockerfile', '.dockerignore', 'tests/test_docker_build_cache.sh', '.github/scripts/toolchain-image.sh')
        result['release_tools'] |= (path.startswith(('.github/scripts/', 'tests/release/'))
                                   or path in ('scripts/check-nvcc-constexpr.py', 'scripts/catalog.py', 'catalog/models.json')
                                   or path in RUNTIME_INPUTS or path.startswith('.github/workflows/'))
    return result


if __name__ == '__main__':
    paths = sys.stdin.buffer.read().decode().split('\0')
    paths = list(filter(None, paths))
    if '--force' in sys.argv:
        result = dict.fromkeys(SCOPES, True)
    else:
        result = classify(paths)
    msvc = FULL_MSVC_SHARDS if '--force' in sys.argv else (
        msvc_shards(paths, include_lines()) if result['host'] else 1)
    print('msvc_shards=' + json.dumps([f'{index}/{msvc}' for index in range(1, msvc + 1)]))
    for key, value in result.items():
        print(f'{key}={str(value).lower()}')
