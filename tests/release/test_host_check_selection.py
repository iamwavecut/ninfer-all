"""The Windows host check compiles the translation units that a change reaches, no fewer."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('host_check', Path(__file__).resolve().parents[2] /
                                              'scripts/check-host-compile.py')
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)

FILES = {'src/a.cu': '#include "ops/shape.h"\n', 'src/b.cpp': '#include "text/names.h"\n',
         'src/ops/shape.h': '#include "limits.h"\n', 'src/ops/limits.h': '', 'src/text/names.h': '',
         'src/unit.cu.in': '@INCLUDES@\n', 'src/CMakeLists.txt': '', 'tests/test_b.cpp': '#include "b_helpers.h"\n',
         'tests/b_helpers.h': '#include "../src/text/names.h"\n', 'docs/guide.md': ''}


class HostCheckSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / 'head'
        for name, text in FILES.items():
            self.write(self.source / name, text)
        self.git('init', '-q')
        self.git('config', 'user.name', 'test')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('add', '.')
        self.git('commit', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD').strip()
        self.build = self.configure(self.source)

    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.source, text=True)

    def configure(self, source, flags={}, generated='#include "ops/limits.h"\n', extra=()):
        """What CMake leaves of a configured checkout: its home, commands and generated sources."""
        build = source / 'build'
        self.write(build / 'CMakeCache.txt', f'CMAKE_HOME_DIRECTORY:INTERNAL={source}\n')
        self.write(build / 'generated/ninfer_build_id.h', '')
        self.write(build / 'generated/unit_1.cu', generated)
        files = [source / name for name in ('src/a.cu', 'src/b.cpp', 'tests/test_b.cpp', *extra)]
        self.write(build / 'compile_commands.json', json.dumps([
            dict(directory=str(build), file=str(file),
                 command=f'nvcc -I{source}/src {flags.get(file.name, "")} -c {file} -o {build}/{file.name}.o')
            for file in [*files, build / 'generated/unit_1.cu']]))
        return build

    def selected(self, *changed, base_build=None):
        for name in changed:
            self.write(self.source / name, FILES.get(name, '') + '// changed\n')
        self.git('add', *changed)
        self.git('commit', '-qm', 'change')
        entries, _ = CHECK.load_entries([self.build])
        chosen = CHECK.changed_entries(entries, [self.build], self.base, base_build)
        self.git('reset', '-q', '--hard', self.base)
        return sorted(Path(entry['file']).name for entry in chosen)

    def test_sources_and_headers_reach_their_users(self):
        for changed, units in ((['src/b.cpp'], ['b.cpp']), (['src/ops/shape.h'], ['a.cu']),
                               (['src/text/names.h'], ['b.cpp', 'test_b.cpp']),
                               (['src/ops/limits.h'], ['a.cu', 'unit_1.cu']),
                               (['docs/guide.md'], []), (['src/unit.cu.in'], ['unit_1.cu'])):
            with self.subTest(changed=changed):
                self.assertEqual(self.selected(*changed), units)

    def test_the_check_and_uncompared_cmake_changes_select_everything(self):
        for name in ('scripts/check-host-compile.py', 'src/CMakeLists.txt', 'tests/cmake/CoreTests.cmake'):
            with self.subTest(name=name):
                self.assertEqual(len(self.selected(name)), 4)
        base = self.configure(self.root / 'base')
        for name in ('.github/workflows/ci.yml', '.github/scripts/linux-toolchain.sh', 'cmake/GenerateBuildId.cmake',
                     'cmake/mbedtls/threading_alt.h'):
            with self.subTest(name=name, base=True):
                self.assertEqual(len(self.selected(name, base_build=base)), 4)

    def test_cmake_changes_select_the_commands_and_generated_sources_that_differ(self):
        self.write(self.source / 'src/new.cpp', '')
        self.build = self.configure(self.source, extra=['src/new.cpp'], flags={'b.cpp': '-DNEW'})
        base = self.configure(self.root / 'base')
        self.assertEqual(self.selected('src/CMakeLists.txt', base_build=base), ['b.cpp', 'new.cpp'])
        self.assertEqual(self.selected('src/CMakeLists.txt', 'src/a.cu', base_build=base),
                         ['a.cu', 'b.cpp', 'new.cpp'])
        base = self.configure(self.root / 'base', generated='#include "ops/other.h"\n')
        self.assertEqual(self.selected('src/CMakeLists.txt', base_build=base), ['b.cpp', 'new.cpp', 'unit_1.cu'])


if __name__ == '__main__':
    unittest.main()
