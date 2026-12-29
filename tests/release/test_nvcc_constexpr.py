"""Exercise the source guard with CUDA statements and a small source tree."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/check-nvcc-constexpr.py'
SPEC = importlib.util.spec_from_file_location('nvcc_check', SCRIPT)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class NvccConstexprTest(unittest.TestCase):
    def test_control_flow(self):
        for arm in ('for (int i = 0; i != 4; ++i) { f(i); }', 'while (next()) { f(); }',
                    'switch (x) { case 1: break; }', 'do { f(); } while (x);',
                    'if (a) for (;;) { f(); }', 'if (a) f(); else while (x) { f(); }',
                    'for (;;) for (;;) { f(); }'):
            with self.subTest(arm=arm):
                self.assertEqual(CHECK.findings(f'if constexpr (p(x))\n{arm}\n#pragma unroll\nfor (;;) g();'), [2])
                self.assertEqual(CHECK.findings(f'if constexpr (A) {{}} else\n{arm}'), [2])
                self.assertEqual(CHECK.findings(f'if constexpr (A) {{ {arm} }}'), [])

    def test_directives_and_nested_else(self):
        code = """if constexpr (A)
                    return []{ return 1; }();
                  else if constexpr (B)
                    #pragma unroll 4
                    for (;;) { f(); }
                  else
                    #if ENABLED
                    [[unlikely]] switch (x) { default: break; }
                    #endif
               """
        self.assertEqual(CHECK.findings(code), [5, 7])
        self.assertEqual(CHECK.findings('if constexpr (A) do f(); while (x); else for (;;) {}'), [1])

    def test_conditional_body(self):
        body = '#if ENABLED\nf();\n#else\nfor (;;) { g(); }\n#endif\n'
        for head in ('if constexpr (A)', 'if constexpr (A) {} else'):
            self.assertEqual(CHECK.findings(head + '\n' + body + '#pragma unroll\nfor (;;) h();'), [2])
            self.assertEqual(CHECK.findings(head + ' {\n' + body + '}'), [])

    def test_skip_literals_and_safe_statements(self):
        code = r'''
            // if constexpr (A) for (;;) {}
            /* if constexpr (B) while (x) {} */
            auto s = u8R"tag(if constexpr (C) for (;;) { "}" })tag";
            auto t = "if constexpr (A) for (;;) {}";
            if constexpr (X) for (;;) f();
            if constexpr (Y) { for (;;) {} } else { while (x) {} }
            if (Y) for (;;) { f(); }
        '''
        self.assertEqual(CHECK.findings(code), [])
        self.assertEqual(CHECK.findings("int n = 1'000; char c = '{'; if/**/constexpr (A) for (;;) {}"), [1])

    def test_exit_status_and_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / 'scripts' / SCRIPT.name
            script.parent.mkdir()
            script.write_bytes(SCRIPT.read_bytes())
            source = root / 'bench/ops/input.cu'
            source.parent.mkdir(parents=True)
            source.write_text('if constexpr (A)\nfor (;;) { f(); }\n', encoding='utf-8')
            result = subprocess.run([sys.executable, script], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(f'{source.relative_to(root)}:2:', result.stderr)
            source.write_text('if constexpr (A) { for (;;) { f(); } }\n', encoding='utf-8')
            subprocess.run([sys.executable, script], check=True)
