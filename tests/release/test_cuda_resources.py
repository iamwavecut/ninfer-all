import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location("resources", Path(__file__).resolve().parents[2] /
                                             ".github/scripts/cuda-resources.py")
resources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resources)


def diagnostic(arch, reg, stack, stores, loads):
    return f"""ptxas info    : Compiling entry function '_Z6kernelv' for '{arch}'
ptxas info    : Function properties for _Z6kernelv
    {stack} bytes stack frame, {stores} bytes spill stores, {loads} bytes spill loads
ptxas info    : Used {reg} registers, used 0 barriers, 512 bytes smem
ptxas info    : Function properties for helper
    0 bytes stack frame, 8 bytes spill stores, 24 bytes spill loads
"""


class KernelResources(unittest.TestCase):
    def test_architecture_duplicate_and_non_spilling_stack(self):
        log = (diagnostic("sm_86", 64, 32, 0, 0) + diagnostic("sm_120a", 160, 16, 8, 8)
               + diagnostic("sm_120a", 156, 32, 16, 0))
        data = resources.read(log.splitlines())
        self.assertEqual(data, {"sm_86 _Z6kernelv": [64, 32, 0, 0],
                                "sm_120a _Z6kernelv": [160, 32, 16, 8]})
        summary = "\n".join(resources.summary(data, {"sm_120a _Z6kernelv": [160, 32, 8, 16]}))
        self.assertIn("1 with register spills", summary)
        self.assertIn("8 → 16 | 16 → 8", summary)

    def test_cache_hit_and_partial_record(self):
        self.assertFalse(resources.read(["[1/1] Linking CUDA library"]))
        self.assertFalse(resources.read(diagnostic("sm_75", 32, 0, 0, 0).splitlines()[:3]))
        self.assertIn("Matched 0", "\n".join(resources.summary({}, {"old": [1] * 4})))

    def test_partial_build_retains_prior_observation_only_in_the_baseline(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            log, report, cache = (folder / item for item in ("log", "report", "cache"))
            cache.write_text(json.dumps({"kernels": {"sm_75 old": [24, 0, 0, 0],
                                                    "sm_86 _Z6kernelv": [72, 0, 0, 0]}}))
            log.write_text(diagnostic("sm_86", 64, 32, 0, 0))
            command = [sys.executable, resources.__file__, log, report,
                       "--baseline", cache, "--snapshot", cache]
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(list(json.loads(report.read_text())["kernels"]), ["sm_86 _Z6kernelv"])
            log.write_text("cache hit")
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(json.loads(report.read_text())["kernels"], {})
            self.assertEqual(json.loads(cache.read_text())["kernels"],
                             {"sm_75 old": [24, 0, 0, 0], "sm_86 _Z6kernelv": [64, 32, 0, 0]})
