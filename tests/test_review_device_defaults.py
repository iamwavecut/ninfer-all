"""Review recommendations only when a complete local calibration agrees."""

import io
import json
from pathlib import Path
import runpy
import unittest


review = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                            "scripts/review-device-defaults.py"))["review"]


class ReviewTest(unittest.TestCase):
    def setUp(self):
        geometry = dict(hardware_class="nvidia-test-sm86", multiprocessors=82, memory_bus_bits=384)
        build = dict(route_catalog="abcd", cuda_driver=13050, cuda_runtime=13040)
        key = "attn_pv_f16/decode"
        stamp = dict(revision="1/2/abc", rates=[300, 452, 420, 210, 206, .5])
        self.routes = {key: [[1, ""], [4, "on"]]}
        device = dict(**geometry, routes=self.routes, calibration=dict(**build, stamps={key: stamp}))
        self.profile = dict(schema="ninfer.device-route-profiles", schema_version=3, devices=[device])
        row = dict(**geometry, **build, dependencies=13, revision=stamp["revision"], key=key,
                   power_limit_w=300, median=[453, 0, 420, 210, 0, 0, 206, .5], reports=9,
                   duplicate=2, full=6, status="review")
        self.first = dict(row, first=1, last=1, candidate="", votes={"": 6})
        self.last = dict(row, first=2, last=4, candidate="on", votes={"on": 6})

    def selected(self, *rows):
        header = {"schema": "ninfer.review", "version": 1}
        stream = io.StringIO("\n".join(map(json.dumps, [header, *rows])))
        return review(stream, self.profile)["routes"]

    def test_exact_and_split_bands(self):
        self.assertEqual(self.routes, self.selected(self.first, self.last))
        self.assertEqual(self.routes, self.selected(self.first, dict(self.last, last=2),
                                                    dict(self.last, first=3)))

    def test_abstain(self):
        self.assertFalse(self.selected(self.first))
        self.assertFalse(self.selected(self.last))
        self.assertFalse(self.selected(self.first, self.last, self.last))
        for change in (dict(first=3), dict(last=3), dict(votes={"on": 5}), dict(full=2),
                       dict(status="retest"), dict(key="unknown"), dict(cuda_driver=13060),
                       dict(multiprocessors=80), dict(revision="old"), dict(power_limit_w=220),
                       dict(median=[453, 0, 420, 210, 0, 0, 206, 1]),
                       dict(candidate="unsupported", votes={"unsupported": 7})):
            with self.subTest(change=change):
                self.assertFalse(self.selected(self.first, {**self.last, **change}))


if __name__ == "__main__":
    unittest.main()
