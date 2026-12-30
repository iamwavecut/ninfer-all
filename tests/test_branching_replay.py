"""The branch replay keeps requests fixed and records streamed text and usage."""

import json
import time
import unittest

from bench.branching.replay import read_stream, trace


def events(*rows):
    for row in rows:
        yield b"data: " + json.dumps(row).encode() + b"\n"
    yield b"data: [DONE]\n"


class BranchReplay(unittest.TestCase):
    def test_edit(self):
        before, after = trace(100), trace(100, edit=85)
        self.assertEqual(before[:3], after[:3])
        self.assertEqual(before[4:], after[4:])
        lines = zip(before[3]["content"].splitlines(), after[3]["content"].splitlines(), strict=True)
        self.assertEqual([i for i, (a, b) in enumerate(lines) if a != b], [85])

    def test_stream(self):
        first = {"choices": [{"delta": {"role": "assistant"}}]}
        answer = {"choices": [{"delta": {"content": "pump"}}]}
        last = {"choices": [], "usage": {"prompt_tokens": 130, "completion_tokens": 1,
                                         "prompt_tokens_details": {"cached_tokens": 128}}}
        result = read_stream(events(first, answer, last), time.monotonic(), False)
        self.assertEqual((result["prompt"], result["cached"], result["generated"]), (130, 128, 1))
        with self.assertRaises(ValueError):
            read_stream(events(first, answer), time.monotonic(), False)
        rows = events(first, answer, last)
        self.assertIn("disconnected_ms", read_stream(rows, time.monotonic(), True))
        self.assertIn(b"usage", next(rows))
