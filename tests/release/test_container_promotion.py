"""Exercise registry publication order and the guards against older sources with CLI fixtures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from publication_history import publication_history

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("bash"), "Requires Bash")
class ContainerPromotionTest(unittest.TestCase):
    def run_promotion(self, published, missing=None, master='code'):
        """`published` names the latest release at each floating tag's turn."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before, sha, docs, newer = publication_history(root)
            revisions = {'before': before, 'built': sha, 'guide': docs, 'code': newer}
            (root / "published").write_text(json.dumps([revisions[name] for name in published]))
            self.sha = sha
            fixture = """#!/usr/bin/env python3.11
import json, os, subprocess, sys
from pathlib import Path
root = Path(os.environ['FIXTURE'])
with (root / 'calls').open('a') as output:
    output.write(json.dumps([Path(sys.argv[0]).name, *sys.argv[1:]]) + '\\n')
if Path(sys.argv[0]).name == 'gh' and '/compare/' in sys.argv[2]:
    before, after = (os.environ['MASTER'] if r == 'master' else r
                     for r in sys.argv[2].split('/compare/')[1].split('...'))
    inside = lambda a, b: subprocess.run(['git', 'merge-base', '--is-ancestor', a, b]).returncode == 0
    print('ahead' if inside(before, after) else 'behind')
elif Path(sys.argv[0]).name == 'gh':
    published = json.loads((root / 'published').read_text())
    print(published.pop(0))
    (root / 'published').write_text(json.dumps(published))
elif 'inspect' in sys.argv and os.environ.get('MISSING') in sys.argv[-1]:
    sys.exit(1)
"""
            for command in ("gh", "docker"):
                path = root / command
                path.write_text(fixture)
                path.chmod(0o755)
            bash = shutil.which("bash")
            result = subprocess.run([bash, str(ROOT / ".github/scripts/promote-container-images.sh")],
                                    cwd=root, env={**os.environ, "PATH": f"{root}:{os.environ['PATH']}",
                                         "FIXTURE": temp, "MISSING": missing or "absent-fixture",
                                         "GITHUB_REPOSITORY": "Owner/Repo", "SHA": sha,
                                         "MASTER": revisions[master]},
                                    text=True, capture_output=True)
            calls = [json.loads(line) for line in (root / "calls").read_text().splitlines()]
            return result, calls

    def test_both_images_checked_before_promotion(self):
        result, calls = self.run_promotion(['before', 'before'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(call[3] == "inspect" for call in calls[:2]))
        creates = [call for call in calls if "create" in call]
        self.assertEqual([call[-2] for call in creates],
                         ["ghcr.io/owner/repo:cuda12.9", "ghcr.io/owner/repo:cuda13.4"])
        self.assertTrue(all(call[-1].endswith(self.sha[:12]) for call in creates))

    def test_missing_second_image_prevents_all_promotion(self):
        result, calls = self.run_promotion([], missing="cuda13.4")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any("create" in call for call in calls))

    def test_older_or_dropped_source_does_not_move_tags(self):
        for published, master in ((['code'], 'code'), ([], 'before')):
            with self.subTest(published=published, master=master):
                result, calls = self.run_promotion(published, master=master)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(any("create" in call for call in calls))

    def test_later_release_between_tags_stops_promotion(self):
        result, calls = self.run_promotion(['before', 'code'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sum("create" in call for call in calls), 1)
