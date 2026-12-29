"""Protect the reviewed catalog and its shell representation."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('catalog', ROOT / 'scripts/catalog.py')
catalog = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(catalog)


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(catalog.SOURCE.read_bytes(), object_pairs_hook=catalog.unique)
        self.rows = self.data['artifacts']

    def test_published_catalog(self):
        catalog.validate(self.data)
        self.assertEqual(catalog.export(self.data), catalog.SHELL.read_bytes())
        exported = [line.split('|') for line in catalog.SHELL.read_text(encoding='utf8').splitlines()
                    if line and not line.startswith('#')]
        by_id = {r['id']: r for r in self.rows if r['kind'] != 'lora'}
        self.assertEqual([x[0] for x in exported], list(by_id))
        for key, kind, repo, ref, file, size, digest, needs, config, title in exported:
            row = by_id[key]
            self.assertEqual((row['bytes'], row['sha256'], row['needs']),
                             (int(size), digest, [] if needs == '-' else needs.split(',')))

    def test_readme_change_and_weight_replacement(self):
        row = dict(self.rows[0], verified_commit='1' * 40, sha256='2' * 64)
        file = dict(rfilename=row['file'], size=row['bytes'], lfs=dict(sha256=row['sha256']))
        hub = dict(sha='3' * 40, siblings=[file])
        self.assertEqual(catalog.compare(row, hub), {'verified_commit': hub['sha']})
        file['lfs']['sha256'] = '4' * 64
        self.assertEqual(catalog.compare(row, hub)['sha256'], '4' * 64)
        for missing in ([], [dict(file, lfs=None)]):
            with self.assertRaises(ValueError):
                catalog.compare(row, dict(hub, siblings=missing))

    def test_invalid_export_fields(self):
        row = self.rows[0]
        for field, value in [('bytes', True), ('title', 'part|part'), ('file', '../a.ninfer'),
                             ('sha256', 'a' * 63), ('needs', [row['id']]),
                             ('id', self.rows[1]['id'].upper())]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                catalog.validate(dict(self.data, artifacts=[dict(row, **{field: value}), *self.rows[1:]]))

    def test_external_pin_requires_explicit_promotion(self):
        row = dict(self.rows[0], revision='1' * 40, verified_commit='1' * 40)
        data = dict(artifacts=[row])
        hub = dict(sha='2' * 40, siblings=[dict(rfilename=row['file'], size=row['bytes'],
                                                lfs=dict(sha256=row['sha256']))])
        with patch.object(catalog, 'fetch', return_value=hub) as fetch, patch('builtins.print'):
            catalog.remote(data, None, False, latest=True)
            fetch.assert_called_once_with((row['repo'], 'main'))
            self.assertEqual(row['revision'], '1' * 40)
            catalog.remote(data, row['id'], False, latest=True)
            self.assertEqual(row['revision'], hub['sha'])
            self.assertEqual(row['verified_commit'], hub['sha'])

    def test_links(self):
        for key, value in [('links', {'missing': {'models': ['invalid']}}),
                           ('tables', {self.rows[0]['id']: ['invalid']}),
                           ('published', self.data['published'][:-1])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                catalog.validate(dict(self.data, **{key: value}))
