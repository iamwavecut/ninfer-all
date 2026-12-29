"""Maintain the manually reviewed NInfer-all catalog. Never download weights."""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'catalog/models.json'
SHELL = ROOT / 'scripts/model-catalog.txt'
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_+.-]*')
COMMIT = re.compile(r'[a-f0-9]{40}')
SHA = re.compile(r'[a-f0-9]{64}')
KINDS = {'model', 'adapter', 'table', 'drafter', 'lora'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'Duplicate property {key}')
        result[key] = value
    return result


def safe(name):
    return NAME.fullmatch(name) and not name.endswith('.')


def validate(data):
    require(set(data) == {'schema', 'artifacts', 'published', 'links', 'tables'}
            and type(data['schema']) is int and data['schema'] == 1, 'Expected catalog schema 1')
    rows = data['artifacts']
    require(isinstance(rows, list) and rows, 'Empty catalog')
    kinds = {}
    keys, files = set(), set()
    for row in rows:
        key, kind = row['id'], row['kind']
        require(set(row) == {'id', 'kind', 'repo', 'revision', 'verified_commit', 'file',
                             'bytes', 'sha256', 'needs', 'config', 'title'}, f'{key}: invalid fields')
        require(kind in KINDS, f'{key}: unknown kind')
        for value, seen in [(key, keys), (row['file'], files)]:
            require(safe(value) and value.lower() not in seen, f'{value}: invalid or duplicate name')
            seen.add(value.lower())
        kinds[key] = kind
        repo = row['repo'].split('/')
        require(len(repo) == 2 and all(map(safe, repo)), f'{key}: invalid repository')
        ref = row['revision']
        require(COMMIT.fullmatch(row['verified_commit']) and
                (ref == 'main' if repo[0] == 'WaveCut' else ref == row['verified_commit']),
                f'{key}: invalid revision or verified commit')
        require(row['file'].endswith('.gguf' if kind == 'lora' else '.ninfer') and
                type(row['bytes']) is int and 0 < row['bytes'] < 2**63 and SHA.fullmatch(row['sha256']),
                f'{key}: invalid artifact metadata')
        config = row['config']
        require(config == '-' or (safe(config) and (ROOT / 'configs' / config).is_file()),
                f'{key}: missing configuration {config}')
        require(re.fullmatch(r'[^|\r\n\x00]+', row['title']), f'{key}: invalid title')
    for row in rows:
        key, kind, deps = row['id'], row['kind'], row['needs']
        require(isinstance(deps, list), f'{key}: needs must be an array')
        if kind == 'adapter':
            require(len(deps) == 1 and kinds.get(deps[0]) == 'model', f'{key}: invalid base')
        elif deps:
            require(kind == 'model' and len(deps) == 1 and kinds.get(deps[0]) == 'table',
                    f'{key}: invalid dependency')
    published = set()
    for item in data['published']:
        key = item['id']
        require(set(item) == {'id', 'date', 'family'} and kinds.get(key) == 'model' and
                key not in published and datetime.date.fromisoformat(item['date']).isoformat() == item['date']
                and re.fullmatch(r'[^|\r\n\x00]+', item['family']), f'{key}: invalid publication')
        published.add(key)
    require(published and published == {k for k in kinds if kinds[k] == 'model'},
            'Each model needs a publication date')
    for key, choices in data['tables'].items():
        require(kinds.get(key) == 'table' and isinstance(choices, list) and choices
                and len(set(choices)) == len(choices) and key not in choices
                and all(kinds.get(c) == 'table' for c in choices), f'{key}: invalid table alternatives')
    for key, link in data['links'].items():
        owners = link['models']
        require(kinds.get(key) in ('adapter', 'lora', 'drafter') and isinstance(owners, list)
                and owners and len(set(owners)) == len(owners)
                and all(kinds.get(c) == 'model' for c in owners), f'{key}: invalid link')
        if kinds[key] == 'drafter':
            require(set(link) == {'models', 'spec'} and link['spec'] in ('dmtp', 'dspine'),
                    f'{key}: invalid drafter')
        else:
            require(set(link) == {'models'}, f'{key}: unexpected link fields')
    for row in rows:
        link = data['links'].get(row['id'])
        if row['kind'] in ('drafter', 'lora'):
            require(link, f"{row['id']}: missing owners")
        if link:
            require(not set(row['needs']).intersection(link['models']), f"{row['id']}: duplicate owner")


def export(data):
    lines = ['# Generated from catalog/models.json by scripts/catalog.py export. Do not edit.',
             '# key|kind|repository|revision|file|bytes|sha256|needs|config|title']
    for row in data['artifacts']:
        # The command line launchers accept native artifacts. Desktop also accepts GGUF LoRAs.
        if row['kind'] == 'lora':
            continue
        lines.append('|'.join([row['id'], row['kind'], row['repo'], row['revision'], row['file'],
                               str(row['bytes']), row['sha256'], ','.join(row['needs']) or '-',
                               row['config'], row['title']]))
    lines.extend('# published {date} {id} {family}'.format(**item) for item in data['published'])
    return ('\n'.join(lines) + '\n').encode()


def fetch(source):
    repo, ref = source
    url = f'https://huggingface.co/api/models/{repo}/revision/{ref}?blobs=true'
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def compare(row, hub):
    key = row['id']
    file = next((f for f in hub['siblings'] if f['rfilename'] == row['file']), None)
    require(file, f'{key}: missing file {row["file"]}')
    digest = (file.get('lfs') or {}).get('sha256', '')
    require(SHA.fullmatch(digest) and COMMIT.fullmatch(hub['sha']), f'{key}: missing Hub metadata')
    values = dict(bytes=file['size'], sha256=digest, verified_commit=hub['sha'])
    return {k: v for k, v in values.items() if v != row[k]}


def remote(data, target, strict, latest=False):
    rows = [r for r in data['artifacts'] if not target or r['id'] == target]
    require(rows, f'Unknown key {target}')
    failed = False
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        def source(row):
            return row['repo'], 'main' if latest else row['revision']

        jobs = {src: pool.submit(fetch, src) for src in {source(r) for r in rows}}
        for row in rows:
            try:
                hub = jobs[source(row)].result()
                changes = compare(row, hub)
                if latest and row['revision'] not in ('main', hub['sha']):
                    changes['revision'] = hub['sha']
            except (OSError, KeyError, ValueError, TypeError) as exc:
                print(f"{row['id']}: {exc}", file=sys.stderr)
                failed = True
                continue
            for key, new in changes.items():
                print(f"{row['id']} {key}: {row[key]} -> {new}")
            if target:
                row.update(changes)
            elif strict and changes.keys() - {'verified_commit'}:
                failed = True
    require(not failed, 'Check the differences and Hub access before publishing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('check').add_argument('--remote', action='store_true')
    commands.add_parser('export')
    commands.add_parser('diff', help='Compare files with the latest Hub main commits, including pins')
    refresh = commands.add_parser('refresh')
    refresh.add_argument('id')
    refresh.add_argument('--latest', action='store_true', help='Advance an external pin to its main commit')
    args = parser.parse_args()
    data = json.loads(SOURCE.read_bytes(), object_pairs_hook=unique)
    validate(data)
    if args.action in ('diff', 'refresh') or getattr(args, 'remote', False):
        remote(data, getattr(args, 'id', None), args.action == 'check',
               args.action == 'diff' or getattr(args, 'latest', False))
    if args.action == 'refresh':
        validate(data)
        SOURCE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    if args.action in ('refresh', 'export'):
        SHELL.write_bytes(export(data))
    elif args.action == 'check':
        require(SHELL.read_bytes() == export(data), 'Run python3.11 scripts/catalog.py export')
    print(f"{len(data['artifacts'])} artifacts, {len(data['published'])} models, "
          f"sha256={hashlib.sha256(SOURCE.read_bytes()).hexdigest()}")


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, AttributeError, ValueError, TypeError) as error:
        sys.exit(str(error))
