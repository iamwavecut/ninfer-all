#!/usr/bin/env python3
"""Reject unbraced control statements that can make nvcc drop a subsequent loop.

A discarded if constexpr arm can lose the *next* unrolled loop if the arm is
a loop or switch with a block. Also require braces when a conditional
directive selects the body. Check source spelling without expanding macros.
See https://github.com/sokrypton/colabfold-cuda/pull/774.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TREES = ('apps', 'bench', 'cmake', 'include', 'src', 'tests', 'tools')
SUFFIXES = ('.cu', '.cuh', '.h', '.hpp', '.inc', '.cpp', '.cc', '.c', '.cu.in', '.cpp.in')

# Keep offsets for diagnostics. A separator in 1'000 is not a character literal.
TOKEN = re.compile(r"""(?P<skip>
    //[^\n]* | /\*.*?\*/ | \#(?:[^\n\\]|\\.)*
    | (?:u8|[uUL])?R"(?P<tag>[^\s()\\]{0,16})\(.*?\)(?P=tag)"
    | "(?:\\.|[^"\\\n])*" | (?<!\w)(?:u8|[uUL])?'(?:\\.|[^'\\\n])+'
    | \s+)
    | \w+ | [^\s]""", re.VERBOSE | re.DOTALL | re.MULTILINE)


def findings(source):
    if 'constexpr' not in source or 'if' not in source:
        return []
    tokens = []
    lines = []
    conditional = {}
    line = 1
    for m in TOKEN.finditer(source):
        if m[0].startswith('#') and re.match(r'#\s*(?:if|ifdef|ifndef)\b', m[0]):
            conditional[len(tokens)] = line
        if m['skip'] is None:
            tokens.append(m[0])
            lines.append(line)
        line += m[0].count('\n')
    tokens.extend(('', '', ''))

    def group(i):
        """Skip a balanced group. A conditional directive can hide its ending."""
        depth = 1
        i += 1
        while depth and tokens[i]:
            depth += (tokens[i] in ('(', '[', '{')) - (tokens[i] in (')', ']', '}'))
            i += 1
        return i

    def statement(i):
        """Return the next token and the line of an exposed block-bearing loop or switch."""
        while tokens[i] == '[' and tokens[i + 1] == '[':
            i = group(i)
        word = tokens[i]
        if word == '{':
            return group(i), None
        if word == 'if':
            nested = tokens[i + 1] == 'constexpr'
            cond = i + 2 if nested else i + 1
            if tokens[cond] == '(':
                end, first = statement(group(cond))
                second = None
                if tokens[end] == 'else':
                    end, second = statement(end + 1)
                # The outer scan checks nested constexpr branches independently.
                return end, None if nested else first or second
        if word in ('while', 'for', 'switch') and tokens[i + 1] == '(':
            body = group(i + 1)
            end, _ = statement(body)
            return end, lines[i] if '{' in tokens[body:end] else None
        if word == 'do':
            end, _ = statement(i + 1)
            block = '{' in tokens[i + 1:end]
            if tokens[end] == 'while' and tokens[end + 1] == '(':
                end = group(end + 1)
                end += tokens[end] == ';'
            return end, lines[i] if block else None
        while tokens[i] not in ('', ';', '}'):
            i = group(i) if tokens[i] in ('(', '[', '{') else i + 1
        return i + (tokens[i] == ';'), None

    hits = set()
    for i, word in enumerate(tokens):
        if word != 'if' or tokens[i + 1] != 'constexpr' or tokens[i + 2] != '(':
            continue
        start = group(i + 2)
        end, first = statement(start)
        if start in conditional or first:
            hits.add(conditional.get(start, first))
        if tokens[end] == 'else':
            _, second = statement(end + 1)
            if end + 1 in conditional or second:
                hits.add(conditional.get(end + 1, second))
    return sorted(hits)


def main():
    failed = False
    for tree in TREES:
        for path in sorted((ROOT / tree).rglob('*')):
            if not path.name.endswith(SUFFIXES) or not path.is_file():
                continue
            for line in findings(path.read_text(encoding='utf-8')):
                print(f'{path.relative_to(ROOT)}:{line}: put braces around the if constexpr or else '
                      'arm so nvcc keeps the following loop', file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
