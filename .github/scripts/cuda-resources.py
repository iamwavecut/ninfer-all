"""Summarize ptxas diagnostics for the kernels observed in one Linux build."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ENTRY = re.compile(r"Compiling entry function '([^']+)' for '(sm_\w+)'")
STACK = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
REG = re.compile(r"Used (\d+) registers")
FIELDS = ("registers", "stack", "stores", "loads")


def read(lines):
    kernels = {}
    key = None
    for line in lines:
        if match := ENTRY.search(line):
            key = match[2] + " " + match[1]
            stack = None
        elif key and "Function properties for " in line:
            if line.split("Function properties for ", 1)[1].strip() != key.split(" ", 1)[1]:
                key = None
        elif key and (match := STACK.search(line)):
            stack = list(map(int, match.groups()))
        elif key and (match := REG.search(line)):
            if stack is not None:
                # The same template can appear in several objects. Retain each high-water mark.
                row = [int(match[1]), *stack]
                kernels[key] = list(map(max, row, kernels.get(key, row)))
            key = None
    return kernels


def summary(current, before):
    common = current.keys() & before.keys()
    larger = [k for k in common if any(x > y for x, y in zip(current[k], before[k]))]
    spilling = Counter(k.split()[0] for k, row in current.items() if any(row[2:]))
    yield "### CUDA kernel resources"
    yield ""
    yield (f"Observed {len(current)} entries, {sum(spilling.values())} with register spills. "
           f"Matched {len(common)} to prior master observations. {len(larger)} increased at least one resource.")
    yield "Only entries with ptxas diagnostics count. Missing entries have unknown usage."
    yield ""
    if not current:
        return
    yield "Architecture | Entries | With spills"
    yield "---|---:|---:"
    for arch, count in sorted(Counter(k.split()[0] for k in current).items()):
        yield f"{arch} | {count} | {spilling[arch]}"
    yield ""
    yield "Largest increases first, then unmatched spills. Values show last observed on master → current."
    yield ""
    yield "Image and kernel | Registers | Stack B | Spill stores B | Spill loads B"
    yield "---|---:|---:|---:|---:"

    def priority(k):
        old = before.get(k, [0] * 4)
        return (k not in before, -sum(max(0, current[k][i] - old[i]) for i in (2, 3)),
                old[0] - current[k][0], k)

    unseen = [k for k in current.keys() - common if any(current[k][2:])]
    for k in sorted(larger + unseen, key=priority)[:20]:
        cells = [f"{a} → {b}" for a, b in zip(before.get(k, ["?"] * 4), current[k])]
        label = re.sub(r"[^\w .:$]", "_", k[:135])
        yield f"`{label}` | " + " | ".join(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    with args.log.open(errors="replace") as log:
        current = read(log)
    args.report.write_text(json.dumps({"fields": FIELDS, "kernels": current}, sort_keys=True))
    previous = {}
    if args.baseline and args.baseline.exists():
        previous = json.loads(args.baseline.read_text())["kernels"]
    if args.snapshot:
        args.snapshot.write_text(json.dumps({"fields": FIELDS, "kernels": previous | current},
                                            sort_keys=True))
    print("\n".join(summary(current, previous)))


if __name__ == "__main__":
    main()
