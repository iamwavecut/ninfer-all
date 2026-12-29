#!/usr/bin/env python3.11
"""Filter a private review export against one trusted, fresh local calibration."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def compatible(row, stamp):
    """Use only the inputs that the local family recorded, in stamp order."""
    if row["revision"] != stamp["revision"] or row["status"] != "review":
        return False
    mask, medians = row["dependencies"], row["median"]
    indices = [i for i in (0, 1, 2, 3) if mask & (1 << i)]
    if mask & 8:
        indices.extend([6, 7])
    indices.extend(i for i in (4, 5) if mask & (1 << i))
    expected = [row["power_limit_w"], *(medians[i] for i in indices)]
    actual = stamp["rates"]
    return len(actual) == len(expected) and all(
        math.isfinite(x) and math.isfinite(y) and min(x, y) >= 0
        and abs(x - y) <= (0.12 if i == 0 else 0.20) * max(x, y)
        for i, (x, y) in enumerate(zip(expected, actual))
    )


def review(stream, profile):
    header = json.loads(next(stream))
    if header["schema"] != "ninfer.review" or header["version"] != 1:
        raise ValueError("Unknown review format")
    if profile["schema"] != "ninfer.device-route-profiles" or profile["schema_version"] != 3:
        raise ValueError("Unknown calibration format")
    device, = profile["devices"]
    meta = device["calibration"]
    grouped = defaultdict(list)
    for line in stream:
        r = json.loads(line)
        key = r["key"]
        if key not in device["routes"] or any(
            device[f] != r[f] for f in ("hardware_class", "multiprocessors", "memory_bus_bits")
        ) or any(meta[f] != r[f] for f in ("route_catalog", "cuda_driver", "cuda_runtime")):
            continue
        if compatible(r, meta["stamps"][key]):
            grouped[key].append(r)

    # Reconstruct each complete band table. A partial recommendation cannot extend
    # a decision to an unseen width or overwrite a known disagreement.
    accepted = {}
    for key, rows in sorted(grouped.items()):
        bands = []
        end = 0
        for row in sorted(rows, key=lambda x: x["first"]):
            first, last, name = row["first"], row["last"], row["candidate"]
            votes = row["votes"].get(name, 0)
            if (first != end + 1 or last < first or name == "builtin" or row["full"] < 3
                    or votes < 5 or 5 * votes < 4 * (row["reports"] - row["duplicate"])):
                break
            if bands and bands[-1][1] == name:
                bands[-1][0] = last
            else:
                bands.append([last, name])
            end = last
        else:
            if bands == device["routes"][key]:
                accepted[key] = device["routes"][key]
    # The export cannot inject any schedule. Only local bands leave this command.
    return {"hardware_class": device["hardware_class"], "multiprocessors": device["multiprocessors"],
            "memory_bus_bits": device["memory_bus_bits"], "routes": accepted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("calibration", type=Path, help="Local single-device ninfer-calibrate output")
    args = parser.parse_args()
    with args.review.open(encoding="utf-8") as source:
        result = review(source, json.loads(args.calibration.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
