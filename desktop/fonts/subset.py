"""Rebuild or check the Noto Sans subsets used by the desktop launcher.

Use Python 3.11 and fonttools==4.69.1. With no arguments, check the installed
subsets against the current translations. To regenerate them, pass a directory
with the two upstream variable TTFs renamed NotoSansSC.ttf and NotoSansJP.ttf.

Source: https://github.com/google/fonts/tree/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl
Files: notosanssc/NotoSansSC[wght].ttf and notosansjp/NotoSansJP[wght].ttf
Both fonts have the same OFL notice in LICENSE-Noto.txt.
"""
import argparse
import hashlib
import json
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = Path(__file__).resolve().parent
SOURCES = {
    "SC": (5, "a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da"),
    "JP": (6, "c2f3b4d463500a2ddcd3849cded1fceeb9fd6d1c32e6cbecd568453ba50fc68f"),
}


def generate(src, dest, style, digest, points):
    if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{src} does not match the pinned Google Fonts revision")
    font = TTFont(src, recalcTimestamp=False)
    options = subset.Options()
    options.layout_features = []
    options.hinting = False
    options.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
    tool = subset.Subsetter(options)
    tool.populate(unicodes=points)
    tool.subset(font)
    instantiateVariableFont(font, {"wght": 450}, inplace=True)
    family = f"NInfer UI {style}"
    for record in font["name"].names:
        value = {1: family, 2: "Regular", 3: family, 4: family, 6: family.replace(" ", "")}
        if record.nameID in value:
            record.string = value[record.nameID].encode(record.getEncoding())
    font.save(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="?")
    sources = parser.parse_args().sources
    labels = json.loads((HERE.parent / "labels.json").read_text(encoding="utf-8"))
    names = json.loads((HERE.parent / "option_names.json").read_text(encoding="utf-8"))
    values = json.loads((HERE.parent / "option_values.json").read_text(encoding="utf-8"))
    rows = [*names.values(), *(row for group in values.values() for row in group.values())]
    for style, (column, digest) in SOURCES.items():
        # A POSIX time can include unit names. Both faces are in the fallback
        # chain even when the interface language differs from LC_TIME.
        units = "时分秒" if style == "SC" else "時分秒"
        text = "中文日本語年月日" + units + "".join(row[column] for row in labels.values())
        text += "".join(row[column + 1] for row in rows if isinstance(row, list))
        points = {ord(c) for c in text if ord(c) >= 0x3000}
        # Profile names and paths can use more characters than the UI labels.
        # Include the common Han and kana repertoires of GB 2312 and JIS X 0208.
        encoding = "gb2312" if style == "SC" else "shift_jis"
        points.update(cp for cp in range(0x3000, 0xA000) if chr(cp).encode(encoding, "ignore"))
        dest = HERE / f"UI-{style}.ttf"
        if sources:
            generate(sources / f"NotoSans{style}.ttf", dest, style, digest, points)
        font = TTFont(dest)
        cmap = font.getBestCmap()
        missing = "".join(map(chr, sorted(points - cmap.keys())))
        if missing:
            raise ValueError(f"Regenerate {dest.name} for missing characters {missing}")
        for point in points:
            name = cmap[point]
            if not font["glyf"][name].numberOfContours and point != 0x3000:
                raise ValueError(f"Empty glyph for {chr(point)}")
            # The measurement context must have the same advance for both forms of Han.
            if font["hmtx"][name][0] != font["head"].unitsPerEm:
                raise ValueError(f"Unexpected advance for {chr(point)}")
        print(f"{dest.name} covers {len(points)} characters")


if __name__ == "__main__":
    main()
