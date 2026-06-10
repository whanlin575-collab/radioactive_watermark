#!/usr/bin/env python3
"""Rebuild thesis_combined.tex by inlining all \\input{...} from thesis.tex.

This produces a self-contained .tex that resolve_refs.py + pandoc can consume.
"""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "thesis.tex"
DST = ROOT / "thesis_combined.tex"


def read(name: str) -> str:
    p = ROOT / name
    if not p.suffix:
        p = p.with_suffix(".tex")
    return p.read_text(encoding="utf-8")


def main():
    src = SRC.read_text(encoding="utf-8")

    def replace_input(match: re.Match) -> str:
        name = match.group(1).strip()
        try:
            return read(name)
        except FileNotFoundError:
            return match.group(0)

    out = re.sub(r"\\input\{([^}]+)\}", replace_input, src)
    DST.write_text(out, encoding="utf-8")
    print(f"[build_combined] wrote {DST}  (size={len(out)} chars)")


if __name__ == "__main__":
    main()
