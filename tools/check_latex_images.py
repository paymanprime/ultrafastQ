# SPDX-License-Identifier: MIT
"""The images of the site's PDF: every graphic the LaTeX build includes exists and is one LaTeX can include (PDF, PNG or
JPEG), none an SVG left unconverted.

    sphinx-build -b latex docs docs/_build/latex
    python tools/check_latex_images.py docs/_build/latex        # exit 1 and list the problems

The gallery's figures and the notebooks' outputs are SVG; ``sphinx.ext.imgconverter`` converts each to PNG with
ImageMagick for the LaTeX build (nbsphinx writes ``\\sphinxincludegraphics{...svg}`` otherwise, and LaTeX stops with
"Unknown graphics extension: .svg"). This check runs on the LaTeX sources, before LaTeX does.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

INCLUDE = re.compile(r"\\(?:sphinxincludegraphics|includegraphics)(?:\[[^\]]*\])?\{\{?([^{}]+?)\}?\}")
ALLOWED = {".pdf", ".png", ".jpg", ".jpeg"}


def problems(latex_dir: Path) -> list[str]:
    """The graphics the ``.tex`` files of ``latex_dir`` include that are missing or that LaTeX cannot include."""
    out = []
    texs = sorted(latex_dir.glob("*.tex"))
    if not texs:
        return [f"no .tex file in {latex_dir}: build it first (sphinx-build -b latex docs {latex_dir})"]
    for tex in texs:
        text = tex.read_text(encoding="utf-8", errors="replace")
        for m in INCLUDE.finditer(text):
            name = m.group(1).strip()
            path = latex_dir / name
            ext = path.suffix.lower()
            if not ext:                                   # LaTeX tries the extensions it knows
                if not any(path.with_suffix(e).is_file() for e in ALLOWED):
                    out.append(f"{tex.name}: {name}: no file with an extension LaTeX includes")
                continue
            if ext not in ALLOWED:
                out.append(f"{tex.name}: {name}: a {ext} file, which LaTeX cannot include (is sphinx.ext.imgconverter "
                           "on, and ImageMagick installed?)")
            elif not path.is_file():
                out.append(f"{tex.name}: {name}: missing")
    return out


def main(argv: list[str]) -> int:
    d = Path(argv[0]) if argv else Path("docs/_build/latex")
    found = problems(d)
    for p in found:
        print(p)
    n = sum(len(INCLUDE.findall(t.read_text(encoding="utf-8", errors="replace"))) for t in d.glob("*.tex"))
    print(f"{n} graphics included; {len(found)} problems" if d.is_dir() else f"{d} does not exist")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
