#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The package's description on a package index: the README with its relative links made absolute.

A package index shows a project's description away from its repository, where a relative link or image leads nowhere.
This tool writes ``README.pypi.md``, the file that ``pyproject.toml`` names as the package's readme: the text of
``README.md`` with every relative target replaced by its address in the repository at the tag of the version
(``vX.Y.Z``).  A file is addressed by ``/blob/``, a directory by ``/tree/`` and an image that the page shows by
``/raw/``.  The addresses answer once the repository is public and the tag exists; nothing else in the text changes.

    python tools/gen_pypi_readme.py            # write README.pypi.md
    python tools/gen_pypi_readme.py --check    # exit 1 when README.pypi.md is not what this tool writes

Run it after every change of ``README.md`` and after a version bump; ``tests/test_pypi_readme.py`` runs the check.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple
from urllib.parse import unquote

try:
    import tomllib
except ModuleNotFoundError:                                  # Python 3.10
    import tomli as tomllib

__all__ = ["absolute", "relative_targets", "description", "project", "main"]

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "README.md"
OUTPUT = "README.pypi.md"
_TARGET = re.compile(r"\]\(([^)\s]+)\)")
_ABSOLUTE = re.compile(r"(?:[A-Za-z][A-Za-z0-9+.-]*:|#|//)")


def project(root: Path = ROOT) -> Tuple[str, str]:
    """The repository's address and the version, from ``pyproject.toml``."""
    meta = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return meta["urls"]["Homepage"].rstrip("/"), meta["version"]


def _targets(line: str) -> List[Tuple["re.Match", bool]]:
    """The link targets of a line outside code spans, each with whether it is the target of an image."""
    found = []
    for m in _TARGET.finditer(line):
        if line.count("`", 0, m.start()) % 2:                # inside a code span
            continue
        depth, i = 0, m.start()
        while i >= 0:                                        # the bracket that this "]" closes
            if line[i] == "]":
                depth += 1
            elif line[i] == "[":
                depth -= 1
                if depth == 0:
                    break
            i -= 1
        found.append((m, i > 0 and line[i - 1] == "!"))
    return found


def _lines(text: str):
    """The lines of ``text`` with whether each lies outside a fenced code block."""
    fenced = False
    for line in text.split("\n"):
        fence = line.lstrip().startswith("```")
        yield line, not fenced and not fence
        if fence:
            fenced = not fenced


def relative_targets(text: str) -> List[str]:
    """The relative link and image targets of a Markdown text (outside code)."""
    return [m.group(1) for line, prose in _lines(text) if prose for m, _ in _targets(line) if not _ABSOLUTE.match(m.group(1))]


def absolute(text: str, repository: str, ref: str, root: Path = ROOT) -> str:
    """``text`` with every relative target replaced by its address in ``repository`` at ``ref``.

    A target that names no file or directory of ``root`` is an error: the description would carry a dead link."""
    out = []
    for line, prose in _lines(text):
        if prose:
            for m, image in reversed(_targets(line)):
                target = m.group(1)
                if _ABSOLUTE.match(target):
                    continue
                path, sep, fragment = target.partition("#")
                here = root / unquote(path)                  # a space in a path is written %20
                if not here.exists():
                    raise SystemExit(f"{SOURCE} links to {path}, which is not in the checkout")
                kind = "raw" if image else ("tree" if here.is_dir() else "blob")
                address = f"{repository}/{kind}/{ref}/{path.rstrip('/')}{sep}{fragment}"
                line = line[:m.start(1)] + address + line[m.end(1):]
        out.append(line)
    return "\n".join(out)


def description(root: Path = ROOT) -> str:
    """What ``README.pypi.md`` holds for the checkout ``root``."""
    repository, version = project(root)
    return absolute((root / SOURCE).read_text(encoding="utf-8"), repository, f"v{version}", root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 when the file is not current")
    a = ap.parse_args(argv)
    text = description()
    path = ROOT / OUTPUT
    current = path.is_file() and path.read_text(encoding="utf-8") == text
    if a.check:
        print(f"{OUTPUT}: " + ("current" if current else "not current (run python tools/gen_pypi_readme.py)"))
        return 0 if current else 1
    if not current:
        path.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT}" + (" (no change)" if current else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
