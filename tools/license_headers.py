"""The licence header of the package's sources: every Python file of src/ultrafastq starts with ``#
SPDX-License-Identifier: MIT`` (after a shebang, if any), the licence of LICENSE and of the package metadata. Usage:
python tools/license_headers.py [--fix] [FILES] (1 when a file lacks the header; --fix adds it)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = "# SPDX-License-Identifier: MIT"


def files(argv: list) -> list:
    given = [Path(a) for a in argv if not a.startswith("--")]
    if given:
        return [p for p in given if p.suffix == ".py" and "src/ultrafastq" in p.resolve().as_posix()]
    return sorted((ROOT / "src" / "ultrafastq").rglob("*.py"))


def has_header(text: str) -> bool:
    lines = text.splitlines()
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]
    return bool(lines) and lines[0].strip() == HEADER


def add_header(text: str) -> str:
    if text.startswith("#!"):
        first, _, rest = text.partition("\n")
        return f"{first}\n{HEADER}\n{rest}"
    return f"{HEADER}\n{text}"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    missing = [p for p in files(argv) if not has_header(p.read_text(encoding="utf-8"))]
    if "--fix" in argv:
        for p in missing:
            p.write_text(add_header(p.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"licence headers: added to {len(missing)} files")
        return 0
    for p in missing:
        print(f"no licence header: {p}")
    print(f"licence headers: {len(missing)} files without one")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
