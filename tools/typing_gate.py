"""Strict typing of the cores: mypy in strict mode on the namespaces of ``[tool.ultrafastq.typing] strict`` in
pyproject.toml, following the other imports silently; the rest of the package is typed gradually (``[tool.mypy]``).
Usage: python tools/typing_gate.py (needs mypy, in the dev extra)"""
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import tomllib
except ImportError:                                           # Python 3.10
    import tomli as tomllib


def strict_paths() -> list:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    out = []
    for ns in cfg["tool"]["ultrafastq"]["typing"]["strict"]:
        p = ROOT / "src" / "ultrafastq" / ns
        out.append(str(p if p.is_dir() else p.with_suffix(".py")))
    return out


def target_version() -> str:
    """The Python version the gate checks against: the package's floor, 3.10, or the floor of the installed NumPy or
    SciPy where that is higher.  NumPy 2.5 and SciPy 1.18 install on Python 3.12 or later only, and NumPy's stubs use
    the type statement of 3.12, which mypy refuses for 3.10; on 3.10 an older NumPy, whose stubs parse, is checked."""
    floor = (3, 10)
    for dist in ("numpy", "scipy"):
        try:
            spec = metadata(dist)["Requires-Python"] or ""
        except PackageNotFoundError:
            continue
        m = re.search(r">=\s*(\d+)\.(\d+)", spec)
        if m:
            floor = max(floor, (int(m.group(1)), int(m.group(2))))
    return f"{floor[0]}.{floor[1]}"


def main() -> int:
    cmd = [sys.executable, "-m", "mypy", "--strict", "--follow-imports=silent", "--ignore-missing-imports",
           "--python-version", target_version(), *strict_paths()]
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
