"""The line coverage of the library by namespace, from the XML report of coverage.py (``pytest --cov=ultrafastq
--cov-report=xml``): every namespace and the whole package, against the floors of ``[tool.ultrafastq.coverage]`` in
pyproject.toml (``overall``, and one per core namespace in ``namespaces``). Usage: python tools/coverage_report.py
coverage.xml [--write] [--check] --write: docs/data/coverage.json, the measured coverage of the release; --check: 1 when
a floor is not met."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import tomllib
except ImportError:                                           # Python 3.10
    import tomli as tomllib


def by_namespace(xml_path) -> dict:
    """``{"overall": percent, "namespaces": {namespace: percent}, "lines": {namespace: [covered, statements]}}``."""
    counts: dict = {}
    for cls in ET.parse(xml_path).getroot().iter("class"):
        fn = cls.get("filename", "").replace("\\", "/")
        if "ultrafastq/" in fn:
            fn = fn.split("ultrafastq/", 1)[1]
        parts = fn.split("/")
        ns = parts[0].removesuffix(".py") if parts else ""
        if not ns or ns.startswith("__"):
            continue
        lines = list(cls.iter("line"))
        c = counts.setdefault(ns, [0, 0])
        c[0] += sum(1 for ln in lines if int(ln.get("hits", "0")) > 0)
        c[1] += len(lines)
    covered, total = sum(c[0] for c in counts.values()), sum(c[1] for c in counts.values())
    return {"overall": round(100.0 * covered / max(total, 1), 1),
            "namespaces": {ns: round(100.0 * c[0] / max(c[1], 1), 1) for ns, c in sorted(counts.items())},
            "lines": {ns: c for ns, c in sorted(counts.items())}}


def floors() -> dict:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return cfg.get("tool", {}).get("ultrafastq", {}).get("coverage", {})


def check(rep: dict) -> list:
    f = floors()
    problems = []
    if "overall" in f and rep["overall"] < f["overall"]:
        problems.append(f"overall coverage {rep['overall']} % is below its floor {f['overall']} %")
    for ns, floor in f.get("namespaces", {}).items():
        got = rep["namespaces"].get(ns)
        if got is None or got < floor:
            problems.append(f"{ns}: coverage {got} % is below its floor {floor} %")
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rep = by_namespace(argv[0])
    print(f"coverage: {rep['overall']} % overall; " + ", ".join(f"{ns} {p} %" for ns, p in rep["namespaces"].items()
                                                              if ns in floors().get("namespaces", {})))
    if "--write" in argv:
        from importlib.metadata import version
        rec = {"note": "the line coverage of the fast tier (pytest -m 'not convergence and not crosscheck'), measured for "
                       "the release by tools/coverage_report.py", "coverage.py": version("coverage"), **rep}
        (ROOT / "docs" / "data" / "coverage.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    if "--check" in argv:
        problems = check(rep)
        for p in problems:
            print("below the floor:", p)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
